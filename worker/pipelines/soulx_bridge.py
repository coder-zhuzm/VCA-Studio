"""Bridge for Soul-AILab/SoulX-Singer (Score-conditioned SVS) in an isolated subprocess.

Runs SoulX-Singer in a dedicated child Python process with optional isolated site-packages
(`D:\\VCA_External\\soulx_pkgs` / `VCA_SOULX_PKGS`) so `transformers==4.41.2` does not
conflict with the main VCA-Studio environment, and guarantees 100% VRAM reclamation
before Stage 2 RVC v2 (48k) inference begins (Red Line #1).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from pypinyin import Style, pinyin
from scipy import signal

from worker.vram_guard import select_device

ProgressCallback = Callable[[str, float, str, str], None]

_PHONE_SET_CACHE: dict[str, set[str]] = {}


def resolve_soulx_paths(models_cache_dir: str = "") -> dict[str, Path] | None:
    """Locate SoulX-Singer repo, model weights (`model.pt`, `config.yaml`), and optional isolated pkgs."""
    if os.environ.get("VCA_DISABLE_SOULX", "").strip().lower() in ("1", "true", "yes"):
        return None

    repo_candidates: list[Path] = []
    if os.environ.get("VCA_SOULX_REPO", "").strip():
        repo_candidates.append(Path(os.environ["VCA_SOULX_REPO"].strip()).expanduser())
    if models_cache_dir:
        mc = Path(models_cache_dir).expanduser()
        repo_candidates.append(mc / "SoulX-Singer")
        repo_candidates.append(mc.parent / "SoulX-Singer")
    repo_candidates.append(Path(r"D:\VCA_External\SoulX-Singer"))

    repo_dir: Path | None = None
    for cand in repo_candidates:
        try:
            r = cand.resolve()
        except Exception:
            continue
        if (r / "cli" / "inference.py").is_file() and (
            r / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"
        ).is_file():
            repo_dir = r
            break
    if repo_dir is None:
        return None

    model_candidates: list[Path] = []
    if os.environ.get("VCA_SOULX_MODEL_DIR", "").strip():
        model_candidates.append(Path(os.environ["VCA_SOULX_MODEL_DIR"].strip()).expanduser())
    if models_cache_dir:
        model_candidates.append(Path(models_cache_dir).expanduser() / "soulx_singer")
    model_candidates.append(Path(r"D:\VCA_External\models_cache\soulx_singer"))
    model_candidates.append(repo_dir / "pretrained_models" / "SoulX-Singer")

    model_dir: Path | None = None
    for cand in model_candidates:
        try:
            m = cand.resolve()
        except Exception:
            continue
        if (m / "model.pt").is_file():
            model_dir = m
            break
    if model_dir is None:
        return None

    config_path = model_dir / "config.yaml"
    if not config_path.is_file():
        config_path = repo_dir / "soulxsinger" / "config" / "soulxsinger.yaml"
    if not config_path.is_file():
        return None

    prompt_wav = repo_dir / "example" / "audio" / "zh_prompt.mp3"
    if not prompt_wav.is_file():
        prompt_wav = repo_dir / "example" / "audio" / "zh_prompt.wav"
    prompt_meta = repo_dir / "example" / "audio" / "zh_prompt.json"
    if not prompt_wav.is_file() or not prompt_meta.is_file():
        return None

    out: dict[str, Path] = {
        "repo_dir": repo_dir,
        "model_dir": model_dir,
        "model_path": model_dir / "model.pt",
        "config_path": config_path,
        "phoneset_path": repo_dir / "soulxsinger" / "utils" / "phoneme" / "phone_set.json",
        "prompt_wav_path": prompt_wav,
        "prompt_metadata_path": prompt_meta,
    }

    pkgs_candidates: list[Path] = []
    if os.environ.get("VCA_SOULX_PKGS", "").strip():
        pkgs_candidates.append(Path(os.environ["VCA_SOULX_PKGS"].strip()).expanduser())
    pkgs_candidates.append(Path(r"D:\VCA_External\soulx_pkgs"))
    if models_cache_dir:
        pkgs_candidates.append(Path(models_cache_dir).expanduser() / "soulx_pkgs")
    for cand in pkgs_candidates:
        if cand.is_dir():
            out["pkgs_dir"] = cand.resolve()
            break

    return out


def load_valid_phones(phoneset_path: Path) -> set[str]:
    key = str(phoneset_path)
    if key not in _PHONE_SET_CACHE:
        data = json.loads(phoneset_path.read_text(encoding="utf-8"))
        _PHONE_SET_CACHE[key] = set(str(x) for x in data)
    return _PHONE_SET_CACHE[key]


# Shared singing polyphone dictionary (synchronized with app/services/score_reflow.py)
_SINGING_POLYPHONE_DICT: dict[str, list[str]] = {
    "长大": ["zhang3", "da4"],
    "长夜": ["chang2", "ye4"],
    "音乐": ["yin1", "yue4"],
    "快乐": ["kuai4", "le4"],
    "曾经": ["ceng2", "jing1"],
    "重逢": ["chong2", "feng2"],
    "重要": ["zhong4", "yao4"],
    "朝霞": ["zhao1", "xia2"],
    "朝着": ["chao2", "zhe5"],
    "着迷": ["zhao2", "mi2"],
    "看着": ["kan4", "zhe5"],
    "还有": ["hai2", "you3"],
    "还给": ["huan2", "gei3"],
    "觉得": ["jue2", "de5"],
    "睡觉": ["shui4", "jiao4"],
    "寂寞": ["ji4", "mo4"],
    "落寞": ["luo4", "mo4"],
    "行囊": ["xing2", "nang2"],
    "银行": ["yin2", "hang2"],
    "倔强": ["jue2", "jiang4"],
    "坚强": ["jian1", "qiang2"],
    "模样": ["mu2", "yang4"],
    "模糊": ["mo2", "hu2"],
    "仿佛": ["fang3", "fu2"],
    "薄荷": ["bo4", "he5"],
    "单薄": ["dan1", "bo2"],
}


def _resolve_valid_soulx_phone(raw_py: str, valid_phones: set[str]) -> str:
    raw = str(raw_py or "").strip().lower()
    raw = raw.replace("ü", "u:").replace("v", "u:")
    raw = re.sub(r"[^a-z0-9:]", "", raw)
    if not raw:
        return "<SP>"
    if raw[-1] not in "12345":
        raw = f"{raw}5"

    cand = f"zh_{raw}"
    if cand in valid_phones:
        return cand

    stem = raw[:-1]
    for tone in ("5", "1", "4", "2", "3"):
        alt = f"zh_{stem}{tone}"
        if alt in valid_phones:
            return alt
    if "<UNK>" in valid_phones:
        return "<UNK>"
    return "<SP>"


def mandarin_chars_to_soulx_phones(
    chars: list[str],
    valid_phones: set[str],
    note_pinyins: list[str | None] | None = None,
    note_tones: list[int | None] | None = None,
) -> list[str]:
    """Convert Mandarin characters into valid `zh_<pinyin><tone>` phonemes in SoulX phone_set.

    Honors pre-computed note pinyins/tones from `score_reflow` and `_SINGING_POLYPHONE_DICT`
    so SoulX pronunciation always matches the UI's polyphone display.
    """
    if not chars:
        return []
    text = "".join(chars)
    py_items = pinyin(text, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: list(s))

    # Align pypinyin result length with input chars defensively
    if len(py_items) != len(chars):
        py_items = [
            pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: [s])[0]
            for ch in chars
        ]

    resolved_raw = [str(item[0] if item else "") for item in py_items]

    # Apply singing polyphone dictionary overrides
    for word, overrides in _SINGING_POLYPHONE_DICT.items():
        start = 0
        while True:
            idx = text.find(word, start)
            if idx < 0:
                break
            for offset, ov in enumerate(overrides):
                if idx + offset < len(resolved_raw):
                    resolved_raw[idx + offset] = ov
            start = idx + len(word)

    # Prefer explicit ASCII pinyin & tone stored on the note by score_reflow
    result: list[str] = []
    for idx, base_raw in enumerate(resolved_raw):
        chosen = base_raw
        if note_pinyins and idx < len(note_pinyins):
            np_str = str(note_pinyins[idx] or "").strip().lower()
            if np_str and np_str != "-" and re.fullmatch(r"[a-züv:]+[1-5]?", np_str):
                if np_str[-1] in "12345":
                    chosen = np_str
                else:
                    t_val = None
                    if note_tones and idx < len(note_tones) and note_tones[idx] in (1, 2, 3, 4, 5):
                        t_val = int(note_tones[idx])  # type: ignore[arg-type]
                    elif base_raw and base_raw[-1] in "12345":
                        t_val = int(base_raw[-1])
                    else:
                        t_val = 5
                    chosen = f"{np_str}{t_val}"
        result.append(_resolve_valid_soulx_phone(chosen, valid_phones))
    return result


def build_soulx_segment_meta(
    phrase: dict[str, Any],
    valid_phones: set[str],
    *,
    transpose_semitones: int = 0,
    tail_pad_sec: float = 0.25,
    head_pad_sec: float = 0.0,
    intra_sp_gap_sec: float = 0.35,
) -> tuple[dict[str, Any], float] | None:
    """Convert a VCA-Studio Score phrase into SoulX-Singer target_metadata JSON + exact duration."""
    notes = phrase.get("notes") or []
    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or (p_start + 1.0))
    dur = max(0.15, p_end - p_start)

    lyric_chars: list[str] = []
    lyric_pinyins: list[str | None] = []
    lyric_tones: list[int | None] = []
    for n in notes:
        if n.get("type") in ("rest", "slur"):
            continue
        ch = str(n.get("char") or "").strip()
        if ch and ch != "-":
            lyric_chars.append(ch)
            lyric_pinyins.append(str(n.get("pinyin") or "").strip() or None)
            t_raw = n.get("tone")
            lyric_tones.append(int(t_raw) if isinstance(t_raw, (int, float)) and int(t_raw) in (1, 2, 3, 4, 5) else None)

    if not lyric_chars:
        return None

    lyric_phones = mandarin_chars_to_soulx_phones(
        lyric_chars,
        valid_phones,
        note_pinyins=lyric_pinyins,
        note_tones=lyric_tones,
    )
    lyric_idx = 0

    durations: list[float] = []
    texts: list[str] = []
    phonemes: list[str] = []
    pitches: list[int] = []
    types: list[int] = []

    if head_pad_sec > 0.0:
        durations.append(round(head_pad_sec, 4))
        texts.append("<SP>")
        phonemes.append("<SP>")
        pitches.append(0)
        types.append(1)

    cursor = p_start
    last_ch: str | None = None
    last_ph: str | None = None

    for n in notes:
        ns = max(p_start, float(n.get("start") or p_start))
        ne = min(p_end, float(n.get("end") or ns))
        if ne <= ns + 0.005:
            continue

        if ns < cursor:
            ns = cursor
            if ne <= ns + 0.005:
                continue

        gap = ns - cursor
        has_sung_note = any(t in (2, 3) for t in types)
        if not has_sung_note:
            if gap > 0.025:
                if durations and texts[-1] == "<SP>":
                    durations[-1] = round(durations[-1] + gap, 4)
                else:
                    durations.append(round(gap, 4))
                    texts.append("<SP>")
                    phonemes.append("<SP>")
                    pitches.append(0)
                    types.append(1)
        elif gap >= intra_sp_gap_sec:
            # Only insert breath/pause <SP> for genuine inter-clause pauses (>= 0.35s)
            durations.append(round(gap, 4))
            texts.append("<SP>")
            phonemes.append("<SP>")
            pitches.append(0)
            types.append(1)
        elif gap > 0.0 and durations:
            # Merge short inter-syllable gaps smoothly into previous note so singing stays legato
            durations[-1] = round(durations[-1] + gap, 4)

        note_dur = round(ne - ns, 4)
        ntype = str(n.get("type") or "lyric")
        midi = int(np.clip(round(float(n.get("midi") or 60) + float(transpose_semitones)), 24, 108))

        if ntype == "rest":
            if durations and texts[-1] == "<SP>":
                durations[-1] = round(durations[-1] + note_dur, 4)
            else:
                durations.append(note_dur)
                texts.append("<SP>")
                phonemes.append("<SP>")
                pitches.append(0)
                types.append(1)
        elif ntype == "slur":
            if last_ch is not None and last_ph is not None:
                durations.append(note_dur)
                texts.append(last_ch)
                phonemes.append(last_ph)
                pitches.append(midi)
                types.append(3)
            else:
                durations.append(note_dur)
                texts.append("<SP>")
                phonemes.append("<SP>")
                pitches.append(0)
                types.append(1)
        else:
            ch = str(n.get("char") or "").strip()
            if ch and ch != "-" and lyric_idx < len(lyric_phones):
                ph = lyric_phones[lyric_idx]
                lyric_idx += 1
                last_ch = ch
                last_ph = ph
                durations.append(note_dur)
                texts.append(ch)
                phonemes.append(ph)
                pitches.append(midi)
                types.append(2)
            else:
                durations.append(note_dur)
                texts.append("<SP>")
                phonemes.append("<SP>")
                pitches.append(0)
                types.append(1)

        cursor = ne

    if not any(t in (2, 3) for t in types):
        return None

    tail_gap = p_end - cursor
    if tail_gap >= intra_sp_gap_sec:
        durations.append(round(tail_gap, 4))
        texts.append("<SP>")
        phonemes.append("<SP>")
        pitches.append(0)
        types.append(1)
    elif tail_gap > 0.0 and durations:
        durations[-1] = round(durations[-1] + tail_gap, 4)

    # Extra breathing tail pad to prevent flow-matching truncation on final syllable
    if tail_pad_sec > 0:
        if durations and texts[-1] == "<SP>":
            durations[-1] = round(durations[-1] + tail_pad_sec, 4)
        else:
            durations.append(round(tail_pad_sec, 4))
            texts.append("<SP>")
            phonemes.append("<SP>")
            pitches.append(0)
            types.append(1)

    total_ms = int(round(sum(durations) * 1000.0))
    meta = {
        "index": str(phrase.get("id") or "phr_001"),
        "language": "Mandarin",
        "time": [0, max(200, total_ms)],
        "duration": " ".join(f"{d:.4f}" for d in durations),
        "text": " ".join(texts),
        "phoneme": " ".join(phonemes),
        "note_pitch": " ".join(str(p) for p in pitches),
        "note_type": " ".join(str(t) for t in types),
    }
    return meta, dur


_SUBPROCESS_RUNNER_CODE = """
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path[:0] = payload["sys_paths"]

import numpy as np
import soundfile as sf
import torch

from cli.inference import build_model
from soulxsinger.utils.data_processor import DataProcessor
from soulxsinger.utils.file_utils import load_config

cfg = load_config(payload["config_path"])
dev = payload["device"]
use_fp16 = bool(payload["use_fp16"]) and str(dev).startswith("cuda")
model = build_model(payload["model_path"], cfg, device=dev, use_fp16=use_fp16)

dp = DataProcessor(
    hop_size=cfg.audio.hop_size,
    sample_rate=cfg.audio.sample_rate,
    phoneset_path=payload["phoneset_path"],
    device=dev,
)
prompt_meta = json.loads(Path(payload["prompt_metadata_path"]).read_text(encoding="utf-8"))[0]
infer_prompt = dp.process(prompt_meta, payload["prompt_wav_path"])

out_dir = Path(payload["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
sr = int(cfg.audio.sample_rate)

for seg in payload["segments"]:
    idx = int(seg["idx"])
    exact_dur = float(seg["exact_dur"])
    head_pad_sec = float(seg.get("head_pad_sec") or 0.0)
    infer_target = dp.process(seg["meta"], None)
    with torch.no_grad():
        gen = model.infer(
            {"prompt": infer_prompt, "target": infer_target},
            auto_shift=False,
            pitch_shift=0,
            n_steps=int(cfg.infer.n_steps),
            cfg=float(cfg.infer.cfg),
            control="score",
            use_fp16=use_fp16,
        )
    arr = gen.squeeze().detach().cpu().numpy().astype(np.float32)
    head_n = max(0, int(round(head_pad_sec * sr)))
    if head_n > 0 and len(arr) > head_n:
        arr = arr[head_n:]
    target_n = max(1, int(round(exact_dur * sr)))
    if len(arr) > target_n:
        arr = arr[:target_n]
    elif len(arr) < target_n:
        arr = np.pad(arr, (0, target_n - len(arr)))
    sf.write(str(out_dir / f"seg_{idx}.wav"), arr, sr, subtype="PCM_16")
    print(f"SOULX_SEG_OK {idx}", flush=True)
"""


def _choose_comfortable_octave_shift(phrase: dict[str, Any], transpose_semitones: int) -> int:
    """Shift notes by whole octaves into SoulX zh_prompt's natural singing range (MIDI 57..76)."""
    notes = phrase.get("notes") or []
    pitches = [
        float(n.get("midi") or 60) + float(transpose_semitones)
        for n in notes
        if n.get("type") != "rest" and float(n.get("midi") or 0) > 0
    ]
    if not pitches:
        return 0
    med = float(np.median(pitches))
    if med < 57.0:
        return 12
    if med > 76.0:
        return -12
    return 0


def run_soulx_batch_subprocess(
    items: list[tuple[int, dict[str, Any]]],
    *,
    models_cache_dir: str = "",
    device: str = "auto",
    transpose_semitones: int = 0,
    target_sr: int = 48000,
    progress_cb: ProgressCallback | None = None,
    return_shifts: bool = False,
) -> dict[int, Any] | None:
    """Render a batch of phrases with SoulX-Singer in ONE isolated child process."""
    if not items:
        return {}
    paths = resolve_soulx_paths(models_cache_dir)
    if paths is None:
        return None

    valid_phones = load_valid_phones(paths["phoneset_path"])
    segments: list[dict[str, Any]] = []
    head_pad_sec = 0.15
    for idx, phrase in items:
        oct_shift = _choose_comfortable_octave_shift(phrase, transpose_semitones)
        built = build_soulx_segment_meta(
            phrase,
            valid_phones,
            transpose_semitones=transpose_semitones + oct_shift,
            head_pad_sec=head_pad_sec,
        )
        if built is None:
            continue
        meta, exact_dur = built
        segments.append(
            {
                "idx": idx,
                "exact_dur": exact_dur,
                "head_pad_sec": head_pad_sec,
                "octave_shift": oct_shift,
                "meta": meta,
            }
        )

    if not segments:
        return {}

    dev = select_device(device)
    use_fp16 = str(dev).startswith("cuda")
    sys_paths = [str(paths["repo_dir"])]
    if "pkgs_dir" in paths:
        sys_paths.insert(0, str(paths["pkgs_dir"]))

    with tempfile.TemporaryDirectory(prefix="vca_soulx_batch_") as td:
        td_path = Path(td)
        out_dir = td_path / "out"
        runner_py = td_path / "runner.py"
        job_json = td_path / "job.json"
        runner_py.write_text(_SUBPROCESS_RUNNER_CODE, encoding="utf-8")
        job_json.write_text(
            json.dumps(
                {
                    "sys_paths": sys_paths,
                    "config_path": str(paths["config_path"]),
                    "model_path": str(paths["model_path"]),
                    "phoneset_path": str(paths["phoneset_path"]),
                    "prompt_wav_path": str(paths["prompt_wav_path"]),
                    "prompt_metadata_path": str(paths["prompt_metadata_path"]),
                    "device": dev,
                    "use_fp16": use_fp16,
                    "out_dir": str(out_dir),
                    "segments": segments,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if progress_cb:
            progress_cb(
                "svs_guide",
                6.0,
                f"正在加载 SoulX-Singer（Score MIDI 模式）批量合成 {len(segments)} 句歌唱导唱...",
                "info",
            )

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(
            [sys.executable, str(runner_py), str(job_json)],
            cwd=str(paths["repo_dir"]),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        done_count = 0
        output_lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                output_lines.append(s)
                if len(output_lines) > 120:
                    output_lines = output_lines[-120:]
            if s.startswith("SOULX_SEG_OK "):
                done_count += 1
                if progress_cb:
                    pct = 8.0 + 16.0 * (done_count / len(segments))
                    progress_cb(
                        "svs_guide",
                        pct,
                        f"SoulX-Singer 已合成 {done_count}/{len(segments)} 句歌声导唱...",
                        "info",
                    )
        rc = proc.wait(timeout=max(180, 60 + 25 * len(segments)))
        if rc != 0:
            tail = "\n".join(output_lines[-40:]) if output_lines else "(无输出)"
            raise RuntimeError(f"SoulX-Singer 推理子进程异常退出 (exit={rc}):\n{tail}")

        outputs: dict[int, Any] = {}
        for seg in segments:
            idx = int(seg["idx"])
            wav_p = out_dir / f"seg_{idx}.wav"
            if not wav_p.is_file():
                continue
            arr, w_sr = sf.read(str(wav_p), dtype="float32")
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            if w_sr != target_sr:
                gcd = int(np.gcd(w_sr, target_sr))
                arr = signal.resample_poly(arr, target_sr // gcd, w_sr // gcd).astype(np.float32)
            target_n = max(1, int(round(float(seg["exact_dur"]) * target_sr)))
            if len(arr) > target_n:
                arr = arr[:target_n]
            elif len(arr) < target_n:
                arr = np.pad(arr, (0, target_n - len(arr)))
            # Gentle level normalization so SoulX guide sits cleanly around -5dBFS peak
            peak = float(np.max(np.abs(arr)) + 1e-8)
            if peak > 0.01 and peak < 0.45:
                arr = (arr / peak * 0.55).astype(np.float32)
            arr_f = arr.astype(np.float32)
            if return_shifts:
                outputs[idx] = (arr_f, int(seg["octave_shift"]))
            else:
                outputs[idx] = arr_f
        if not outputs:
            tail = "\n".join(output_lines[-30:]) if output_lines else "(无输出)"
            raise RuntimeError(f"SoulX-Singer 推理完成但未生成有效音频切片:\n{tail}")
        return outputs
