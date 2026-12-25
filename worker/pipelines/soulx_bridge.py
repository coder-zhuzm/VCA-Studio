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


DEFAULT_SOULX_SAMPLE_RATE = 24000
DEFAULT_SOULX_HOP_SIZE = 480


def load_soulx_audio_config(config_path: Path | str | None) -> tuple[int, int]:
    """Read `(sample_rate, hop_size)` from SoulX-Singer `config.yaml`, falling back to 24000 / 480."""
    sr = DEFAULT_SOULX_SAMPLE_RATE
    hop = DEFAULT_SOULX_HOP_SIZE
    if not config_path:
        return sr, hop
    p = Path(str(config_path))
    if not p.is_file():
        return sr, hop
    try:
        import yaml

        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        audio_cfg = cfg.get("audio") or {}
        if audio_cfg.get("sample_rate"):
            sr = int(audio_cfg["sample_rate"])
        if audio_cfg.get("hop_size"):
            hop = int(audio_cfg["hop_size"])
    except Exception:
        pass
    return max(8000, sr), max(1, hop)


def compute_target_f0_frame_count(
    durations: list[float],
    *,
    sample_rate: int = DEFAULT_SOULX_SAMPLE_RATE,
    hop_size: int = DEFAULT_SOULX_HOP_SIZE,
) -> int:
    """Compute target F0 frame count matching SoulX DataProcessor duration-to-frame rounding."""
    total_dur = float(sum(max(0.0, float(d)) for d in durations))
    if total_dur <= 0.0:
        return 0
    hop_sec = float(hop_size) / float(sample_rate)
    return max(1, int(round(total_dur / hop_sec)))


def resample_f0_to_timeline(
    f0_hz: np.ndarray | list[float],
    *,
    src_hop_sec: float,
    phrase_start_sec: float,
    phrase_end_sec: float,
    target_hop_sec: float | None = None,
    sample_rate: int = DEFAULT_SOULX_SAMPLE_RATE,
    hop_size: int = DEFAULT_SOULX_HOP_SIZE,
    target_frames: int | None = None,
    head_pad_sec: float = 0.0,
    tail_pad_sec: float = 0.0,
    src_start_offset_sec: float = 0.0,
    semitone_shift: float = 0.0,
    fmin_hz: float = 40.0,
    fmax_hz: float = 1400.0,
) -> np.ndarray:
    """Time-map an F0 contour (`src_hop_sec`) onto SoulX target frames without interpolating across unvoiced gaps.

    - Unvoiced frames (`<= 0`) remain strictly `0.0` (never interpolated across breaths/silence).
    - Continuous voiced segments use log-frequency (pitch-linear) interpolation.
    - Leading `head_pad_sec` and trailing `tail_pad_sec` padding regions stay strictly `0.0`.
    - Optional `semitone_shift` is applied ONLY to voiced frames (`> 0`).
    """
    if src_hop_sec <= 0.0:
        raise ValueError(f"src_hop_sec 必须大于 0，当前值: {src_hop_sec}")
    t_hop = float(target_hop_sec) if target_hop_sec is not None else (float(hop_size) / float(sample_rate))
    if t_hop <= 0.0:
        raise ValueError(f"target_hop_sec 必须大于 0，当前值: {t_hop}")

    phrase_dur = max(0.0, float(phrase_end_sec) - float(phrase_start_sec))
    total_dur = max(0.0, float(head_pad_sec) + phrase_dur + float(tail_pad_sec))
    n_out = int(target_frames) if target_frames is not None else max(0, int(round(total_dur / t_hop)))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)

    src = np.asarray(f0_hz, dtype=np.float64).ravel()
    out = np.zeros(n_out, dtype=np.float32)
    if src.size == 0 or phrase_dur <= 0.0:
        return out

    # Clean invalid/non-finite source entries to 0.0 (unvoiced)
    src = np.where(np.isfinite(src) & (src > 0.0), src, 0.0)
    n_src = src.size
    shift_scale = (2.0 ** (float(semitone_shift) / 12.0)) if abs(float(semitone_shift)) > 1e-6 else 1.0

    for j in range(n_out):
        t_local = j * t_hop - float(head_pad_sec)
        # Strict pad boundary protection: head/tail pads must remain unvoiced (0.0)
        if t_local < -1e-9 or t_local >= phrase_dur - 1e-9:
            continue
        t_abs = float(phrase_start_sec) + max(0.0, t_local)
        u = (t_abs - float(src_start_offset_sec)) / float(src_hop_sec)
        if u < -0.5 or u > (n_src - 0.5):
            continue
        u_clamped = min(max(u, 0.0), float(n_src - 1))
        i0 = int(np.floor(u_clamped))
        i1 = min(n_src - 1, i0 + 1)
        alpha = u_clamped - i0

        v0 = float(src[i0])
        v1 = float(src[i1])
        if v0 > 0.0 and v1 > 0.0:
            # Log-frequency interpolation inside continuous voiced spans
            hz = float(np.exp((1.0 - alpha) * np.log(v0) + alpha * np.log(v1)))
        else:
            # Never bridge across an unvoiced/breath boundary; pick nearest frame strictly
            near = v0 if alpha < 0.5 else v1
            hz = near if near > 0.0 else 0.0

        if hz > 0.0:
            shifted = hz * shift_scale
            out[j] = float(np.clip(shifted, fmin_hz, fmax_hz))

    return out


_HANZI_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def validate_phrase_phonemes(
    phrase: dict[str, Any],
    valid_phones: set[str],
    *,
    min_note_sec: float = 0.06,
    next_phrase_start: float | None = None,
) -> dict[str, Any]:
    """Per-character phoneme, duration, and phrase-boundary check prior to SoulX synthesis."""
    notes = phrase.get("notes") or []
    lyric_notes: list[dict[str, Any]] = []
    lyric_chars: list[str] = []
    lyric_pinyins: list[str | None] = []
    lyric_tones: list[int | None] = []
    for n in notes:
        if n.get("type") in ("rest", "slur"):
            continue
        ch = str(n.get("char") or "").strip()
        if ch and ch != "-":
            lyric_notes.append(n)
            lyric_chars.append(ch)
            lyric_pinyins.append(str(n.get("pinyin") or "").strip() or None)
            t_raw = n.get("tone")
            lyric_tones.append(int(t_raw) if isinstance(t_raw, (int, float)) and int(t_raw) in (1, 2, 3, 4, 5) else None)

    issues: list[dict[str, Any]] = []
    if not lyric_chars:
        return {
            "ok": False,
            "code": "lyrics_unconfirmed",
            "message": "本句没有可发音汉字音符",
            "phones": [],
            "issues": [{"index": 0, "char": "", "code": "lyrics_unconfirmed", "detail": "无歌词音符"}],
        }

    phones = mandarin_chars_to_soulx_phones(
        lyric_chars,
        valid_phones,
        note_pinyins=lyric_pinyins,
        note_tones=lyric_tones,
    )

    first_code = "ok"
    for idx, (n, ch, ph) in enumerate(zip(lyric_notes, lyric_chars, phones)):
        if not _HANZI_CHAR_RE.fullmatch(ch) or ph in {"<SP>", "<UNK>"}:
            if first_code == "ok":
                first_code = "phoneme_unsupported"
            issues.append(
                {
                    "index": idx,
                    "char": ch,
                    "phone": ph,
                    "code": "phoneme_unsupported",
                    "detail": f"字符「{ch}」无法映射到可用普通话音素（{ph}）",
                }
            )
        if "start" in n and "end" in n:
            ns = float(n.get("start") or 0.0)
            ne = float(n.get("end") or ns)
            if ne - ns < min_note_sec - 1e-6:
                if first_code == "ok":
                    first_code = "note_too_short"
                issues.append(
                    {
                        "index": idx,
                        "char": ch,
                        "phone": ph,
                        "code": "note_too_short",
                        "detail": f"字符「{ch}」时长 {(ne - ns) * 1000:.0f}ms 过短（<{int(min_note_sec * 1000)}ms）",
                    }
                )
            if next_phrase_start is not None and ne > float(next_phrase_start) + 1e-4:
                if first_code == "ok":
                    first_code = "cross_phrase_overflow"
                issues.append(
                    {
                        "index": idx,
                        "char": ch,
                        "phone": ph,
                        "code": "cross_phrase_overflow",
                        "detail": f"字符「{ch}」结束时间 {ne:.3f}s 越过下一句起点 {float(next_phrase_start):.3f}s",
                    }
                )

    ok = not issues
    msg = "" if ok else "; ".join(str(it["detail"]) for it in issues[:3])
    return {
        "ok": ok,
        "code": first_code,
        "message": msg,
        "phones": phones,
        "issues": issues,
    }


def build_soulx_segment_meta(
    phrase: dict[str, Any],
    valid_phones: set[str],
    *,
    transpose_semitones: int = 0,
    tail_pad_sec: float = 0.25,
    head_pad_sec: float = 0.0,
    intra_sp_gap_sec: float = 0.35,
    control_mode: str = "score",
    f0_reference: dict[str, Any] | None = None,
    sample_rate: int = DEFAULT_SOULX_SAMPLE_RATE,
    hop_size: int = DEFAULT_SOULX_HOP_SIZE,
    f0_semitone_shift: float | None = None,
) -> tuple[dict[str, Any], float] | None:
    """Convert a VCA-Studio Score phrase into SoulX-Singer target_metadata JSON + exact duration.

    Supports both `control_mode="score"` (MIDI score synthesis) and `control_mode="melody"`
    (continuous F0-conditioned synthesis with time-aligned `f0` frames).
    """
    ctrl = str(control_mode or "score").strip().lower()
    if ctrl not in ("score", "melody"):
        raise ValueError(f"不支持的 SoulX control 模式: {control_mode}")

    notes = phrase.get("notes") or []
    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or (p_start + 1.0))
    dur = max(0.15, p_end - p_start)

    phone_check = validate_phrase_phonemes(phrase, valid_phones, min_note_sec=0.005)
    if not phone_check["ok"]:
        return None
    lyric_phones = list(phone_check["phones"])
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
    meta: dict[str, Any] = {
        "index": str(phrase.get("id") or "phr_001"),
        "language": "Mandarin",
        "time": [0, max(200, total_ms)],
        "duration": " ".join(f"{d:.4f}" for d in durations),
        "text": " ".join(texts),
        "phoneme": " ".join(phonemes),
        "note_pitch": " ".join(str(p) for p in pitches),
        "note_type": " ".join(str(t) for t in types),
    }

    if ctrl == "melody":
        if not isinstance(f0_reference, dict) or not f0_reference.get("hz"):
            raise ValueError(
                f"乐句 {meta['index']} 请求 SoulX melody (F0) 模式，但缺少有效的 f0_reference 音高数据。"
            )
        src_hop = float(f0_reference.get("hop_sec") or 0.01)
        src_offset = float(f0_reference.get("start_offset_sec") or 0.0)
        target_frames = compute_target_f0_frame_count(durations, sample_rate=sample_rate, hop_size=hop_size)
        eff_f0_shift = float(transpose_semitones if f0_semitone_shift is None else f0_semitone_shift)
        aligned_f0 = resample_f0_to_timeline(
            f0_reference["hz"],
            src_hop_sec=src_hop,
            phrase_start_sec=p_start,
            phrase_end_sec=p_end,
            sample_rate=sample_rate,
            hop_size=hop_size,
            target_frames=target_frames,
            head_pad_sec=head_pad_sec,
            tail_pad_sec=tail_pad_sec,
            src_start_offset_sec=src_offset,
            semitone_shift=eff_f0_shift,
        )
        if aligned_f0.size != target_frames:
            raise ValueError(
                f"乐句 {meta['index']} F0 帧数不匹配: expected={target_frames}, got={aligned_f0.size}"
            )
        if not np.any(aligned_f0 > 0.0):
            raise ValueError(
                f"乐句 {meta['index']} 在区间 [{p_start:.2f}s, {p_end:.2f}s] 内没有有效有声 F0 帧，无法执行 melody 重唱。"
            )
        meta["f0"] = " ".join(f"{float(v):.2f}" if v > 0.0 else "0" for v in aligned_f0.tolist())
        meta["expected_f0_frames"] = int(target_frames)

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

def _extract_tensor_len(d, key):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        return None
    val = d[key]
    try:
        return int(val.shape[-1])
    except Exception:
        try:
            return len(val)
        except Exception:
            return None

for seg in payload["segments"]:
    idx = int(seg["idx"])
    exact_dur = float(seg["exact_dur"])
    head_pad_sec = float(seg.get("head_pad_sec") or 0.0)
    control = str(seg.get("control") or "score").strip().lower()
    meta_copy = dict(seg["meta"])
    expected_f0_frames = meta_copy.pop("expected_f0_frames", None)

    if control == "melody":
        prompt_f0_len = _extract_tensor_len(infer_prompt, "f0")
        if prompt_f0_len is not None and prompt_f0_len <= 0:
            raise RuntimeError("SoulX prompt 缺少有效 F0，无法执行 melody 推理")

    infer_target = dp.process(meta_copy, None)
    if control == "melody" and expected_f0_frames:
        actual_f0_len = _extract_tensor_len(infer_target, "f0")
        if actual_f0_len is not None and abs(actual_f0_len - int(expected_f0_frames)) > 3:
            raise RuntimeError(
                f"SoulX DataProcessor 帧数不一致（防止静默截短）: expected={expected_f0_frames}, actual={actual_f0_len}"
            )

    with torch.no_grad():
        gen = model.infer(
            {"prompt": infer_prompt, "target": infer_target},
            auto_shift=False,
            pitch_shift=0,
            n_steps=int(cfg.infer.n_steps),
            cfg=float(cfg.infer.cfg),
            control=control,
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


def _choose_comfortable_octave_shift(
    phrase: dict[str, Any],
    transpose_semitones: int,
    *,
    f0_reference: dict[str, Any] | None = None,
) -> int:
    """Shift notes/F0 by whole octaves into SoulX zh_prompt's natural singing range (MIDI 57..76)."""
    if isinstance(f0_reference, dict) and f0_reference.get("hz"):
        hop = float(f0_reference.get("hop_sec") or 0.01)
        offset = float(f0_reference.get("start_offset_sec") or 0.0)
        p_start = float(phrase.get("start") or 0.0)
        p_end = float(phrase.get("end") or (p_start + 1.0))
        hz = np.asarray(f0_reference["hz"], dtype=np.float64)
        i0 = max(0, int(round((p_start - offset) / hop)))
        i1 = min(len(hz), max(i0 + 1, int(round((p_end - offset) / hop))))
        voiced = hz[i0:i1]
        voiced = voiced[np.isfinite(voiced) & (voiced > 40.0)]
        if voiced.size >= 3:
            med_hz = float(np.median(voiced))
            med_midi = 69.0 + 12.0 * float(np.log2(med_hz / 440.0)) + float(transpose_semitones)
            if med_midi < 57.0:
                return 12
            if med_midi > 76.0:
                return -12
            return 0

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
    control_modes: dict[int, str] | None = None,
    f0_reference: dict[str, Any] | None = None,
) -> dict[int, Any] | None:
    """Render a batch of phrases with SoulX-Singer (score or melody mode) in ONE isolated child process."""
    if not items:
        return {}
    paths = resolve_soulx_paths(models_cache_dir)
    if paths is None:
        return None

    valid_phones = load_valid_phones(paths["phoneset_path"])
    model_sr, model_hop = load_soulx_audio_config(paths["config_path"])
    segments: list[dict[str, Any]] = []
    head_pad_sec = 0.15
    for idx, phrase in items:
        ctrl = str((control_modes or {}).get(idx) or "score").strip().lower()
        oct_shift = _choose_comfortable_octave_shift(
            phrase,
            transpose_semitones,
            f0_reference=f0_reference if ctrl == "melody" else None,
        )
        built = build_soulx_segment_meta(
            phrase,
            valid_phones,
            transpose_semitones=transpose_semitones + oct_shift,
            head_pad_sec=head_pad_sec,
            control_mode=ctrl,
            f0_reference=f0_reference if ctrl == "melody" else None,
            sample_rate=model_sr,
            hop_size=model_hop,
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
                "control": ctrl,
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

        modes_summary = "/".join(sorted({str(s["control"]) for s in segments}))
        if progress_cb:
            progress_cb(
                "svs_guide",
                6.0,
                f"正在加载 SoulX-Singer（{modes_summary} 模式）批量合成 {len(segments)} 句歌唱导唱...",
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
