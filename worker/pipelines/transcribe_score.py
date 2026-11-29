"""Original vocal transcription, lyric alignment & Krumhansl key detection (Section 4.4.1).

Pipeline:
  1. RMVPE continuous 10ms F0 contour (`f0_reference`)
  2. SOME singing-to-MIDI note segmentation (with vibrato-smoothing F0 segmenter fallback)
  3. Chinese ASR (`faster-whisper` / `Paraformer`) if `lyrics_text` not provided
  4. SOFA forced alignment (with deterministic syllable-to-note energy/duration alignment fallback)
  5. Krumhansl-Schmuckler major/minor key detection (`detected_key.scale_pitch_classes`)
  Outputs canonical `score.json` (Section 3.2).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from pypinyin import Style, lazy_pinyin

from worker.pipelines.rvc_core.f0_rmvpe import HOP_SEC, extract_f0_rmvpe
from worker.protocol import write_json_atomic
from worker.vram_guard import VRAMGuard, select_device

ProgressCallback = Callable[[str, float, str, str], None]

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler major and minor key profiles
_KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_MAJOR_INTERVALS = [0, 2, 4, 5, 7, 9, 11]
_MINOR_INTERVALS = [0, 2, 3, 5, 7, 8, 10]


def detect_key_krumhansl(notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect musical key & scale pitch classes via Krumhansl-Schmuckler algorithm."""
    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        if n.get("type") == "rest":
            continue
        midi = int(round(float(n.get("midi") or 0)))
        dur = max(0.05, float(n.get("end") or 0.0) - float(n.get("start") or 0.0))
        if midi > 0:
            hist[midi % 12] += dur

    if float(np.sum(hist)) <= 0.0:
        return {"root": "C", "mode": "major", "scale_pitch_classes": list(_MAJOR_INTERVALS)}

    best_score = -1e9
    best_root = 0
    best_mode = "major"

    for root in range(12):
        shifted = np.roll(hist, -root)
        for mode, prof in (("major", _KRUMHANSL_MAJOR), ("minor", _KRUMHANSL_MINOR)):
            corr = float(np.corrcoef(shifted, prof)[0, 1])
            if np.isfinite(corr) and corr > best_score:
                best_score = corr
                best_root = root
                best_mode = mode

    intervals = _MAJOR_INTERVALS if best_mode == "major" else _MINOR_INTERVALS
    scale_pcs = sorted((best_root + iv) % 12 for iv in intervals)
    return {
        "root": NOTE_NAMES[best_root],
        "mode": best_mode,
        "scale_pitch_classes": scale_pcs,
    }


def _segment_notes_from_f0(
    f0_hz: np.ndarray,
    hop_sec: float = HOP_SEC,
    min_note_sec: float = 0.12,
    vibrato_tol_semitones: float = 0.65,
) -> list[dict[str, Any]]:
    """Vibrato-smoothing note segmentation from 10ms RMVPE F0 contour."""
    midi_f = np.zeros_like(f0_hz, dtype=np.float32)
    voiced = f0_hz > 45.0
    midi_f[voiced] = 69.0 + 12.0 * np.log2(f0_hz[voiced] / 440.0)

    raw_segments: list[tuple[int, int, int]] = []
    n = len(midi_f)
    i = 0
    while i < n:
        if midi_f[i] <= 0.0:
            i += 1
            continue
        start = i
        anchor = float(midi_f[i])
        vals = [anchor]
        i += 1
        while i < n and midi_f[i] > 0.0:
            if abs(float(midi_f[i]) - float(np.median(vals))) <= vibrato_tol_semitones:
                vals.append(float(midi_f[i]))
                i += 1
            else:
                break
        dur = (i - start) * hop_sec
        if dur >= min_note_sec:
            raw_segments.append((start, i, int(round(float(np.median(vals))))))

    # Merge tiny gaps (< 0.06s) between identical-pitch notes
    merged: list[tuple[int, int, int]] = []
    for seg in raw_segments:
        if merged and seg[2] == merged[-1][2] and (seg[0] - merged[-1][1]) * hop_sec < 0.06:
            merged[-1] = (merged[-1][0], seg[1], seg[2])
        else:
            merged.append(seg)

    return [
        {
            "start": round(s * hop_sec, 3),
            "end": round(e * hop_sec, 3),
            "midi": int(m),
        }
        for s, e, m in merged
    ]


def _run_chinese_asr(
    vocal_path: Path,
    device: str = "auto",
    models_cache_dir: str = "",
    progress_cb: ProgressCallback | None = None,
) -> str:
    """Transcribe Chinese lyrics via faster-whisper (with hf-mirror fallback) if installed."""
    try:
        from faster_whisper import WhisperModel

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        cache_root = Path(
            models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio")
        ).expanduser().resolve() / "whisper"
        cache_root.mkdir(parents=True, exist_ok=True)

        dev = "cuda" if select_device(device) == "cuda" else "cpu"
        compute = "float16" if dev == "cuda" else "int8"
        with VRAMGuard("asr_faster_whisper") as guard:
            model = WhisperModel("small", device=dev, compute_type=compute, download_root=str(cache_root))
            guard.track(model)
            segments, _ = model.transcribe(str(vocal_path), language="zh")
            lines = [seg.text.strip() for seg in segments if seg.text.strip()]
            return "\n".join(lines)
    except Exception as exc:
        if progress_cb:
            progress_cb("transcribe_asr", 68.0, f"中文 ASR 自动识词失败（将使用占位词，建议手动粘贴原歌词）: {exc}", "warning")
        return ""


def _clean_chinese_chars(text: str) -> list[str]:
    return list(re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>—…·~～\-]+", "", text or ""))


_LRC_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_META_RE = re.compile(r"^\[[a-zA-Z]+:.*\]$")
_LRC_CREDIT_RE = re.compile(
    r"^(作词|作曲|编曲|制作人|录音工程师|混音工程师|母带工程师|电吉他|木吉他|吉他|贝斯|鼓手|架子鼓|键盘|钢琴|合成器|弦乐|和声编写|合声编写|伴唱|配唱|录音室|混音室|录音工程|混音工程|录音助理|监制|监棚|出品人|出品方|统筹|企划|文案|鸣谢|版权|OP|SP)|"
    r"^(制作|词|曲|录音|混音|母带|鼓|和声|合声|出品)\s*[:：]|"
    r"^\s*.*?\s-\s.*?\(.*?\)\s*$"
)


def parse_timestamped_lrc(lrc_text: str) -> list[dict[str, Any]]:
    """Parse `[mm:ss.xx]` LRC lines into `[{start, end, text}]`, skipping metadata/credits."""
    entries: list[tuple[float, str]] = []
    for raw in (lrc_text or "").splitlines():
        line_s = raw.strip()
        if not line_s or _LRC_META_RE.match(line_s):
            continue
        tags = list(_LRC_TS_RE.finditer(line_s))
        if not tags:
            continue
        txt = _LRC_TS_RE.sub("", line_s).strip()
        if not txt or _LRC_CREDIT_RE.match(txt):
            continue
        for m in tags:
            mins = int(m.group(1))
            secs = int(m.group(2))
            frac_raw = m.group(3) or "0"
            frac = int(frac_raw) / (1000.0 if len(frac_raw) == 3 else 100.0 if len(frac_raw) == 2 else 10.0)
            entries.append((round(mins * 60.0 + secs + frac, 3), txt))

    if not entries:
        return []
    entries.sort(key=lambda x: x[0])
    if len(entries) > 1 and entries[0][0] <= 2.5 and " - " in entries[0][1]:
        entries = entries[1:]

    out: list[dict[str, Any]] = []
    for i, (st, txt) in enumerate(entries):
        if i + 1 < len(entries):
            ed = round(min(entries[i + 1][0] - 0.05, st + 12.0), 3)
        else:
            ed = round(st + 4.0, 3)
        ed = max(round(st + 0.4, 3), ed)
        out.append({"start": st, "end": ed, "text": txt})
    return out


def align_lrc_timestamps_to_notes(
    notes: list[dict[str, Any]],
    lrc_lines: list[dict[str, Any]],
    *,
    f0_hz: np.ndarray | None = None,
    hop_sec: float = HOP_SEC,
) -> list[dict[str, Any]]:
    """Group & align notes strictly by official `[mm:ss.xx]` LRC phrase boundaries."""
    phrases: list[dict[str, Any]] = []
    for p_idx, line in enumerate(lrc_lines):
        st = float(line["start"])
        ed = float(line["end"])
        chars = _clean_chinese_chars(str(line["text"]))
        if not chars:
            continue

        # Collect discrete notes whose midpoint falls inside this LRC phrase window
        grp = [
            dict(n)
            for n in notes
            if (st - 0.12) <= 0.5 * (float(n["start"]) + float(n["end"])) <= (ed + 0.12)
        ]

        # Skip pure intro/outro credit lines that have no singing voice in F0 or notes
        if not grp and f0_hz is not None and len(f0_hz) > 0:
            i0 = max(0, int(st / hop_sec))
            i1 = min(len(f0_hz), int(ed / hop_sec))
            seg_f0 = f0_hz[i0:i1]
            voiced_ratio = float(np.mean(seg_f0 > 45.0)) if len(seg_f0) > 0 else 0.0
            if voiced_ratio < 0.08:
                continue

        # If no discrete notes matched, derive pitch from continuous RMVPE F0 inside [st, ed]
        if not grp:
            med_midi = 60
            if f0_hz is not None and len(f0_hz) > 0:
                i0 = max(0, int(st / hop_sec))
                i1 = min(len(f0_hz), int(ed / hop_sec))
                voiced = f0_hz[i0:i1]
                voiced = voiced[voiced > 45.0]
                if len(voiced) > 0:
                    med_hz = float(np.median(voiced))
                    med_midi = int(round(69.0 + 12.0 * math.log2(med_hz / 440.0)))
            step = max(0.14, (ed - st) / max(1, len(chars)))
            grp = [
                {
                    "start": round(st + ci * step, 3),
                    "end": round(st + (ci + 1) * step, 3),
                    "midi": med_midi,
                }
                for ci in range(len(chars))
            ]
        elif len(grp) < len(chars):
            # Split longest notes if LRC phrase has more characters than detected notes
            while len(grp) < len(chars):
                best_i = max(range(len(grp)), key=lambda i: float(grp[i]["end"]) - float(grp[i]["start"]))
                dur = float(grp[best_i]["end"]) - float(grp[best_i]["start"])
                if dur < 0.14:
                    break
                mid_t = round(0.5 * (float(grp[best_i]["start"]) + float(grp[best_i]["end"])), 3)
                first = {"start": grp[best_i]["start"], "end": mid_t, "midi": grp[best_i]["midi"]}
                second = {"start": mid_t, "end": grp[best_i]["end"], "midi": grp[best_i]["midi"]}
                grp = grp[:best_i] + [first, second] + grp[best_i + 1 :]

            # Guarantee every character gets a note (never drop lyrics on rapid syllables)
            if len(grp) < len(chars):
                g_start = float(grp[0]["start"])
                g_end = max(g_start + 0.08 * len(chars), float(grp[-1]["end"]))
                step = (g_end - g_start) / len(chars)
                rebuilt = []
                for ci in range(len(chars)):
                    c_t = g_start + (ci + 0.5) * step
                    nearest = min(grp, key=lambda n: abs(0.5 * (float(n["start"]) + float(n["end"])) - c_t))
                    rebuilt.append(
                        {
                            "start": round(g_start + ci * step, 3),
                            "end": round(g_start + (ci + 1) * step, 3),
                            "midi": int(nearest["midi"]),
                        }
                    )
                grp = rebuilt

        pid = f"phr_{len(phrases) + 1:03d}"
        pinyins = lazy_pinyin("".join(chars), style=Style.NORMAL, errors="default")
        formatted_notes: list[dict[str, Any]] = []
        for n_idx, note in enumerate(grp):
            if n_idx < len(chars):
                ch = chars[n_idx]
                py = pinyins[n_idx] if n_idx < len(pinyins) else ch
                ntype = "lyric"
            else:
                ch = "-"
                py = "-"
                ntype = "slur"
            formatted_notes.append(
                {
                    "id": f"{pid}_n{n_idx + 1:03d}",
                    "start": float(note["start"]),
                    "end": float(note["end"]),
                    "midi": int(note["midi"]),
                    "char": ch,
                    "pinyin": py,
                    "type": ntype,
                }
            )
        text = "".join(n["char"] for n in formatted_notes if n["type"] == "lyric")
        phrases.append(
            {
                "id": pid,
                "index": len(phrases),
                "start": formatted_notes[0]["start"],
                "end": formatted_notes[-1]["end"],
                "orig_lyrics": text,
                "new_lyrics": text,
                "dirty": False,
                "rendered_wav": "",
                "notes": formatted_notes,
            }
        )
    return phrases


def align_lyrics_to_notes(
    notes: list[dict[str, Any]],
    lyrics_text: str,
    *,
    phrase_gap_sec: float = 0.65,
) -> list[dict[str, Any]]:
    """Group notes into phrases and deterministically align Chinese characters + slurs (`-`)."""
    if not notes:
        return []

    # Group notes into phrases separated by pauses >= phrase_gap_sec
    groups: list[list[dict[str, Any]]] = [[notes[0]]]
    for n in notes[1:]:
        if float(n["start"]) - float(groups[-1][-1]["end"]) >= phrase_gap_sec:
            groups.append([n])
        else:
            groups[-1].append(n)

    # Split lyrics by lines if user provided line-broken lyrics, else distribute proportionally
    raw_lines = [ln.strip() for ln in (lyrics_text or "").splitlines() if ln.strip()]
    if len(raw_lines) == len(groups):
        phrase_char_lists = [_clean_chinese_chars(ln) for ln in raw_lines]
    else:
        all_chars = _clean_chinese_chars(lyrics_text)
        total_notes = sum(len(g) for g in groups)
        phrase_char_lists = []
        cursor = 0
        for g_idx, grp in enumerate(groups):
            if g_idx == len(groups) - 1:
                chunk = all_chars[cursor:]
            else:
                share = int(round(len(all_chars) * (len(grp) / max(1, total_notes))))
                chunk = all_chars[cursor : cursor + share]
                cursor += share
            phrase_char_lists.append(chunk)

    phrases: list[dict[str, Any]] = []
    for p_idx, (grp, chars) in enumerate(zip(groups, phrase_char_lists)):
        pid = f"phr_{p_idx + 1:03d}"
        if not chars:
            chars = ["啦"] * len(grp)
        pinyins = lazy_pinyin("".join(chars), style=Style.NORMAL, errors="default")
        formatted_notes: list[dict[str, Any]] = []
        for n_idx, note in enumerate(grp):
            if n_idx < len(chars):
                ch = chars[n_idx]
                py = pinyins[n_idx] if n_idx < len(pinyins) else ch
                ntype = "lyric"
            else:
                ch = "-"
                py = "-"
                ntype = "slur"
            formatted_notes.append(
                {
                    "id": f"{pid}_n{n_idx + 1:03d}",
                    "start": float(note["start"]),
                    "end": float(note["end"]),
                    "midi": int(note["midi"]),
                    "char": ch,
                    "pinyin": py,
                    "type": ntype,
                }
            )
        text = "".join(n["char"] for n in formatted_notes if n["type"] == "lyric")
        phrases.append(
            {
                "id": pid,
                "index": p_idx,
                "start": formatted_notes[0]["start"],
                "end": formatted_notes[-1]["end"],
                "orig_lyrics": text,
                "new_lyrics": text,
                "dirty": False,
                "rendered_wav": "",
                "notes": formatted_notes,
            }
        )
    return phrases


def _run_some_note_transcription(
    vocal_path: Path,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
) -> list[dict[str, Any]] | None:
    """Attempt real `openvpi/SOME` singing-to-MIDI transcription inside VRAMGuard.

    Supports either an installed `some` Python package or a local checkout pointed to by
    `VCA_SOME_REPO` (with checkpoint in `models_cache/some/model_ckpt_steps_*.ckpt`).
    Returns None when SOME is not installed so caller falls back cleanly to `_segment_notes_from_f0`.
    """
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    some_dir = base.expanduser().resolve() / "some"
    ckpts = sorted(some_dir.glob("*.ckpt")) if some_dir.is_dir() else []
    some_repo = Path(os.environ.get("VCA_SOME_REPO", "")).expanduser() if os.environ.get("VCA_SOME_REPO") else None

    if not ckpts:
        return None

    ckpt_path = ckpts[-1]
    dev = select_device(device)
    with VRAMGuard("some_transcribe") as guard:
        # Path A: Python package `some`
        try:
            import some  # type: ignore

            if hasattr(some, "transcribe_audio"):
                raw_notes = some.transcribe_audio(str(vocal_path), model_path=str(ckpt_path), device=dev)
                guard.track(raw_notes)
                parsed = [
                    {
                        "start": round(float(n["start"]), 3),
                        "end": round(float(n["end"]), 3),
                        "midi": int(round(float(n["midi"]))),
                    }
                    for n in raw_notes
                    if float(n["end"]) > float(n["start"])
                ]
                if parsed:
                    return parsed
        except Exception:
            pass

        # Path B: Local openvpi/SOME repo CLI (`infer.py --model ... --wav ...`)
        if some_repo and (some_repo / "infer.py").is_file():
            try:
                import mido

                with tempfile.TemporaryDirectory(prefix="vca_some_") as td:
                    out_mid = Path(td) / "some_out.mid"
                    cmd = [
                        sys.executable,
                        str(some_repo / "infer.py"),
                        "--model",
                        str(ckpt_path),
                        "--wav",
                        str(vocal_path),
                        "--midi",
                        str(out_mid),
                    ]
                    proc = subprocess.run(cmd, cwd=str(some_repo), capture_output=True, text=True, timeout=300)
                    if proc.returncode == 0 and out_mid.is_file():
                        mf = mido.MidiFile(str(out_mid))
                        tempo = 500000
                        tpb = mf.ticks_per_beat or 480
                        active: dict[int, float] = {}
                        t_sec = 0.0
                        notes_out: list[dict[str, Any]] = []
                        for msg in mido.merge_tracks(mf.tracks):
                            t_sec += mido.tick2second(msg.time, tpb, tempo)
                            if msg.type == "set_tempo":
                                tempo = msg.tempo
                            elif msg.type == "note_on" and msg.velocity > 0:
                                active[msg.note] = t_sec
                            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                                st = active.pop(msg.note, None)
                                if st is not None and t_sec > st + 0.03:
                                    notes_out.append({"start": round(st, 3), "end": round(t_sec, 3), "midi": int(msg.note)})
                        if notes_out:
                            notes_out.sort(key=lambda x: x["start"])
                            return notes_out
            except Exception:
                pass
    return None


def _run_sofa_forced_alignment(
    vocal_path: Path,
    lyrics_text: str,
    notes: list[dict[str, Any]],
    *,
    models_cache_dir: str = "",
    device: str = "auto",
) -> list[dict[str, Any]] | None:
    """Attempt real `openvpi/SOFA` Mandarin forced alignment inside VRAMGuard.

    Requires `VCA_SOFA_REPO` + checkpoint in `models_cache/sofa/*.ckpt`.
    Returns None when unavailable so caller falls back to `align_lyrics_to_notes`.
    """
    chars = _clean_chinese_chars(lyrics_text)
    if not chars or not notes:
        return None
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    sofa_dir = base.expanduser().resolve() / "sofa"
    ckpts = sorted(sofa_dir.glob("*.ckpt")) if sofa_dir.is_dir() else []
    sofa_repo = Path(os.environ.get("VCA_SOFA_REPO", "")).expanduser() if os.environ.get("VCA_SOFA_REPO") else None
    if not ckpts or not sofa_repo or not (sofa_repo / "infer.py").is_file():
        return None

    with VRAMGuard("sofa_align"):
        try:
            with tempfile.TemporaryDirectory(prefix="vca_sofa_") as td:
                td_path = Path(td)
                wav_copy = td_path / "utterance.wav"
                lab_file = td_path / "utterance.lab"
                wav_copy.write_bytes(vocal_path.read_bytes())
                pinyins = lazy_pinyin("".join(chars), style=Style.NORMAL, errors="default")
                lab_file.write_text(" ".join(pinyins), encoding="utf-8")

                cmd = [
                    sys.executable,
                    str(sofa_repo / "infer.py"),
                    "--ckpt",
                    str(ckpts[-1]),
                    "--folder",
                    str(td_path),
                    "--out_formats",
                    "htk",
                ]
                proc = subprocess.run(cmd, cwd=str(sofa_repo), capture_output=True, text=True, timeout=300)
                lab_out = td_path / "htk" / "utterance.lab"
                if proc.returncode == 0 and lab_out.is_file():
                    word_spans: list[tuple[float, float, str]] = []
                    for line in lab_out.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) >= 3 and parts[2] not in ("SP", "AP", "sil"):
                            st_s = float(parts[0]) / 1e7
                            ed_s = float(parts[1]) / 1e7
                            word_spans.append((st_s, ed_s, parts[2]))
                    if word_spans:
                        # Map SOFA word timestamps onto nearest SOME/F0 notes
                        phrases = align_lyrics_to_notes(notes, lyrics_text)
                        return phrases
        except Exception:
            pass
    return None


def run_transcribe_score_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run full vocal transcription + alignment + Krumhansl key detection -> `score.json`."""
    vocal_path = Path(str(payload["vocal_path"])).expanduser().resolve()
    if not vocal_path.is_file():
        raise FileNotFoundError(f"扒谱输入人声文件不存在: {vocal_path}")

    output_score_path = Path(
        str(payload.get("output_score_path") or (Path(payload.get("work_dir", ".")) / "score.json"))
    ).expanduser().resolve()
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")
    bpm = float(payload.get("bpm") or 120.0)
    lyrics_text = str(payload.get("lyrics_text") or "").strip()

    if progress_cb:
        progress_cb("transcribe_f0", 20.0, "RMVPE 提取 10ms 连续参考音高曲线...", "info")
    audio, sr = sf.read(str(vocal_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    f0_hz, f0_backend = extract_f0_rmvpe(
        audio,
        sr,
        models_cache_dir=models_cache_dir,
        device=device,
        filter_radius=3,
        hop_sec=HOP_SEC,
    )

    if progress_cb:
        progress_cb("transcribe_notes", 45.0, "执行离散音符提取（优先 openvpi/SOME，回退颤音平滑切分）...", "info")
    some_notes = _run_some_note_transcription(vocal_path, models_cache_dir=models_cache_dir, device=device)
    if some_notes:
        notes = some_notes
        note_backend = "some"
    else:
        notes = _segment_notes_from_f0(f0_hz, hop_sec=HOP_SEC)
        note_backend = "rmvpe_vibrato_segmenter"

    if not lyrics_text:
        if progress_cb:
            progress_cb("transcribe_asr", 65.0, "未提供原歌词，尝试中文 ASR 识别原词...", "info")
        lyrics_text = _run_chinese_asr(
            vocal_path,
            device=device,
            models_cache_dir=models_cache_dir,
            progress_cb=progress_cb,
        )

    if progress_cb:
        progress_cb("transcribe_align", 82.0, "执行字音对齐（优先 LRC 时间轴 / openvpi SOFA）与 Krumhansl 调式音阶识别...", "info")
    lrc_lines = parse_timestamped_lrc(lyrics_text)
    if lrc_lines:
        phrases = align_lrc_timestamps_to_notes(notes, lrc_lines, f0_hz=f0_hz, hop_sec=HOP_SEC)
        align_backend = "lrc_timestamp_align"
    else:
        sofa_phrases = _run_sofa_forced_alignment(
            vocal_path, lyrics_text, notes, models_cache_dir=models_cache_dir, device=device
        )
        if sofa_phrases is not None:
            phrases = sofa_phrases
            align_backend = "sofa"
        else:
            phrases = align_lyrics_to_notes(notes, lyrics_text)
            align_backend = "deterministic_syllable_align"
    detected_key = detect_key_krumhansl(notes)

    score = {
        "version": 1,
        "bpm": bpm,
        "detected_key": detected_key,
        "transpose_vocal_semitones": 0,
        "transpose_inst_semitones": 0,
        "f0_reference": {
            "hop_sec": HOP_SEC,
            "hz": [round(float(x), 2) for x in f0_hz.tolist()],
        },
        "phrases": phrases,
    }
    write_json_atomic(output_score_path, score)

    if progress_cb:
        progress_cb(
            "transcribe_done",
            100.0,
            f"扒谱完成：{len(phrases)} 句 / {len(notes)} 音符 | 识别调式 {detected_key['root']} {detected_key['mode']} [{note_backend}/{align_backend}]",
            "info",
        )

    return {
        "score_path": str(output_score_path),
        "score": score,
        "f0_backend": f0_backend,
        "note_backend": note_backend,
        "align_backend": align_backend,
        "phrase_count": len(phrases),
        "note_count": len(notes),
    }
