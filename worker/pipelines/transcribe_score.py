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
from worker.pipelines.lyric_alignment import assessment, calibrate, resegment_observations, text_key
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


def _resolve_models_cache(models_cache_dir: str = "") -> Path:
    if models_cache_dir:
        return Path(models_cache_dir).expanduser().resolve()
    env = os.environ.get("VCA_MODELS_CACHE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if sys.platform == "win32" and Path(r"D:\VCA_External\models_cache").exists():
        return Path(r"D:\VCA_External\models_cache").resolve()
    return (Path.home() / ".cache" / "vca_studio").resolve()


def _resolve_external_repo(env_var: str, folder_name: str, models_cache_dir: str = "") -> Path | None:
    candidates: list[Path] = []
    if os.environ.get(env_var, "").strip():
        candidates.append(Path(os.environ[env_var].strip()).expanduser())
    mc = _resolve_models_cache(models_cache_dir)
    candidates.append(mc / folder_name)
    candidates.append(mc.parent / folder_name)
    if sys.platform == "win32":
        candidates.append(Path(r"D:\VCA_External") / folder_name)
    for cand in candidates:
        try:
            r = cand.resolve()
        except Exception:
            continue
        if (r / "infer.py").is_file():
            return r
    return None


def _vpi_subprocess_env(models_cache_dir: str = "") -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    pkgs_candidates: list[Path] = []
    if os.environ.get("VCA_VPI_PKGS", "").strip():
        pkgs_candidates.append(Path(os.environ["VCA_VPI_PKGS"].strip()).expanduser())
    mc = _resolve_models_cache(models_cache_dir)
    pkgs_candidates.append(mc.parent / "vpi_pkgs")
    if sys.platform == "win32":
        pkgs_candidates.append(Path(r"D:\VCA_External\vpi_pkgs"))
    for cand in pkgs_candidates:
        if cand.is_dir():
            cur = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(cand.resolve()) + (os.pathsep + cur if cur else "")
            break
    return env


def _format_lrc_timestamp(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - mins * 60.0
    return f"[{mins:02d}:{rem:05.2f}]"


def _run_chinese_asr(
    vocal_path: Path,
    device: str = "auto",
    models_cache_dir: str = "",
    progress_cb: ProgressCallback | None = None,
    offline_mode: bool = False,
    observed_rows: list[dict] | None = None,
    need_word_timestamps: bool = False,
) -> str:
    """Transcribe Chinese lyrics via faster-whisper large-v3-turbo preserving `[mm:ss.xx]` timestamps."""
    eff_offline = bool(offline_mode) or (
        os.environ.get("VCA_OFFLINE_MODE", "").strip().lower() in ("1", "true", "yes")
    )
    try:
        cache_root = _resolve_models_cache(models_cache_dir) / "whisper"
        if eff_offline:
            # WhisperModel receives local_files_only below. Do not make a
            # local calibration request mutate subsequent jobs' network settings.
            if not cache_root.is_dir() or not any(cache_root.rglob("*")):
                if progress_cb:
                    progress_cb(
                        "transcribe_asr",
                        68.0,
                        f"离线模式下本地 Whisper 权重缺失 ({cache_root})，已跳过联网下载（请粘贴歌词后再重唱）。",
                        "warning",
                    )
                return ""
        else:
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            cache_root.mkdir(parents=True, exist_ok=True)

        from faster_whisper import WhisperModel

        model_name = os.environ.get("VCA_WHISPER_MODEL", "large-v3-turbo").strip() or "large-v3-turbo"
        dev = "cuda" if select_device(device) == "cuda" else "cpu"
        compute = "float16" if dev == "cuda" else "int8"
        if progress_cb:
            progress_cb("transcribe_asr", 66.0, f"加载 faster-whisper ({model_name}) 识别带时间轴歌词...", "info")
        with VRAMGuard("asr_faster_whisper") as guard:
            # The offline bundle may be a flat CTranslate2 model, not a Hub cache.
            if all((cache_root / f).is_file() for f in ("model.bin", "config.json")):
                model_name = str(cache_root)
            model = WhisperModel(
                model_name,
                device=dev,
                compute_type=compute,
                download_root=str(cache_root),
                local_files_only=eff_offline,
            )
            guard.track(model)
            segments, _ = model.transcribe(str(vocal_path), language="zh", vad_filter=True, word_timestamps=need_word_timestamps)
            lines: list[str] = []
            for seg in segments:
                txt = (seg.text or "").strip()
                if not txt:
                    continue
                st, ed = float(seg.start), float(seg.end)
                if not (math.isfinite(st) and math.isfinite(ed) and 0 <= st < ed):
                    continue
                if observed_rows is not None:
                    observed_rows.append({
                        "start": st, "end": ed, "text": txt,
                        "words": [{"start": w.start, "end": w.end, "text": w.word,
                                   "weak": getattr(w, "probability", 1.0) < 0.5}
                                  for w in (getattr(seg, "words", None) or [])],
                        "weak": float(getattr(seg, "no_speech_prob", 0.0)) > 0.60
                                or float(getattr(seg, "avg_logprob", 0.0)) < -1.0,
                    })
                ts = _format_lrc_timestamp(st)
                lines.append(f"{ts} {txt}")
            return "\n".join(lines)
    except Exception as exc:
        if progress_cb:
            progress_cb("transcribe_asr", 68.0, f"中文 ASR 自动识词失败（保留音符，请手动粘贴原歌词）: {exc}", "warning")
        return ""


import copy

from vca_candidate import detect_lyrics_language, normalize_lyric_provenance

_SINGING_POLYPHONE_PINYINS: dict[str, list[tuple[str, int]]] = {
    "长大": [("zhang", 3), ("da", 4)],
    "长夜": [("chang", 2), ("ye", 4)],
    "音乐": [("yin", 1), ("yue", 4)],
    "快乐": [("kuai", 4), ("le", 4)],
    "曾经": [("ceng", 2), ("jing", 1)],
    "重逢": [("chong", 2), ("feng", 2)],
    "重要": [("zhong", 4), ("yao", 4)],
    "朝霞": [("zhao", 1), ("xia", 2)],
    "朝着": [("chao", 2), ("zhe", 5)],
    "着迷": [("zhao", 2), ("mi", 2)],
    "看着": [("kan", 4), ("zhe", 5)],
    "还有": [("hai", 2), ("you", 3)],
    "还给": [("huan", 2), ("gei", 3)],
    "觉得": [("jue", 2), ("de", 5)],
    "睡觉": [("shui", 4), ("jiao", 4)],
    "寂寞": [("ji", 4), ("mo", 4)],
    "落寞": [("luo", 4), ("mo", 4)],
    "行囊": [("xing", 2), ("nang", 2)],
    "银行": [("yin", 2), ("hang", 2)],
    "倔强": [("jue", 2), ("jiang", 4)],
    "坚强": [("jian", 1), ("qiang", 2)],
    "模样": [("mu", 2), ("yang", 4)],
    "模糊": [("mo", 2), ("hu", 2)],
    "仿佛": [("fang", 3), ("fu", 2)],
    "薄荷": [("bo", 4), ("he", 5)],
    "单薄": [("dan", 1), ("bo", 2)],
}


def _chars_to_pinyins_and_tones(chars: list[str]) -> tuple[list[str], list[int]]:
    """Convert singable characters to singing-aware pinyins and Mandarin tone numbers (1-5)."""
    if not chars:
        return [], []
    joined = "".join(chars)
    base_py = list(lazy_pinyin(joined, style=Style.NORMAL, errors="default"))
    tone_py = list(lazy_pinyin(joined, style=Style.TONE3, neutral_tone_with_five=True, errors="default"))

    while len(base_py) < len(chars):
        base_py.append(chars[len(base_py)])
    tones: list[int] = []
    for item in tone_py:
        tones.append(int(item[-1]) if item and item[-1].isdigit() else 5)
    while len(tones) < len(chars):
        tones.append(5)

    for word, overrides in _SINGING_POLYPHONE_PINYINS.items():
        start = 0
        while True:
            idx = joined.find(word, start)
            if idx < 0:
                break
            for offset, (py_v, tone_v) in enumerate(overrides):
                if idx + offset < len(base_py):
                    base_py[idx + offset] = py_v
                    tones[idx + offset] = tone_v
            start = idx + len(word)

    return base_py[: len(chars)], tones[: len(chars)]


def _clamp_phrase_boundaries(phrases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee no phrase or note timeline crosses into the next phrase's start."""
    for i in range(len(phrases) - 1):
        cur = phrases[i]
        nxt_start = float(phrases[i + 1].get("start") or 0.0)
        if nxt_start <= 0.0:
            continue
        notes = cur.get("notes") or []
        if float(cur.get("end") or 0.0) > nxt_start:
            cur["end"] = round(nxt_start, 3)
        if notes:
            p_start = float(cur.get("start") or notes[0]["start"])
            if float(notes[-1]["end"]) > nxt_start:
                # Compress notes proportionally inside [p_start, nxt_start] so order & durations stay valid
                avail = max(0.02, nxt_start - p_start)
                orig_span = max(0.02, float(notes[-1]["end"]) - p_start)
                scale = min(1.0, avail / orig_span)
                for n in notes:
                    n["start"] = round(p_start + (float(n["start"]) - p_start) * scale, 3)
                    n["end"] = round(min(nxt_start, p_start + (float(n["end"]) - p_start) * scale), 3)
                cur["end"] = round(min(nxt_start, float(notes[-1]["end"])), 3)
    return phrases


def _apply_phrase_lyric_metadata(
    phrase: dict[str, Any],
    *,
    source: str,
    requested_language: str = "",
) -> dict[str, Any]:
    """Attach explicit provenance fields (source, language, confirmation, verification, revision)."""
    text = str(phrase.get("new_lyrics") or phrase.get("orig_lyrics") or "")
    eff_source = source if text else "missing"
    lang = detect_lyrics_language(text, requested_language=requested_language)
    confirmed = eff_source in ("provided", "confirmed")
    # Q04 hard guard: Chinese ASR MUST NEVER be auto-marked as Cantonese/Min-Nan verified
    if eff_source == "asr" and lang in ("yue", "nan"):
        pron_verified = False
    elif lang == "zh" and confirmed:
        pron_verified = True
    else:
        pron_verified = False

    phrase["lyrics_source"] = eff_source
    phrase["lyrics_language"] = lang
    phrase["lyrics_confirmed"] = confirmed
    phrase["pronunciation_verified"] = pron_verified
    phrase.setdefault("lyrics_revision", 0)
    return phrase


def merge_confirmed_lyrics_into_phrases(
    new_phrases: list[dict[str, Any]],
    existing_phrases: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Preserve manually confirmed phrases so re-running ASR never overwrites human-confirmed lyrics."""
    if not existing_phrases:
        return new_phrases
    confirmed_list = [
        p
        for p in existing_phrases
        if isinstance(p, dict)
        and (
            bool(p.get("lyrics_confirmed"))
            or str(p.get("lyrics_source") or "").strip().lower() == "confirmed"
        )
        and str(p.get("new_lyrics") or p.get("orig_lyrics") or "").strip()
    ]
    if not confirmed_list:
        return new_phrases

    # Source IDs are sequential and can be re-used for entirely different
    # phrases after a crop/resegment. Keep confirmed original intervals in
    # place; do not paste their words into new intervals based on ID or order.
    locked = [copy.deepcopy(p) for p in confirmed_list]
    for row in locked:
        row["lyrics_source"] = "confirmed"
        row["lyrics_confirmed"] = True
    def overlaps(a, b):
        return min(float(a["end"]), float(b["end"])) > max(float(a["start"]), float(b["start"]))
    kept = []
    used = {str(p.get("id") or "") for p in locked}
    for phr in new_phrases:
        if any(overlaps(phr, row) for row in locked):
            continue
        row = copy.deepcopy(phr)
        if row.get("id") in used:
            i = 1
            while f"reassigned_{i:04d}" in used:
                i += 1
            row["id"] = f"reassigned_{i:04d}"
            for j, note in enumerate(row.get("notes") or []):
                note["id"] = f"{row['id']}_n{j+1:03d}"
        used.add(row.get("id"))
        kept.append(row)
    return sorted(locked + kept, key=lambda p: float(p["start"]))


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
    raw_lines = (lrc_text or "").splitlines()
    off = 0.0
    for raw in raw_lines:
        m_off = re.fullmatch(r"\[offset:\s*([+-]?\d{1,8})\s*\]", raw.strip(), re.I)
        if m_off:
            off = int(m_off.group(1)) / 1000.0
    for raw in raw_lines:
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
            if secs < 60:
                entries.append((max(0.0, round(mins * 60.0 + secs + frac - off, 3)), txt))

    if not entries:
        return []
    entries = sorted(dict.fromkeys(entries), key=lambda x: x[0])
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

        measured = "matched" in line
        if measured:
            # Local ASR supplied a real dry-take interval. Do not expand a
            # short last line beyond EOF to meet synthetic per-character minima.
            if ed <= st:
                continue
            grp = [
                {**n, "start": max(st, float(n["start"])), "end": min(ed, float(n["end"]))}
                for n in grp if min(ed, float(n["end"])) - max(st, float(n["start"])) >= 0.005
            ]
        observed_note_count = len(grp)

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
            next_st = float(lrc_lines[p_idx + 1]["start"]) if (p_idx + 1 < len(lrc_lines)) else None
            upper_ed = min(ed, next_st) if next_st is not None else ed
            avail = (upper_ed - st) if measured else max(0.05, upper_ed - st)
            step = (avail / max(1, len(chars))) if measured or next_st is not None else max(0.14, avail / max(1, len(chars)))
            grp = [
                {
                    "start": round(st + ci * step, 3),
                    "end": round(min(upper_ed, st + (ci + 1) * step) if next_st is not None else (st + (ci + 1) * step), 3),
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

            # Guarantee every character gets a note (never drop lyrics on rapid syllables), clamped before next line
            if len(grp) < len(chars):
                next_st = float(lrc_lines[p_idx + 1]["start"]) if (p_idx + 1 < len(lrc_lines)) else None
                g_start = float(grp[0]["start"])
                g_end = max(g_start + 0.08 * len(chars), float(grp[-1]["end"]))
                if next_st is not None:
                    g_end = min(g_end, max(g_start + 0.02, next_st))
                if measured:
                    g_end = min(ed, g_end)
                step = (g_end - g_start) / len(chars)
                rebuilt = []
                for ci in range(len(chars)):
                    c_t = g_start + (ci + 0.5) * step
                    nearest = min(grp, key=lambda n: abs(0.5 * (float(n["start"]) + float(n["end"])) - c_t))
                    rebuilt.append(
                        {
                            "start": round(g_start + ci * step, 3),
                            "end": round(min(g_end, g_start + (ci + 1) * step), 3),
                            "midi": int(nearest["midi"]),
                        }
                    )
                grp = rebuilt

        pid = f"phr_{len(phrases) + 1:03d}"
        pinyins, tones = _chars_to_pinyins_and_tones(chars)
        formatted_notes: list[dict[str, Any]] = []
        for n_idx, note in enumerate(grp):
            if n_idx < len(chars):
                ch = chars[n_idx]
                py = pinyins[n_idx] if n_idx < len(pinyins) else ch
                tone = int(tones[n_idx]) if n_idx < len(tones) else 5
                ntype = "lyric"
            else:
                ch = "-"
                py = "-"
                tone = 0
                ntype = "slur"
            formatted_notes.append(
                {
                    "id": f"{pid}_n{n_idx + 1:03d}",
                    "start": float(note["start"]),
                    "end": float(note["end"]),
                    "midi": int(note["midi"]),
                    "char": ch,
                    "pinyin": py,
                    "tone": tone,
                    "type": ntype,
                }
            )
        text = "".join(n["char"] for n in formatted_notes if n["type"] == "lyric")
        phr_obj: dict[str, Any] = {
            "id": pid,
            "index": len(phrases),
            "start": formatted_notes[0]["start"],
            "end": formatted_notes[-1]["end"],
            "orig_lyrics": text,
            "new_lyrics": text,
            "lyric_modified": False,
            "pitch_modified": False,
            "dirty": False,
            "rendered_wav": "",
            "notes": formatted_notes,
        }
        if "matched" in line:
            phr_obj["_matched_local_row"] = p_idx
            phr_obj["_estimated_note_grid"] = observed_note_count < len(chars)
        _apply_phrase_lyric_metadata(phr_obj, source="provided" if text else "missing")
        phrases.append(phr_obj)
    return _clamp_phrase_boundaries(phrases)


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
        # Preserve the timing for manual correction, never synthesize placeholder syllables.
        if len(chars) > len(grp):
            grp = list(grp)
            while len(grp) < len(chars):
                i = max(range(len(grp)), key=lambda j: grp[j]["end"] - grp[j]["start"])
                note = grp[i]
                if note["end"] - note["start"] < 0.14:
                    break
                mid = round((note["start"] + note["end"]) / 2, 4)
                grp[i:i+1] = [dict(note, end=mid), dict(note, start=mid)]
        pinyins, tones = _chars_to_pinyins_and_tones(chars)
        formatted_notes: list[dict[str, Any]] = []
        for n_idx, note in enumerate(grp):
            if not chars:
                ch, py, tone, ntype = "", "", 0, "lyric"
            elif n_idx < len(chars):
                ch = chars[n_idx]
                py = pinyins[n_idx] if n_idx < len(pinyins) else ch
                tone = int(tones[n_idx]) if n_idx < len(tones) else 5
                ntype = "lyric"
            else:
                ch = "-"
                py = "-"
                tone = 0
                ntype = "slur"
            formatted_notes.append(
                {
                    "id": f"{pid}_n{n_idx + 1:03d}",
                    "start": float(note["start"]),
                    "end": float(note["end"]),
                    "midi": int(note["midi"]),
                    "char": ch,
                    "pinyin": py,
                    "tone": tone,
                    "type": ntype,
                }
            )
        text = "".join(n["char"] for n in formatted_notes if n["type"] == "lyric")
        phr_obj = {
            "id": pid,
            "index": p_idx,
            "start": formatted_notes[0]["start"],
            "end": formatted_notes[-1]["end"],
            "orig_lyrics": text,
            "new_lyrics": "".join(chars),
            "lyric_modified": False,
            "pitch_modified": False,
            "dirty": False,
            "rendered_wav": "",
            "notes": formatted_notes,
        }
        _apply_phrase_lyric_metadata(phr_obj, source="provided" if chars else "missing")
        phrases.append(phr_obj)
    return _clamp_phrase_boundaries(phrases)


def align_word_spans_to_notes(
    notes: list[dict[str, Any]],
    word_spans: list[tuple[float, float, str]],
    chars: list[str],
    *,
    phrase_gap_sec: float = 0.65,
    f0_hz: np.ndarray | None = None,
    hop_sec: float = HOP_SEC,
) -> list[dict[str, Any]]:
    """Map real SOFA syllable/word time spans `(start, end, label)` onto discrete SOME/F0 notes.

    - Multi-note syllables automatically mark subsequent notes as `type="slur"` (`-`).
    - Multi-syllable sustained notes are sliced cleanly at exact SOFA word boundaries.
    - Spans with no overlapping discrete note derive pitch from `f0_hz` or nearest note.
    """
    if not word_spans or not chars:
        return []

    spans = sorted(
        [(float(s), float(e), str(lbl)) for s, e, lbl in word_spans if float(e) > float(s)],
        key=lambda x: x[0],
    )
    if not spans:
        return []

    # Align span count 1:1 with chars (defensive if SOFA drops or splits a syllable)
    if len(spans) > len(chars):
        spans = spans[: len(chars)]
    elif len(spans) < len(chars):
        # Subdivide longest spans until count matches chars
        while len(spans) < len(chars):
            best_i = max(range(len(spans)), key=lambda i: spans[i][1] - spans[i][0])
            s0, e0, lbl = spans[best_i]
            mid = round(0.5 * (s0 + e0), 4)
            spans[best_i : best_i + 1] = [(s0, mid, lbl), (mid, e0, lbl)]

    tone_py = lazy_pinyin("".join(chars), style=Style.TONE3, neutral_tone_with_five=True, errors="default")
    norm_py = lazy_pinyin("".join(chars), style=Style.NORMAL, errors="default")

    def _tone_of(idx: int) -> int:
        if idx < len(tone_py) and tone_py[idx] and tone_py[idx][-1].isdigit():
            return int(tone_py[idx][-1])
        return 5

    def _fallback_midi(st: float, ed: float) -> int:
        if f0_hz is not None and len(f0_hz) > 0:
            i0 = max(0, int(st / hop_sec))
            i1 = min(len(f0_hz), max(i0 + 1, int(ed / hop_sec)))
            voiced = f0_hz[i0:i1]
            voiced = voiced[voiced > 45.0]
            if len(voiced) > 0:
                return int(round(69.0 + 12.0 * math.log2(float(np.median(voiced)) / 440.0)))
        if notes:
            mid_t = 0.5 * (st + ed)
            nearest = min(notes, key=lambda n: abs(0.5 * (float(n["start"]) + float(n["end"])) - mid_t))
            return int(nearest["midi"])
        return 60

    # Assign each discrete note to the word span with maximum temporal overlap
    span_notes: list[list[dict[str, Any]]] = [[] for _ in spans]
    for n in notes:
        ns, ne, nm = float(n["start"]), float(n["end"]), int(n["midi"])
        if ne <= ns:
            continue
        overlapping: list[tuple[int, float]] = []
        for si, (ws, we, _) in enumerate(spans):
            ov = min(ne, we) - max(ns, ws)
            if ov > 0.015:
                overlapping.append((si, ov))
        if not overlapping:
            continue
        if len(overlapping) == 1:
            si = overlapping[0][0]
            span_notes[si].append({"start": round(ns, 3), "end": round(ne, 3), "midi": nm})
        else:
            # Sustained note spanning multiple syllables -> slice cleanly at each span's intersection
            for si, _ in overlapping:
                ws, we, _ = spans[si]
                cs, ce = max(ns, ws), min(ne, we)
                if ce > cs + 0.015:
                    span_notes[si].append({"start": round(cs, 3), "end": round(ce, 3), "midi": nm})

    # Group aligned word spans into phrases separated by pauses >= phrase_gap_sec
    phrase_groups: list[list[int]] = [[0]]
    for i in range(1, len(spans)):
        if spans[i][0] - spans[i - 1][1] >= phrase_gap_sec:
            phrase_groups.append([i])
        else:
            phrase_groups[-1].append(i)

    phrases: list[dict[str, Any]] = []
    for p_idx, idx_group in enumerate(phrase_groups):
        pid = f"phr_{p_idx + 1:03d}"
        formatted_notes: list[dict[str, Any]] = []
        n_counter = 0
        for si in idx_group:
            ws, we, _ = spans[si]
            ch = chars[si]
            py = norm_py[si] if si < len(norm_py) else ch
            tone = _tone_of(si)
            assigned = sorted(span_notes[si], key=lambda x: x["start"])
            if not assigned:
                assigned = [{"start": round(ws, 3), "end": round(we, 3), "midi": _fallback_midi(ws, we)}]
            for j, seg_n in enumerate(assigned):
                n_counter += 1
                is_first = j == 0
                formatted_notes.append(
                    {
                        "id": f"{pid}_n{n_counter:03d}",
                        "start": float(seg_n["start"]),
                        "end": float(seg_n["end"]),
                        "midi": int(seg_n["midi"]),
                        "char": ch if is_first else "-",
                        "pinyin": py if is_first else "-",
                        "tone": tone if is_first else 0,
                        "type": "lyric" if is_first else "slur",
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
                "lyric_modified": False,
                "pitch_modified": False,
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
    base = _resolve_models_cache(models_cache_dir)
    some_dir = base / "some"
    ckpts = sorted(some_dir.rglob("*.ckpt")) if some_dir.is_dir() else []
    some_repo = _resolve_external_repo("VCA_SOME_REPO", "SOME", models_cache_dir)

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
                    proc = subprocess.run(
                        cmd,
                        cwd=str(some_repo),
                        env=_vpi_subprocess_env(models_cache_dir),
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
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
    f0_hz: np.ndarray | None = None,
    hop_sec: float = HOP_SEC,
) -> list[dict[str, Any]] | None:
    """Attempt real `qiuqiao/SOFA` Mandarin forced alignment inside VRAMGuard.

    Discovers `VCA_SOFA_REPO` or `D:\\VCA_External\\SOFA` + checkpoint in `models_cache/sofa/**/*.ckpt`.
    Maps real SOFA HTK word spans onto discrete SOME/F0 notes via `align_word_spans_to_notes`.
    """
    chars = _clean_chinese_chars(lyrics_text)
    if not chars or not notes or detect_lyrics_language("".join(chars)) != "zh":
        return None
    base = _resolve_models_cache(models_cache_dir)
    sofa_dir = base / "sofa"
    ckpts = sorted(sofa_dir.rglob("*.ckpt")) if sofa_dir.is_dir() else []
    sofa_repo = _resolve_external_repo("VCA_SOFA_REPO", "SOFA", models_cache_dir)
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
                proc = subprocess.run(
                    cmd,
                    cwd=str(sofa_repo),
                    env=_vpi_subprocess_env(models_cache_dir),
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                lab_out = td_path / "htk" / "utterance.lab"
                if proc.returncode == 0 and lab_out.is_file():
                    word_spans: list[tuple[float, float, str]] = []
                    for line in lab_out.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) >= 3 and parts[2] not in ("SP", "AP", "sil"):
                            st_s = float(parts[0]) / 1e7
                            ed_s = float(parts[1]) / 1e7
                            word_spans.append((st_s, ed_s, parts[2]))
                    # Only promote *observed* spans; splitting/truncating arbitrary
                    # phonemes into a target number of words is not word evidence.
                    expected = [str(x).casefold() for x in pinyins]
                    observed = [re.sub(r"[1-5]$", "", label.casefold()) for _, _, label in word_spans]
                    duration = sf.info(str(vocal_path)).duration
                    if (len(expected) == len(chars) and observed == expected and
                        all(0 <= st < ed <= duration + 0.001 for st, ed, _ in word_spans) and
                        all(a[1] <= b[0] for a, b in zip(word_spans, word_spans[1:]))):
                        result = align_word_spans_to_notes(
                            notes, word_spans, chars, f0_hz=f0_hz, hop_sec=hop_sec,
                        )
                        # Attach acoustic spans separately from note timing;
                        # a melisma may involve multiple notes for one word.
                        ws = iter(zip(chars, word_spans))
                        for phr in result:
                            words = []
                            for n in phr["notes"]:
                                if n["type"] == "lyric":
                                    ch, (st, ed, _) = next(ws)
                                    words.append({"text":ch,"start":round(st,4),"end":round(ed,4)})
                            phr["_acoustic_words"] = words
                        return result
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

    supplied = bool(lyrics_text)
    # Calibration is local-only: never download a model merely because a user
    # imported an LRC. In the no-text path preserve the job's offline policy.
    observed: list[dict] = []
    observed_text = _run_chinese_asr(
        vocal_path, device=device, models_cache_dir=models_cache_dir,
        progress_cb=progress_cb, offline_mode=supplied or bool(payload.get("offline_mode")), observed_rows=observed, need_word_timestamps=supplied,
    )
    if not observed:
        observed = parse_timestamped_lrc(observed_text)
    duration = len(audio) / sr
    requested_language = str(payload.get("lyrics_language") or "").strip().lower()
    timed_rows = parse_timestamped_lrc(lyrics_text)
    rows = timed_rows or [{"text": x.strip()} for x in lyrics_text.splitlines() if x.strip()]
    observed = resegment_observations(rows, observed) if supplied else observed
    spans, summary = calibrate(rows, observed, duration, timed=bool(timed_rows))
    if not supplied:
        spans = [dict(row, matched=False, row_index=None) for row in observed if row["start"] < duration]
        summary = dict(schema=1, status="needs_review" if spans else "missing", source="local_asr",
                       reason="asr_unconfirmed" if spans else "no_text", offset_sec=None, anchor_count=0)
    if progress_cb:
        progress_cb("transcribe_align", 82., "依据本机干声校准歌词；区分实测字界、行级锚点和待核对文本。", "info")

    align_backend = "local_asr_lrc" if supplied else "local_asr"
    if spans:
        for seg in spans:
            seg["end"] = min(duration, seg["end"])
        phrases = align_lrc_timestamps_to_notes(notes, spans, f0_hz=f0_hz, hop_sec=HOP_SEC)
    else:
        # Without independent anchors never place online lyrics on a made-up
        # time grid. Retain dry take's phrasing and suggest text separately.
        # User-entered plain text can still populate the legacy approximate
        # note layout, but it is clearly marked unsafe for auto-resinging.
        plain = lyrics_text if supplied and not timed_rows and summary["reason"] != "input_out_of_bounds" else ""
        provisional_sofa = _run_sofa_forced_alignment(
            vocal_path, plain, notes, models_cache_dir=models_cache_dir, device=device,
            f0_hz=f0_hz, hop_sec=HOP_SEC,
        ) if plain and requested_language in ("", "zh") else None
        if provisional_sofa:
            phrases = provisional_sofa
            for phr in phrases:
                phr.pop("_acoustic_words", None)
            align_backend = "sofa_unconfirmed"
        else:
            phrases = align_lyrics_to_notes(notes, plain)
            align_backend = "deterministic_syllable_align"
    verified_words = {}
    matched = [seg for seg in spans if seg.get("matched")]
    # SOFA is Mandarin-only. A transcript supplied to a forced aligner is not
    # independently verified: require every local ASR row to have lexical support
    # before pairing any phoneme timings to text. Process only the actual crop.
    if (matched and len(matched) == len(spans) and requested_language in ("", "zh")
            and detect_lyrics_language("".join(s["text"] for s in spans)) == "zh"):
        sofa = _run_sofa_forced_alignment(
            vocal_path, "\n".join(seg["text"] for seg in spans), notes,
            models_cache_dir=models_cache_dir, device=device, f0_hz=f0_hz, hop_sec=HOP_SEC,
        )
        words = [w for p in (sofa or []) for w in p.get("_acoustic_words", [])]
        expected = [list(text_key(seg["text"])) for seg in spans]
        if [w["text"] for w in words] == [c for line in expected for c in line]:
            pos = 0
            for i, chars in enumerate(expected):
                these = words[pos:pos+len(chars)]
                pos += len(chars)
                if (these and abs(these[0]["start"] - spans[i]["start"]) <= 0.85
                        and (i + 1 == len(spans) or these[-1]["end"] <= spans[i+1]["start"] + 0.15)):
                    verified_words[i] = these
        if verified_words:
            align_backend = "local_asr_sofa"

    levels = []
    for i, seg in enumerate(spans):
        # Reject confidence in lexical-only anchors over silence or unsupported
        # voice timing. F0 alone never establishes text identity.
        j0, j1 = max(0, int(seg["start"] / HOP_SEC)), min(len(f0_hz), math.ceil(seg["end"] / HOP_SEC))
        if j1 <= j0 or np.count_nonzero(f0_hz[j0:j1] > 45) < 3:
            seg["matched"] = False
    for phrase in phrases:
        idx = phrase.pop("_matched_local_row", None)
        estimated_grid = phrase.pop("_estimated_note_grid", False)
        seg = spans[idx] if idx is not None else None
        reliable = bool(seg and seg.get("matched"))
        has_text = bool(phrase.get("new_lyrics"))
        # A note segmentation can truncate/skip or assign characters; neither
        # trusted words nor calibrated lines may survive an incomplete mapping.
        if reliable and (text_key(phrase["new_lyrics"]) != text_key(seg["text"])
                         or abs(phrase["start"] - seg["start"]) > 0.85):
            reliable = False
        evidence = assessment("aligned", "local_asr", "line", "lexical_time_anchor") if reliable else assessment(
            "needs_review" if has_text else "missing",
            "local_asr" if seg else "note_heuristic", "none", summary["reason"],
        )
        if reliable and idx in verified_words:
            words_for_phrase = verified_words[idx]
            # Constrain evidence to phrase, validate correspondence with the edit
            # engine's real notes. Never silently substitute note starts as words.
            if (words_for_phrase and all(0 <= w["start"] < w["end"] <= duration for w in words_for_phrase)
                    and (idx + 1 == len(spans) or words_for_phrase[-1]["end"] <= spans[idx+1]["start"])):
                syl = [(w["start"], w["end"], w["text"]) for w in words_for_phrase]
                # Bind the edit engine's notes to the same acoustic boundaries
                # the player highlights, including pitched portions of slurs.
                strict = align_word_spans_to_notes(
                    notes, syl, [w["text"] for w in words_for_phrase],
                    phrase_gap_sec=float("inf"), f0_hz=f0_hz, hop_sec=HOP_SEC,
                )
                wn = -1
                for j, n in enumerate(strict[0]["notes"]):
                    if n["type"] == "lyric":
                        wn += 1
                    w = words_for_phrase[wn]
                    next_in_word = j+1 < len(strict[0]["notes"]) and strict[0]["notes"][j+1]["type"] == "slur"
                    n["start"] = w["start"] if n["type"] == "lyric" else max(w["start"], n["start"])
                    n["end"] = min(w["end"], n["end"]) if next_in_word else w["end"]
                    n["id"] = f"{phrase['id']}_n{j+1:03d}"
                rebuilt = strict[0]["notes"]
                if all(n["end"] > n["start"] for n in rebuilt) and all(
                        n0["end"] <= n1["start"] for n0,n1 in zip(rebuilt, rebuilt[1:])):
                    phrase.update(notes=rebuilt, start=rebuilt[0]["start"], end=rebuilt[-1]["end"])
                    evidence = assessment("aligned", "local_asr_sofa", "word", "verified_syllable_spans")
                    evidence["words"] = words_for_phrase
        phrase["lyric_alignment"] = evidence
        levels.append(evidence["status"])
        # Trusting the *line* for subtitles does not imply that a fabricated
        # rapid-syllable grid is usable by an automatic resinger.
        if reliable and estimated_grid and evidence["level"] != "word":
            source = "unverified"
            evidence["reason"] = "line_verified_word_grid_estimated"
        else:
            source = "provided" if reliable else ("asr" if seg else "unverified") if has_text else "missing"
        _apply_phrase_lyric_metadata(phrase, source=source, requested_language=requested_language)
    if "aligned" not in levels:
        summary["status"] = "needs_review" if supplied or observed else "missing"
    elif any(x != "aligned" for x in levels):
        summary["status"] = "partial"
    if supplied:
        # Store reference text once at cover level (lyrics_text already exists).
        # Avoid duplicating large provider payloads and retain sufficient provenance.
        summary["reference_format"] = "lrc" if timed_rows else "text"
    existing_phrases = payload.get("confirmed_phrases")
    if existing_phrases is None and isinstance(payload.get("existing_score"), dict):
        existing_phrases = payload["existing_score"].get("phrases")
    if existing_phrases:
        phrases = merge_confirmed_lyrics_into_phrases(phrases, existing_phrases)
    else:
        phrases = _clamp_phrase_boundaries(phrases)
    detected_key = detect_key_krumhansl(notes)

    score = {
        "version": 1,
        "lyric_alignment": summary,
        "bpm": bpm,
        "detected_key": detected_key,
        "transpose_vocal_semitones": 0,
        "transpose_inst_semitones": 0,
        "f0_reference": {
            "hop_sec": HOP_SEC,
            "start_offset_sec": 0.0,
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
