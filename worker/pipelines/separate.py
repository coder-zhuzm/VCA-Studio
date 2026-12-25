"""Three-stage high-fidelity vocal separation pipeline (Section 4.1).

Strictly loads ONE model at a time and releases VRAM inside `finally` after every stage
to guarantee peak VRAM < 5.5 GB on RTX 2060S (8GB):
  Stage 1: BS-Roformer / Mel-Band-Roformer -> vocals_all.wav + instrumental.wav
  Stage 2: Mel-Band-Roformer Karaoke       -> lead_raw.wav + backing_harmonies.wav
  Stage 3: Mel-Band-Roformer DeReverb      -> lead_dry.wav
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

import soundfile as sf

from worker.vram_guard import VRAMGuard, release_vram

ProgressCallback = Callable[[str, float, str, str], None]

DEFAULT_MODELS = {
    "main_vocal": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "main_vocal_fallback": "mel_band_roformer_kim_ft_unwa.ckpt",
    "karaoke": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "dereverb": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "dereverb_fallback": "UVR-DeEcho-DeReverb.pth",
}

_TAG_GROUP_RE = re.compile(r"[\(\[（【]([^()\[\]（）【】]+)[\)\]）】]")

_STAGE_ROLE_ALIASES: dict[str, dict[str, set[str]]] = {
    "main": {
        "vocals": {"vocals", "vocal", "voice", "lead", "leadvocal", "leadvocals", "primary", "人声", "主唱"},
        "instrumental": {
            "instrumental",
            "inst",
            "accompaniment",
            "accomp",
            "other",
            "novocals",
            "novocal",
            "music",
            "karaoke",
            "backing",
            "secondary",
            "伴奏",
        },
    },
    "karaoke": {
        "lead": {"vocals", "vocal", "lead", "leadvocal", "leadvocals", "mainvocal", "mainvocals", "primary", "主唱"},
        "backing": {
            "instrumental",
            "inst",
            "backing",
            "backingvocal",
            "backingvocals",
            "harmony",
            "harmonies",
            "other",
            "secondary",
            "karaoke",
            "novocals",
            "novocal",
            "accompaniment",
            "和声",
            "伴唱",
        },
    },
    "dereverb": {
        "dry": {"noreverb", "noecho", "dry", "clean", "dereverb", "nodelay", "去混响", "干声"},
        "reverb": {"reverb", "echo", "wet", "residual", "reverbonly", "echoonly", "混响", "残响"},
    },
}


class StemSelectionError(RuntimeError):
    """Recoverable error raised when separation outputs are missing, duplicated, or ambiguous."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        model_filename: str,
        reason: str,
        candidates: list[dict[str, Any]],
        recoverable: bool = True,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.model_filename = model_filename
        self.reason = reason
        self.candidates = candidates
        self.recoverable = recoverable

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "model_filename": self.model_filename,
            "reason": self.reason,
            "candidates": self.candidates,
            "recoverable": self.recoverable,
            "message": str(self),
        }


def _normalize_stem_token(raw: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(raw or "").strip().lower())


def _strip_prefix_ci(text: str, prefix: str) -> str:
    if not prefix:
        return text
    if text.lower().startswith(prefix.lower()):
        return text[len(prefix) :].lstrip(" _-.")
    return text


def _strip_suffix_ci(text: str, suffix: str) -> str:
    if not suffix:
        return text
    if text.lower().endswith(suffix.lower()):
        return text[: len(text) - len(suffix)].rstrip(" _-.")
    return text


def _extract_stem_tag_from_filename(
    path: Path,
    *,
    input_stem: str = "",
    model_stems: tuple[str, ...] = (),
) -> tuple[str, str]:
    """Extract normalized stem tag from a separator output filename, ignoring input prefix & model suffix.

    Returns `(normalized_tag, raw_tag)`.
    """
    remainder = path.stem
    if input_stem:
        remainder = _strip_prefix_ci(remainder, input_stem)
    for ms in model_stems:
        if ms:
            remainder = _strip_suffix_ci(remainder, ms)

    matches = _TAG_GROUP_RE.findall(remainder)
    if matches:
        # audio-separator formats outputs as `<input>_(<StemTag>)_<model>.wav`.
        # After stripping the input stem prefix, the first bracketed group is the stem tag.
        raw_tag = matches[0].strip()
        return _normalize_stem_token(raw_tag), raw_tag

    # Fallback when separator omits parentheses: inspect remaining non-model tokens only.
    cleaned = remainder.strip(" _-.")
    if cleaned:
        norm = _normalize_stem_token(cleaned)
        if norm:
            return norm, cleaned
    return "", ""


def _validate_audio_file(path: Path, *, stage: str, model_filename: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Ensure the selected stem path exists, is readable, and has non-zero audio duration."""
    if not path.is_file():
        raise StemSelectionError(
            f"[{stage}] 选中的音轨文件不存在: {path}",
            stage=stage,
            model_filename=model_filename,
            reason="file_missing",
            candidates=candidates,
        )
    size = path.stat().st_size
    if size <= 0:
        raise StemSelectionError(
            f"[{stage}] 选中的音轨文件为空 (0 bytes): {path.name}",
            stage=stage,
            model_filename=model_filename,
            reason="empty_file",
            candidates=candidates,
        )
    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise StemSelectionError(
            f"[{stage}] 音轨文件不可读 ({path.name}): {exc}",
            stage=stage,
            model_filename=model_filename,
            reason="unreadable_audio",
            candidates=candidates,
        ) from exc
    duration_sec = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    if info.frames <= 0 or duration_sec < 0.01:
        raise StemSelectionError(
            f"[{stage}] 音轨时长异常 ({duration_sec:.4f}s): {path.name}",
            stage=stage,
            model_filename=model_filename,
            reason="invalid_duration",
            candidates=candidates,
        )
    return {
        "path": str(path),
        "samplerate": int(info.samplerate),
        "frames": int(info.frames),
        "duration_sec": round(duration_sec, 4),
    }


def _resolve_stage_override(
    stem_overrides: dict[str, Any] | None,
    stage: str,
    model_filename: str,
) -> dict[str, str]:
    if not stem_overrides or not isinstance(stem_overrides, dict):
        return {}
    # Prefer exact model-specific mapping, then stage-level mapping
    raw = stem_overrides.get(model_filename) or stem_overrides.get(Path(model_filename).stem) or stem_overrides.get(stage)
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v}


def resolve_stage_stems(
    outputs: list[tuple[Path, str | None]],
    *,
    stage: str,
    input_wav: Path,
    model_filename: str,
    fallback_model: str | None = None,
    required_roles: tuple[str, ...],
    optional_roles: tuple[str, ...] = (),
    stem_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Resolve separator outputs strictly by metadata or model output stem tag (never by index guessing)."""
    if not outputs:
        raise StemSelectionError(
            f"[{stage}] 分离器未产出任何音频文件 ({model_filename})",
            stage=stage,
            model_filename=model_filename,
            reason="no_outputs",
            candidates=[],
        )

    role_aliases = _STAGE_ROLE_ALIASES.get(stage, {})
    model_stems = tuple(
        s
        for s in (
            Path(model_filename).stem if model_filename else "",
            Path(fallback_model).stem if fallback_model else "",
        )
        if s
    )
    input_stem = input_wav.stem

    candidates: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for path, meta_label in outputs:
        resolved_p = path.resolve()
        if resolved_p in seen_paths:
            raise StemSelectionError(
                f"[{stage}] 分离器返回了重复的文件路径: {resolved_p.name}",
                stage=stage,
                model_filename=model_filename,
                reason="duplicate_path",
                candidates=candidates,
            )
        seen_paths.add(resolved_p)

        if meta_label and str(meta_label).strip():
            raw_tag = str(meta_label).strip()
            norm_tag = _normalize_stem_token(raw_tag)
            source = "separator_metadata"
        else:
            norm_tag, raw_tag = _extract_stem_tag_from_filename(
                resolved_p,
                input_stem=input_stem,
                model_stems=model_stems,
            )
            source = "filename_tag" if norm_tag else "unknown"

        candidates.append(
            {
                "path": str(resolved_p),
                "filename": resolved_p.name,
                "raw_tag": raw_tag,
                "normalized_tag": norm_tag,
                "source": source,
                "matched_role": None,
            }
        )

    overrides = _resolve_stage_override(stem_overrides, stage, model_filename)
    all_roles = tuple(required_roles) + tuple(optional_roles)
    role_matches: dict[str, list[dict[str, Any]]] = {r: [] for r in all_roles}

    # First pass: apply explicit user/remembered overrides if provided
    overridden_paths: set[str] = set()
    for role in all_roles:
        ov_val = overrides.get(role)
        if not ov_val:
            continue
        ov_norm = _normalize_stem_token(ov_val)
        matched = [
            c
            for c in candidates
            if c["path"] == ov_val
            or c["filename"] == ov_val
            or (ov_norm and c["normalized_tag"] == ov_norm)
            or (ov_norm and _normalize_stem_token(Path(c["filename"]).stem) == ov_norm)
        ]
        if len(matched) != 1:
            raise StemSelectionError(
                f"[{stage}] 手动音轨映射 '{role}={ov_val}' 命中了 {len(matched)} 个候选文件，请重新确认音轨。",
                stage=stage,
                model_filename=model_filename,
                reason="override_mismatch",
                candidates=candidates,
            )
        cand = matched[0]
        if cand["path"] in overridden_paths:
            raise StemSelectionError(
                f"[{stage}] 手动音轨映射将多个声部指向同一文件: {cand['filename']}",
                stage=stage,
                model_filename=model_filename,
                reason="override_duplicate_target",
                candidates=candidates,
            )
        cand["matched_role"] = role
        cand["source"] = "manual_override"
        role_matches[role].append(cand)
        overridden_paths.add(cand["path"])

    # Second pass: match remaining candidates strictly against known semantic aliases
    for cand in candidates:
        if cand["matched_role"] is not None:
            continue
        norm_tag = cand["normalized_tag"]
        if not norm_tag:
            continue
        matched_roles = [r for r in all_roles if norm_tag in role_aliases.get(r, set())]
        if len(matched_roles) == 1:
            r = matched_roles[0]
            cand["matched_role"] = r
            role_matches[r].append(cand)
        elif len(matched_roles) > 1:
            raise StemSelectionError(
                f"[{stage}] 标签 '{cand['raw_tag']}' 同时匹配多个声部 {matched_roles}，请人工确认音轨。",
                stage=stage,
                model_filename=model_filename,
                reason="ambiguous_tag",
                candidates=candidates,
            )

    # Special safe handling for older UVR DeReverb models outputting `(Vocals)` + `(Reverb)`
    if stage == "dereverb" and not role_matches.get("dry") and len(role_matches.get("reverb", [])) == 1:
        unmatched_vocals = [
            c
            for c in candidates
            if c["matched_role"] is None and c["normalized_tag"] in {"vocals", "vocal", "lead"}
        ]
        if len(unmatched_vocals) == 1:
            unmatched_vocals[0]["matched_role"] = "dry"
            role_matches["dry"].append(unmatched_vocals[0])

    # Check for duplicate role assignments across all roles
    for role, matches in role_matches.items():
        if len(matches) > 1:
            raise StemSelectionError(
                f"[{stage}] 声部 '{role}' 命中了重复文件 ({[m['filename'] for m in matches]})，拒绝猜测。",
                stage=stage,
                model_filename=model_filename,
                reason=f"duplicate_role:{role}",
                candidates=candidates,
            )

    # Check for missing required roles
    missing = [r for r in required_roles if len(role_matches.get(r, [])) == 0]
    if missing:
        raise StemSelectionError(
            f"[{stage}] 缺少必需声部 {missing}（模型: {model_filename}，候选: {[c['filename'] for c in candidates]}）。请检查模型输出或手动选择音轨。",
            stage=stage,
            model_filename=model_filename,
            reason=f"missing_role:{','.join(missing)}",
            candidates=candidates,
        )

    # Reject unknown extra files if any required role could be confused (e.g., 2 files where one is unknown)
    unmatched_unknowns = [c for c in candidates if c["matched_role"] is None]
    if stage in ("main", "karaoke") and unmatched_unknowns:
        raise StemSelectionError(
            f"[{stage}] 存在无法识别声部标签的输出文件 ({[c['filename'] for c in unmatched_unknowns]})，拒绝盲猜。",
            stage=stage,
            model_filename=model_filename,
            reason="unknown_stem_tag",
            candidates=candidates,
        )

    selected: dict[str, Path] = {}
    audio_stats: dict[str, Any] = {}
    used_paths: set[Path] = set()
    for role in all_roles:
        matches = role_matches.get(role) or []
        if not matches:
            continue
        chosen_path = Path(matches[0]["path"]).resolve()
        if chosen_path in used_paths:
            raise StemSelectionError(
                f"[{stage}] 不同声部指向了同一个文件: {chosen_path.name}",
                stage=stage,
                model_filename=model_filename,
                reason="duplicate_selected_path",
                candidates=candidates,
            )
        used_paths.add(chosen_path)
        audio_stats[role] = _validate_audio_file(
            chosen_path,
            stage=stage,
            model_filename=model_filename,
            candidates=candidates,
        )
        selected[role] = chosen_path

    diagnostics = {
        "stage": stage,
        "model_filename": model_filename,
        "input_filename": input_wav.name,
        "candidates": candidates,
        "selected": {r: str(p) for r, p in selected.items()},
        "audio_stats": audio_stats,
    }
    return selected, diagnostics


def _resolve_model_dir(payload: dict[str, Any]) -> Path:
    cache_root = payload.get("models_cache_dir") or os.environ.get("VCA_MODELS_CACHE")
    if cache_root:
        p = Path(str(cache_root)).expanduser().resolve() / "audio_separator"
    else:
        p = Path.home() / ".cache" / "vca_studio" / "audio_separator"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _extract_separator_stem_map(sep: Any, stage_dir: Path) -> dict[Path, str]:
    """Collect optional explicit path->stem_label metadata from separator instances."""
    label_map: dict[Path, str] = {}
    for attr in ("output_stem_map", "stem_map", "output_stems"):
        raw = getattr(sep, attr, None)
        if not isinstance(raw, dict):
            continue
        for k, v in raw.items():
            # Support both {path: label} and {label: path}
            kp = Path(str(k))
            vp = Path(str(v))
            if kp.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".m4a"} or kp.exists():
                p = kp if kp.is_absolute() else (stage_dir / kp)
                label_map[p.resolve()] = str(v)
            elif vp.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".m4a"} or vp.exists():
                p = vp if vp.is_absolute() else (stage_dir / vp)
                label_map[p.resolve()] = str(k)
    return label_map


def _is_offline_mode(offline_mode: bool = False) -> bool:
    if offline_mode:
        return True
    return os.environ.get("VCA_OFFLINE_MODE", "").strip().lower() in ("1", "true", "yes")


def _run_audio_separator_stage(
    input_wav: Path,
    stage_dir: Path,
    model_filename: str,
    model_dir: Path,
    fallback_model: str | None = None,
    separator_factory: Any = None,
    offline_mode: bool = False,
) -> tuple[list[tuple[Path, str | None]], str]:
    """Run one audio-separator model inside VRAMGuard and unconditionally free GPU memory.

    Returns `(outputs_with_optional_stem_labels, actual_model_filename)`.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    eff_offline = _is_offline_mode(offline_mode)

    if eff_offline and separator_factory is None:
        primary_path = model_dir / model_filename
        fallback_path = (model_dir / fallback_model) if fallback_model else None
        primary_ok = primary_path.is_file() and primary_path.stat().st_size > 0
        fallback_ok = bool(fallback_path and fallback_path.is_file() and fallback_path.stat().st_size > 0)
        if not primary_ok and not fallback_ok:
            expected = [model_filename] + ([fallback_model] if fallback_model else [])
            raise FileNotFoundError(
                f"离线模式已启用，但分离权重缺失：{', '.join(expected)}（缓存目录: {model_dir}）。"
                "已禁止自动联网下载，请先通过离线资源包导入工具将权重放入缓存目录。"
            )
        if not primary_ok and fallback_ok and fallback_model:
            model_filename = fallback_model
            fallback_model = None

    if separator_factory is None:
        try:
            from audio_separator.separator import Separator as _Separator
        except ImportError as exc:
            raise RuntimeError(
                f"加载 `audio-separator` 失败（原始错误: {exc}）。"
                "请在 Worker 环境中安装：`pip install 'audio-separator[gpu]' audioread`，"
                f"并确保模型缓存目录可写：{model_dir}"
            ) from exc
        separator_factory = _Separator

    sep = None
    actual_model = model_filename
    with VRAMGuard(f"separate:{model_filename}") as guard:
        try:
            import torch

            use_autocast = bool(torch.cuda.is_available())
        except Exception:
            use_autocast = False

        try:
            try:
                sep = separator_factory(
                    output_dir=str(stage_dir),
                    output_format="WAV",
                    model_file_dir=str(model_dir),
                    use_autocast=use_autocast,
                )
            except TypeError:
                sep = separator_factory(
                    output_dir=str(stage_dir),
                    output_format="WAV",
                    model_file_dir=str(model_dir),
                )
            guard.track(sep)
            try:
                sep.load_model(model_filename=model_filename)
            except Exception as first_err:
                if fallback_model:
                    actual_model = fallback_model
                    sep.load_model(model_filename=fallback_model)
                else:
                    raise RuntimeError(
                        f"加载分离模型 {model_filename} 失败（缓存目录: {model_dir}）。"
                        f"请检查网络或手动将权重放入缓存目录。原始错误: {first_err}"
                    ) from first_err

            raw_outputs = sep.separate(str(input_wav))
            meta_map = _extract_separator_stem_map(sep, stage_dir)
            out_items: list[tuple[Path, str | None]] = []
            if isinstance(raw_outputs, dict):
                for stem_label, item in raw_outputs.items():
                    cand = Path(str(item))
                    if not cand.is_absolute():
                        cand = stage_dir / cand
                    resolved = cand.resolve()
                    out_items.append((resolved, str(stem_label)))
            else:
                for item in raw_outputs:
                    if isinstance(item, (tuple, list)) and len(item) == 2:
                        cand = Path(str(item[0]))
                        if not cand.is_absolute():
                            cand = stage_dir / cand
                        resolved = cand.resolve()
                        out_items.append((resolved, str(item[1])))
                    else:
                        cand = Path(str(item))
                        if not cand.is_absolute():
                            cand = stage_dir / cand
                        resolved = cand.resolve()
                        out_items.append((resolved, meta_map.get(resolved)))
            return out_items, actual_model
        finally:
            if sep is not None:
                del sep
            release_vram()


def run_karaoke_and_dereverb(
    vocal_wav: Path,
    output_dir: Path,
    *,
    models_cache_dir: str = "",
    separator_factory: Any = None,
    progress_cb: ProgressCallback | None = None,
    stem_overrides: dict[str, Any] | None = None,
    offline_mode: bool = False,
) -> dict[str, Any]:
    """Reusable Stage 2 (Karaoke) + Stage 3 (DeReverb) for dataset QC wet-vocal rescue."""
    vocal_wav = Path(vocal_wav).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = _resolve_model_dir({"models_cache_dir": models_cache_dir})

    if progress_cb:
        progress_cb("separate_karaoke", 40.0, "执行 Karaoke 去和声（拆离主唱与和声）...", "info")
    s2_dir = output_dir / "_stage2_karaoke"
    s2_outs, s2_model = _run_audio_separator_stage(
        vocal_wav,
        s2_dir,
        DEFAULT_MODELS["karaoke"],
        model_dir,
        separator_factory=separator_factory,
        offline_mode=offline_mode,
    )
    s2_selected, s2_diag = resolve_stage_stems(
        s2_outs,
        stage="karaoke",
        input_wav=vocal_wav,
        model_filename=s2_model,
        required_roles=("lead", "backing"),
        stem_overrides=stem_overrides,
    )
    lead_raw = output_dir / "lead_raw.wav"
    backing_harmonies = output_dir / "backing_harmonies.wav"
    shutil.copy2(s2_selected["lead"], lead_raw)
    shutil.copy2(s2_selected["backing"], backing_harmonies)

    if progress_cb:
        progress_cb("separate_dereverb", 75.0, "执行 Mel-Band DeReverb 主唱去混响...", "info")
    s3_dir = output_dir / "_stage3_dereverb"
    s3_outs, s3_model = _run_audio_separator_stage(
        lead_raw,
        s3_dir,
        DEFAULT_MODELS["dereverb"],
        model_dir,
        fallback_model=DEFAULT_MODELS["dereverb_fallback"],
        separator_factory=separator_factory,
        offline_mode=offline_mode,
    )
    s3_selected, s3_diag = resolve_stage_stems(
        s3_outs,
        stage="dereverb",
        input_wav=lead_raw,
        model_filename=s3_model,
        fallback_model=DEFAULT_MODELS["dereverb_fallback"],
        required_roles=("dry",),
        optional_roles=("reverb",),
        stem_overrides=stem_overrides,
    )
    lead_dry = output_dir / "lead_dry.wav"
    shutil.copy2(s3_selected["dry"], lead_dry)

    result: dict[str, Any] = {
        "lead_raw": str(lead_raw),
        "backing_harmonies": str(backing_harmonies),
        "lead_dry": str(lead_dry),
        "stem_diagnostics": {
            "karaoke": s2_diag,
            "dereverb": s3_diag,
        },
    }
    if "reverb" in s3_selected:
        reverb_residual = output_dir / "lead_reverb.wav"
        shutil.copy2(s3_selected["reverb"], reverb_residual)
        result["reverb_residual"] = str(reverb_residual)
    return result


def should_skip_separation(payload: dict[str, Any]) -> tuple[bool, str]:
    """Return `(True, reason)` when input is already a pure dry vocal or verified guide vocal."""
    if bool(payload.get("skip_separation")):
        return True, "skip_separation_flag"
    if bool(payload.get("verified_guide")):
        return True, "verified_guide"
    mode = str(payload.get("input_mode") or "").strip().lower()
    if mode in ("dry_vocal", "verified_guide"):
        return True, mode
    return False, ""


def run_separate_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
    separator_factory: Any = None,
) -> dict[str, Any]:
    """Execute full 3-stage serial separation pipeline (or skip cleanly for dry/verified-guide inputs)."""
    input_path = Path(str(payload["input_path"])).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"输入音频不存在: {input_path}")

    output_dir = Path(str(payload.get("output_dir") or (Path(payload.get("work_dir", ".")) / "stems"))).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    skip_sep, skip_reason = should_skip_separation(payload)
    if skip_sep:
        lead_dry = output_dir / "lead_dry.wav"
        if input_path.suffix.lower() == ".wav":
            shutil.copy2(input_path, lead_dry)
        else:
            wav, sr = sf.read(str(input_path), dtype="float32")
            sf.write(str(lead_dry), wav, sr, subtype="PCM_16")
        if progress_cb:
            progress_cb("separate_done", 100.0, f"已跳过分离（输入类型: {skip_reason}）", "info")
        return {
            "lead_dry": str(lead_dry),
            "skipped_separation": True,
            "skip_reason": skip_reason,
            "models_used": {},
            "stem_diagnostics": {"skipped": True, "reason": skip_reason},
        }

    model_dir = _resolve_model_dir(payload)
    stem_overrides = payload.get("stem_overrides") or payload.get("model_stem_mapping") or None
    offline_mode = _is_offline_mode(bool(payload.get("offline_mode", False)))

    main_model = str(payload.get("main_model") or DEFAULT_MODELS["main_vocal"])
    if progress_cb:
        progress_cb("separate_main", 10.0, f"阶段 1/3: 主伴奏分离 ({main_model})...", "info")

    s1_dir = output_dir / "_stage1_main"
    s1_outs, s1_model = _run_audio_separator_stage(
        input_path,
        s1_dir,
        main_model,
        model_dir,
        fallback_model=DEFAULT_MODELS["main_vocal_fallback"],
        separator_factory=separator_factory,
        offline_mode=offline_mode,
    )
    s1_selected, s1_diag = resolve_stage_stems(
        s1_outs,
        stage="main",
        input_wav=input_path,
        model_filename=s1_model,
        fallback_model=DEFAULT_MODELS["main_vocal_fallback"],
        required_roles=("vocals", "instrumental"),
        stem_overrides=stem_overrides,
    )

    vocals_all = output_dir / "vocals_all.wav"
    instrumental = output_dir / "instrumental.wav"
    shutil.copy2(s1_selected["vocals"], vocals_all)
    shutil.copy2(s1_selected["instrumental"], instrumental)

    s23 = run_karaoke_and_dereverb(
        vocals_all,
        output_dir,
        models_cache_dir=str(payload.get("models_cache_dir") or ""),
        separator_factory=separator_factory,
        progress_cb=progress_cb,
        stem_overrides=stem_overrides,
        offline_mode=offline_mode,
    )

    if progress_cb:
        progress_cb("separate_done", 100.0, "三段式高保真分离全部完成", "info")

    diagnostics = {
        "main": s1_diag,
        **(s23.get("stem_diagnostics") or {}),
    }

    res: dict[str, Any] = {
        "vocals_all": str(vocals_all),
        "instrumental": str(instrumental),
        "lead_raw": s23["lead_raw"],
        "backing_harmonies": s23["backing_harmonies"],
        "lead_dry": s23["lead_dry"],
        "models_used": {
            "main": s1_model,
            "karaoke": DEFAULT_MODELS["karaoke"],
            "dereverb": s23["stem_diagnostics"]["dereverb"]["model_filename"],
        },
        "stem_diagnostics": diagnostics,
    }
    if "reverb_residual" in s23:
        res["reverb_residual"] = s23["reverb_residual"]
    return res

