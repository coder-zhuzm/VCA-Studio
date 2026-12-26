"""CLI regressions use only generated envelopes/noise; never run test RVC for a formal result."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/eval_rvc_timeline.py"


def cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *(str(x) for x in args)], capture_output=True, text=True
    )


def fixture(tmp):
    rng = np.random.default_rng(366)
    # Varying speech-like *energy* only; exact 10ms time markers and a delayed signal.
    envelope = np.repeat(rng.uniform(0.08, 0.4, 600), 4)
    dry = np.repeat(envelope, 80) * rng.choice([-1.0, 1.0], len(envelope) * 80)
    old = np.r_[np.zeros(800), dry[:-800]]
    old[:200] = 0
    old[-100:] = 0
    for key, x in dict(
        dry=dry, before=old, after=dry * 0.72, short=dry[5 * 8000 : 7 * 8000] * 0.72
    ).items():
        sf.write(tmp / f"{key}.wav", x, 8000, subtype="FLOAT")
    return [
        "compare",
        "--dry",
        tmp / "dry.wav",
        "--before",
        tmp / "before.wav",
        "--after",
        tmp / "after.wav",
        "--short",
        tmp / "short.wav",
        "--short-start",
        "5",
    ]


def test_command_uses_observed_sign_and_independent_short_control(tmp_path):
    cmd = fixture(tmp_path)
    dest = tmp_path / "report"
    r = cli(*cmd, "--clip", "5:7", "--out-dir", dest)
    assert r.returncode == 0, r.stderr
    data = json.loads((dest / "report.json").read_text())
    old = data["variants"]["before"]
    row = old["windows"][0]
    assert row["lag_ms"] == 100 and row["correlation_best"] > 0.99
    assert row["raw"]["attenuated_frames"] > row["aligned"]["attenuated_frames"]
    assert old["audio"]["trailing_zero_frames"] == 100
    assert old["run"]["provenance"] == "external_audio_only" and old["run"]["model_elapsed_s"] is None
    ctrl = data["variants"]["short"]
    assert ctrl["before_same_window"][0]["lag_ms"] == 100
    assert ctrl["after_same_window"][0]["lag_ms"] == ctrl["windows"][0]["lag_ms"] == 0
    assert len(data["listening_clips"]) == 4
    assert cli(*cmd, "--out-dir", dest).returncode != 0
    assert (dest / "report.md").exists()


def test_flat_envelope_unknown_not_zero(tmp_path):
    for k in ["a", "b"]:
        sf.write(tmp_path / f"{k}.wav", np.zeros(44101), 44100)
    r = cli(
        "compare",
        "--dry",
        tmp_path / "a.wav",
        "--after",
        tmp_path / "b.wav",
        "--before",
        tmp_path / "a.wav",
        "--out-dir",
        tmp_path / "r",
    )
    assert r.returncode == 0, r.stderr
    w = json.loads((tmp_path / "r/report.json").read_text())["variants"]["after"]["windows"][0]
    assert w["lag_ms"] is None and w["aligned"] is None and w["raw"]["attenuated_frames"] is None


def test_short_offset_and_receipts_fail_closed(tmp_path):
    cmd = fixture(tmp_path)
    for i, more in enumerate([["--require-runs"], ["--short-start", "25"]]):
        d = tmp_path / str(i)
        assert cli(*cmd, *more, "--out-dir", d).returncode
        assert (d / "failure.json").exists() and not (d / "report.json").exists()
    rec = dict(
        schema="vca-rvc-timeline-run/1",
        ok=True,
        synth_backend="rvc_v2_nsf_hifigan",
        f0_backend="rmvpe_cpu",
        feature_backend="contentvec_cpu",
        output_sha256="wrong",
        input_sha256=hashlib.sha256((tmp_path / "dry.wav").read_bytes()).hexdigest(),
        input_duration_s=24.0,
        input_start_s=0.0,
    )
    path = tmp_path / "fake.json"
    for i, flag in enumerate(["bad-digest", "pitch_shift_fallback"]):
        if i:
            rec["synth_backend"] = flag
        path.write_text(json.dumps(rec))
        r = cli(*cmd, "--after-run", path, "--out-dir", tmp_path / f"failed{i}")
        assert r.returncode and ("evidence" in r.stderr or "chain" in r.stderr)


def test_render_rejects_fallback_before_model_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "yes")
    r = cli(
        "render",
        "--dry",
        "unused",
        "--model",
        "unused",
        "--cache",
        "unused",
        "--index-rate",
        "0",
        "--out-dir",
        tmp_path / "run",
    )
    assert r.returncode != 0 and "VCA_ALLOW_TEST_FALLBACK" in r.stderr
    assert not (tmp_path / "run/run.json").exists()


def test_file_bound_mode_checks_short_control_identity(tmp_path):
    cmd = fixture(tmp_path)

    def sha(name):
        return hashlib.sha256((tmp_path / f"{name}.wav").read_bytes()).hexdigest()

    for k, off, length in [("after", 0, 24), ("short", 5, 2)]:
        meta = dict(
            schema="vca-rvc-timeline-run/1",
            ok=True,
            input_sha256=sha("dry"),
            synth_backend="rvc_v2_nsf_hifigan",
            feature_backend="contentvec_cpu",
            f0_backend="rmvpe_cpu",
            output_sha256=sha(k),
            input_start_s=off,
            input_duration_s=length,
            rvc_precision="fp32",
            rvc_device="cpu",
            checkpoint_sha256="1" * 64,
            index_sha256=None,
            params={"index_rate": 0.0},
            model_elapsed_s=2.1,
        )
        (tmp_path / f"{k}.json").write_text(json.dumps(meta))
        cmd.extend([f"--{k}-run", tmp_path / f"{k}.json"])
    r = cli(*cmd, "--require-runs", "--out-dir", tmp_path / "ok")
    assert r.returncode == 0, r.stderr
    p = tmp_path / "short.json"
    data = json.loads(p.read_text())
    data["params"]["index_rate"] = 0.7
    p.write_text(json.dumps(data))
    assert cli(*cmd, "--require-runs", "--out-dir", tmp_path / "err").returncode != 0
