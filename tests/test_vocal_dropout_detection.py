"""V3.1.2. All signals below are generated non-musical probes; no inference fallback."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vca_candidate import evaluate_candidate, vocal_dropout_evidence
from worker.pipelines.auto_refine import plan_phrase_repair_route, run_v3_local_refine_pipeline
from worker.pipelines.phrase_diagnostics import diagnose_cover_phrases

SR = 16000


def voice(sec=4, sr=SR):
    t = np.arange(round(sec * sr)) / sr
    # Voiced, nonstationary carrier with vibrato and glide.
    phase = np.cumsum(2*np.pi*(183 + 27*t + 4*np.sin(31*t)) / sr)
    return ((.16 + .025*np.sin(t*13)) * (np.sin(phase) + .25*np.sin(2*phase))).astype("float32")


def wav(tmp, name, x, sr=SR):
    path = tmp / name
    sf.write(path, x, sr, subtype="FLOAT")
    return str(path)


PHRASE = {"id": "p", "start": 0., "end": 4., "orig_lyrics": "测", "notes": []}


def entry(tmp, src, direct, raw=None):
    return diagnose_cover_phrases(
        score={"phrases": [dict(PHRASE)]},
        source_vocal_path=wav(tmp, "dry.wav", src), direct_vocal_path=wav(tmp, "a.wav", direct),
        raw_lead_path=wav(tmp, "raw.wav", raw) if raw is not None else "",
    )[0]


@pytest.mark.parametrize("ms,factor", [(100,0.), (200,0.), (400,0.), (300,.05)])
def test_post_rvc_local_loss_routes_retry(tmp_path, ms, factor):
    x = voice()
    y = x.copy()
    y[SR*2:SR*2+round(SR*ms/1000)] *= factor
    d = entry(tmp_path, x, y)
    assert d["flagged"] and d["issue_type"] == "rvc_mumble"
    start = d["metrics"]["dry_to_direct_integrity"]["intervals"]
    assert len(start) == 1 and abs(start[0]["start_sec"]-2) <= .021
    assert abs(start[0]["duration_ms"]-ms) <= 30
    r = plan_phrase_repair_route(PHRASE, d, soulx_available=True)
    assert r["primary"] == "rvc_retry" and r["fallback"] is None


def test_source_stage_and_quiet_entire_loss(tmp_path):
    x = voice() * .025
    d = entry(tmp_path, x, x*0)
    assert d["suggested_action"] == "rvc_retry" and d["metrics"]["dry_to_direct_integrity"]["intervals"]
    d = entry(tmp_path, x*0, x*0, x)
    assert d["metrics"]["raw_to_dry_integrity"]["intervals"] and d["issue_type"] == "dereverb_damage"
    assert plan_phrase_repair_route(dict(PHRASE, user_action="clean_local"), d)["primary"] == "keep_direct"


def test_no_false_loss_on_pauses_breath_gain_and_alignment(tmp_path):
    x = voice()
    n = len(x)
    rng = np.random.default_rng(6742)
    # Shared irregular pauses, weak onset and natural tail give independent delay anchors.
    x[:3200] *= np.linspace(0,1,3200)
    x[-3200:] *= np.linspace(1,0,3200)
    for lo, hi in [(.6,.87), (1.23,1.41), (2.05,2.36), (3.16,3.52)]:
        x[round(lo*SR):round(hi*SR)] = 0
    x[SR*2:SR*2+3200] = rng.normal(0,.006,3200)
    # Actual voiced spans align after a 130-ms delay; aperiodic breath attenuated.
    y = .22 * x.copy()
    y[SR*2:SR*2+3200] *= .04
    y = np.pad(y,(2080,0))[:n]
    d = entry(tmp_path, x, y)
    ev = d["metrics"]["dry_to_direct_integrity"]
    assert not ev["intervals"] and 130 in ev["offsets_ms"]
    assert d["issue_type"] != "rvc_mumble"
    assert not entry(tmp_path, x, x*.10)["flagged"]
    # Same wall time and vocal envelope at different rates, not sample indexes.
    assert not vocal_dropout_evidence(voice(sr=44100),44100,voice(sr=40000)*.5,40000)["intervals"]


def test_auto_candidate_gate_preserves_manual_50ms_contract(tmp_path):
    x = voice()
    y = x.copy()
    y[SR:SR+1600] = 0
    a, b = wav(tmp_path, "a.wav", x), wav(tmp_path, "b.wav", y)
    assert evaluate_candidate(b, 4., a)["ok"]  # frozen Q03 manual gate
    auto = evaluate_candidate(b, 4., a, automatic=True)
    assert not auto["ok"] and auto["code"] == "new_dropout"


@pytest.mark.parametrize("candidate,outcome", [("new_hole",False), ("no_change",False), ("gain_only",False), ("noise_fill",False), ("recovered", True)])
def test_auto_manifest_requires_measurable_local_recovery(tmp_path, monkeypatch, candidate, outcome):
    x = voice()
    a = x.copy()
    a[2*SR:2*SR+3200] *= .03
    d = entry(tmp_path, x, a)
    b = x.copy() if candidate in {"new_hole","recovered"} else a.copy()
    if candidate == "new_hole":
        b[SR:SR+1600] = 0
    if candidate == "gain_only":
        b *= 1.6
    if candidate == "noise_fill":
        b[2*SR:2*SR+3200] = np.random.default_rng(7).normal(0,.1,3200)
    bpath = wav(tmp_path,"b.wav",b)

    def render(payload):
        return {"candidate_manifest": {"p": {"wav_path": bpath, "action": "rvc_retry", "start":0., "end":4.}}}
    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", render)
    monkeypatch.setattr("worker.pipelines.auto_refine._has_soulx_backend", lambda *a, **kw: False)
    old = (tmp_path/"a.wav").read_bytes()
    data = run_v3_local_refine_pipeline({
        "score":{"phrases":[dict(PHRASE)]}, "diagnostics":[d],
        "direct_vocal_a_path":str(tmp_path/"a.wav"), "reference_vocal_path":str(tmp_path/"dry.wav"),
        "require_rvc":False, "candidates_dir":str(tmp_path/"cands"),
    })
    assert bool(data["candidate_manifest"]) is outcome
    assert (tmp_path/"a.wav").read_bytes() == old
