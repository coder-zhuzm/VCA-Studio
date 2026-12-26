"""PR #3: compare decoded PCM independently of splice traces, including undo and A."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Barrier, Event
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from worker.pipelines.svs_render import TARGET_SR as SR, run_svs_render_pipeline


def tone(frames, hz):
    return (0.24 * np.sin(2 * np.pi * hz * np.arange(frames) / SR)).astype(np.float32)


def test_same_phrase_adjacent_accepted_edits_round_trip_pcm_and_score(tmp_path, monkeypatch):
    a = tmp_path / "direct.wav"
    sf.write(a, tone(3 * SR, 230), SR, subtype="PCM_24")
    orig_pcm, _ = sf.read(a, dtype="int32")
    pid = "p1"
    original = "甲乙丙丁"
    phrase = dict(id=pid, start=.5, end=2.5, orig_lyrics=original, lyrics_source="confirmed", lyrics_confirmed=True,
                  notes=[dict(id=f"n{i}", start=.5 + i / 2, end=1 + i / 2, midi=60+i,
                              char=ch, type="lyric") for i, ch in enumerate(original)])

    def fixture_stage(stage, _cov, _cb):
        if stage == "prepare":
            return {"output_path": str(a), "artifacts": {"lead_dry": str(a)}}
        if stage == "base_convert":
            return {"output_path": str(a), "artifacts": {"direct_vocal_a": str(a)}}
        if stage == "phrase_check":
            return {"project_score": {"phrases": [phrase]},
                    "diagnostics": [{"phrase_id": pid, "lyrics": original, "flagged": True}]}
        return {}

    model = tmp_path / "model.pth"
    model.write_bytes(b"synthetic test checkpoint")
    spans = []

    def soulx(items, **kwargs):
        result = {}
        for idx, rendered in items:
            start, end = rendered["start"], rendered["end"]
            spans.append((start, end))
            result[idx] = (tone(round((end - start) * SR), 410), 0)
        return result

    monkeypatch.setattr("worker.pipelines.svs_render._has_soulx_backend", lambda *a, **kw: True)
    monkeypatch.setattr("worker.pipelines.soulx_bridge.run_soulx_batch_subprocess", soulx)
    monkeypatch.setattr("worker.pipelines.rvc_core.f0_rmvpe.extract_f0_rmvpe_batch", lambda audios, *a, **kw:
                        ([np.full(max(10, round(len(x) / SR * 100)), 410, np.float32) for x in audios], "mock_rmvpe"))
    monkeypatch.setattr("worker.pipelines.rvc_core.features.extract_768_features_batch", lambda audios, *a, **kw:
                        ([np.zeros((max(5, round(len(x) / SR * 50)), 768), np.float32) for x in audios], "mock_hubert"))
    monkeypatch.setattr("torch.load", lambda *a, **kw: {"weight": {}})
    monkeypatch.setattr("worker.pipelines.rvc_core.infer._synthesize_with_rvc_v2_net", lambda _c, _f, f0, **kw:
                        (tone(round(len(f0) * SR / 100), {1.0: 383, 2.0: 571, .5: 719}[spans[-1][0]]), SR, 0.1))
    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=fixture_stage, v3_auto_recover=False)
    worker = app.state.v3_orchestrator
    monkeypatch.setattr(worker, "_dispatch_worker_stage",
                        lambda **kw: run_svs_render_pipeline({**kw["payload"], "rvc_checkpoint_path": str(model)}))

    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a), "auto_refine": True}).json()["cover"]["id"]
        assert worker.wait_until_idle(timeout=5)
        url = f"/api/v3/covers/{cid}"

        def post(endpoint, **data):
            version = client.get(url).json()["cover"]["version"]
            response = client.post(f"{url}/{endpoint}", json=dict(expected_version=version, **data))
            assert response.status_code == 200, response.text
            return response.json()

        def edit(start, end, words):
            return post("resing_phrase", phrase_id=pid, action="resing_midi", new_lyrics=words,
                        edit_start=start, edit_end=end)["take_id"]

        def preview(tid):
            response = client.get(f"{url}/audio/candidate", params={"phrase_id": pid, "take_id": tid})
            assert response.status_code == 200, response.text if response.status_code != 200 else ""
            pcm, sr = sf.read(BytesIO(response.content), dtype="int32")
            assert sr == SR
            return pcm

        def verify_words(result, expected):
            cov = result["cover"]
            ph = cov["score"]["phrases"][0]
            assert (ph.get("new_lyrics") or ph["orig_lyrics"]) == expected
            assert "".join(n["char"] for n in ph["notes"] if n["type"] == "lyric") == expected
            assert cov["diagnostics"][0]["lyrics"] == expected
            assert (ph["start"], ph["end"]) == (.5, 2.5)

        def export_pcm():
            record = post("export", export_mode="vocal_pcm")["export"]
            pcm, sr = sf.read(record["path"], dtype="int32")
            assert sr == SR and pcm.shape == orig_pcm.shape
            return pcm

        def assert_library_save_refused():
            response = client.post(f"/api/v3/library/from_cover/{cid}", json={})
            assert response.status_code == 422, response.text
            assert "导唱" in response.json()["detail"]
            assert client.get("/api/v3/library").json()["songs"] == []

        def assert_retry_refused(action):
            before = client.get(url).json()["cover"]
            pid_artifacts = before["artifacts"]["candidate_takes"][pid]
            accepted = before["decisions"]["phrases"][pid]["take_id"]
            before_preview = preview(accepted)
            # This is the actual API + splice path; the renderer must not receive
            # even an attempted inference with the original, unedited words.
            dispatched = []
            def record_unexpected_dispatch(**kwargs):
                dispatched.append(kwargs["payload"]["reference_vocal_path"])
                return {"skipped_reasons": {pid: "unexpected worker call"}}
            with monkeypatch.context() as blocked:
                blocked.setattr(worker, "_dispatch_worker_stage", record_unexpected_dispatch)
                response = client.post(url + "/resing_phrase", json=dict(
                    expected_version=before["version"], phrase_id=pid, action=action))
            assert not dispatched, f"{action} incorrectly dispatched: {dispatched}"
            assert response.status_code == 422, response.text
            assert response.json()["detail"]["code"] == "accepted_pre_rvc_guide_unavailable"
            assert "导唱" in response.json()["detail"]["message"]
            assert ("降噪" if action == "clean_local" else "重跑 RVC") in response.json()["detail"]["message"]
            after = client.get(url).json()["cover"]
            assert after["version"] == before["version"]
            assert after["decisions"] == before["decisions"] and after["score"] == before["score"]
            assert after["artifacts"]["candidate_takes"][pid] == pid_artifacts
            assert after["artifacts"]["preview_takes"] == before["artifacts"]["preview_takes"]
            np.testing.assert_array_equal(preview(accepted), before_preview)

        first = edit(1.0, 2.0, "东西")
        verify_words(post("decisions", phrase_id=pid, choice="B", take_id=first), "甲东西丁")
        for action in ("rvc_retry", "clean_local"):
            assert_retry_refused(action)
        assert_library_save_refused()
        exp1 = export_pcm()
        one, two, end = SR, 2 * SR, 5 * SR // 2
        assert np.count_nonzero(exp1[one:two] != orig_pcm[one:two]) > .95 * SR
        np.testing.assert_array_equal(preview(first), exp1[one:two])
        np.testing.assert_array_equal(exp1[two:], orig_pcm[two:])

        second = edit(2.0, 2.5, "南")
        # A draft's words and PCM must not leak into the committed take.
        verify_words(client.get(url).json(), "甲东西丁")
        np.testing.assert_array_equal(export_pcm(), exp1)
        second_preview = preview(second)
        np.testing.assert_array_equal(second_preview[:SR], exp1[one:two])
        assert np.count_nonzero(second_preview[SR:] != orig_pcm[two:end]) > .95 * (end-two)

        verify_words(post("decisions", phrase_id=pid, choice="B", take_id=second), "甲东西南")
        for action in ("rvc_retry", "clean_local"):
            assert_retry_refused(action)
        assert_library_save_refused()
        exp2 = export_pcm()
        np.testing.assert_array_equal(exp2[:two], exp1[:two])
        np.testing.assert_array_equal(exp2[end:], orig_pcm[end:])
        np.testing.assert_array_equal(exp2[one:end], second_preview)
        np.testing.assert_array_equal(preview(first), exp1[one:two])

        undo = post("undo")
        verify_words(undo, "甲东西丁")
        assert undo["cover"]["artifacts"]["preview_takes"][pid] == first
        np.testing.assert_array_equal(export_pcm(), exp1)
        # Re-adopt the exact rendered take, not a new take based on mutable preview state.
        verify_words(post("decisions", phrase_id=pid, choice="B", take_id=second), "甲东西南")
        np.testing.assert_array_equal(export_pcm(), exp2)
        verify_words(post("decisions", phrase_id=pid, choice="A"), original)
        np.testing.assert_array_equal(export_pcm(), orig_pcm)
        verify_words(post("undo"), "甲东西南")
        np.testing.assert_array_equal(export_pcm(), exp2)
        # A later patch beginning *earlier* than an accepted patch must be
        # applied last. Check independently that it wins in the overlap, yet
        # every sample after its end (including both older edits) is unchanged.
        overlap = edit(.5, 1.5, "北风")
        verify_words(post("decisions", phrase_id=pid, choice="B", take_id=overlap), "北风西南")
        exp3 = export_pcm()
        np.testing.assert_array_equal(exp3[3*SR//2:], exp2[3*SR//2:])
        raw = client.get(url).json()["cover"]["artifacts"]["candidate_takes"][pid][overlap]["wav_path"]
        raw_pcm, _ = sf.read(raw, dtype="int32")
        np.testing.assert_array_equal(exp3[SR+1000:3*SR//2-1000], raw_pcm[SR//2+1000:SR-1000])
        np.testing.assert_array_equal(exp3[:SR // 2], orig_pcm[:SR // 2])
        np.testing.assert_array_equal(preview(overlap), exp3[SR // 2:end])
        verify_words(post("undo"), "甲东西南")
        np.testing.assert_array_equal(export_pcm(), exp2)

        whole = post("resing_phrase", phrase_id=pid, action="resing_midi", new_lyrics="南北东西")["take_id"]
        whole_decision = post("decisions", phrase_id=pid, choice="B", take_id=whole)
        verify_words(whole_decision, "南北东西")
        assert_library_save_refused()
        for action in ("rvc_retry", "clean_local"):
            assert_retry_refused(action)
        record = post("export", export_mode="vocal_pcm")["export"]
        assert [r["take_id"] for r in record["splice_trace"]] == [whole]
        # Previous exports are immutable files, not live views of the latest decisions.
        older = client.get(url).json()["cover"]["artifacts"]["export_versions"]
        np.testing.assert_array_equal(sf.read(older[1]["path"], dtype="int32")[0], exp1)
        verify_words(post("undo"), "甲东西南")
        np.testing.assert_array_equal(export_pcm(), exp2)
        assert spans == [(1.0, 2.0), (2.0, 2.5), (.5, 1.5), (.5, 2.5)]

        # An export that finishes after a new candidate/adoption must fail CAS,
        # must not remove the newly created take, and must leave every previous
        # exported file unchanged. Use the real PCM splice; synchronize only
        # its completion with the fresh API work.
        from app.services import v3_audio_splice

        real_splice = v3_audio_splice.splice_candidates_onto_direct_a
        rendered = Event()
        release = Event()
        export_dir = tmp_path / "explicit_exports"
        export_dir.mkdir()
        sentinel = export_dir / "my-existing.wav"
        sentinel.write_bytes(b"customer-owned file")
        waiting_paths = []

        def blocked_export(**kw):
            result = real_splice(**kw)
            output_path = Path(kw["output_path"])
            if export_dir in output_path.parents:
                waiting_paths.append(output_path)
                rendered.set()
                assert release.wait(15), "concurrent test did not release export"
            return result

        monkeypatch.setattr(v3_audio_splice, "splice_candidates_onto_direct_a", blocked_export)
        stale_version = client.get(url).json()["cover"]["version"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            previous = pool.submit(client.post, url + "/export", json={
                "expected_version": stale_version, "output_dir": str(export_dir)
            })
            try:
                assert rendered.wait(15)
                next_take = edit(2.0, 2.5, "秋")
                verify_words(post("decisions", phrase_id=pid, choice="B", take_id=next_take), "甲东西秋")
            finally:
                release.set()
            assert previous.result(timeout=15).status_code == 409
        assert waiting_paths and not waiting_paths[0].exists()
        assert sentinel.read_bytes() == b"customer-owned file"
        after = client.get(url).json()["cover"]
        assert after["decisions"]["phrases"][pid]["take_id"] == next_take
        for tid in (first, second, next_take):
            assert tid in after["artifacts"]["candidate_takes"][pid]
            assert preview(tid).size
        assert client.post(url + "/export", json={"expected_version": stale_version}).status_code == 409
        assert client.post(url + "/export", json={"expected_version": stale_version, "rollback_version": 1}).status_code == 409
        np.testing.assert_array_equal(sf.read(older[1]["path"], dtype="int32")[0], exp1)
        np.testing.assert_array_equal(sf.read(a, dtype="int32")[0], orig_pcm)

        # Two requests of one version both finish a real splice before either
        # publishes. Exactly one wins; the losing WAV must never overwrite or
        # remove the winner, even though both attempts computed the same vN.
        barrier = Barrier(2)
        concurrent_paths = []

        def simultaneous_exports(**kw):
            result = real_splice(**kw)
            output_path = Path(kw["output_path"])
            if export_dir in output_path.parents:
                concurrent_paths.append(output_path)
                barrier.wait(15)
            return result

        monkeypatch.setattr(v3_audio_splice, "splice_candidates_onto_direct_a", simultaneous_exports)
        version = after["version"]
        payload = {"expected_version": version, "output_dir": str(export_dir), "export_mode": "vocal_pcm"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(lambda _: client.post(url + "/export", json=payload), range(2)))
        assert sorted(r.status_code for r in outputs) == [200, 409]
        winner = next(r.json()["export"] for r in outputs if r.status_code == 200)
        winner_path = Path(winner["path"])
        assert len(set(concurrent_paths)) == 2
        assert [p for p in concurrent_paths if p.is_file()] == [winner_path]
        np.testing.assert_array_equal(sf.read(winner_path, dtype="int32")[0][one:end], preview(next_take))
        assert sentinel.read_bytes() == b"customer-owned file"
        np.testing.assert_array_equal(sf.read(older[1]["path"], dtype="int32")[0], exp1)
