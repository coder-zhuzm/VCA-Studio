"""No online lookup, real songs, or model downloads. All examples are invented."""
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from vca_candidate import evaluate_lyrics
from worker.pipelines import transcribe_score as tr
from worker.pipelines.lyric_alignment import calibrate


def cue(start, text):
    return dict(start=start, end=start+1.5, text=text)


def test_unique_constant_shift_and_cropped_rows_not_carried_over():
    rows = [cue(1, "不要这段"), cue(11, "抬起手腕"), cue(15, "按下按钮"), cue(35, "尾部不在")]
    asr = [cue(1, "抬起手腕！"), cue(5, "按下按钮")]
    result, summary = calibrate(rows, asr, 10., timed=True)
    assert summary["status"] == "aligned"
    assert summary["offset_sec"] == -10
    assert [x["row_index"] for x in result] == [1, 2]
    assert [x["start"] for x in result] == [1,5]


@pytest.mark.parametrize("raw,obs", [
    (["重复文字","重复文字"], ["重复文字","重复文字"]),
    (["短","嗯"], ["短","嗯"]),
    (["第一试句","第二试句","第三试句"], ["第三试句","第一试句","第二试句"]),
    (["一号零件","二号零件","三号零件","四号零件","五号零件"], ["一号零件","不是这个","串错版本","歌词不同","五号零件"]),
])
def test_weak_or_inconsistent_text_is_never_bound(raw, obs):
    out, meta = calibrate([cue(2*i,t) for i,t in enumerate(raw)], [cue(2*i,t) for i,t in enumerate(obs)], 20, timed=True)
    assert not any(r["matched"] for r in out)
    assert meta["status"] == "needs_review"


def test_locally_verified_refrains_do_not_match_wrong_occurrence():
    # Same line twice in a single tolerance window: not a unique match.
    rows = [cue(0,"检查前端"),cue(3,"同一副歌"),cue(3.4,"同一副歌"),cue(7,"检查后端"),cue(9,"最后测试")]
    out, meta = calibrate(rows, rows, 10., timed=True)
    assert [r["matched"] for r in out] == [True,False,False,True,True]
    assert meta["status"] == "partial"


def test_drift_does_not_assign_a_constant_offset():
    rows = [cue(1,"打开文件"),cue(5,"加载模型"),cue(9,"点击播放")]
    out,meta = calibrate(rows, [cue(1,"打开文件"),cue(6,"加载模型"),cue(12,"点击播放")], 20, timed=True)
    assert meta["offset_sec"] is None
    assert not any(p["matched"] for p in out)


def test_low_quality_asr_segments_cannot_supply_anchors():
    obs = [cue(1,"全是背景"),cue(4,"没有伴唱")]
    _, meta = calibrate(obs, [dict(r,weak=True) for r in obs], 8, timed=True)
    assert meta["anchor_count"] == 0


def test_plain_text_has_no_imaginary_offset_or_repeated_chorus_match():
    rows = [{"text": t} for t in ("抬起手腕","三二一","三二一","按下按钮")]
    obs = [cue(2*i,r["text"]) for i,r in enumerate(rows)]
    out,meta = calibrate(rows, obs, 10, timed=False)
    assert meta["offset_sec"] is None and meta["status"] == "needs_review"
    assert not any(r["matched"] for r in out)


def test_lrc_offset_and_multi_tags_duplicates():
    got = tr.parse_timestamped_lrc("[offset:+300]\n[00:03.8][00:08.80]抬起手腕\n[00:03.80]抬起手腕\n[00:99]错误格式")
    assert [(r["start"],r["text"]) for r in got] == [(3.5,"抬起手腕"),(8.5,"抬起手腕")]


def _run(tmp_path, monkeypatch, words, observations, *, sofa=False, silent=False, existing=None):
    wav = tmp_path / "nonmusic.wav"
    sf.write(wav, np.zeros(8000*7), 8000)
    monkeypatch.setattr(tr, "extract_f0_rmvpe", lambda *a, **kw: (np.zeros(700) if silent else np.full(700, 100.),"fixture"))
    notes = [dict(start=t+j*0.3,end=t+(j+1)*0.3,midi=55) for t in [1.,4.] for j in range(4)]
    monkeypatch.setattr(tr,"_run_some_note_transcription", lambda *a, **kw: notes)
    def asr(_path,**kw):
        if words:
            assert kw["offline_mode"] is True
        kw["observed_rows"].extend(deepcopy(observations))
        return ""
    monkeypatch.setattr(tr,"_run_chinese_asr",asr)
    def fake_sofa(*args,**kw):
        if not sofa:
            return None
        refs = [dict(text=ch,start=t+j*.3,end=t+(j+1)*.3) for t,txt in [(1.,"抬起手腕"),(4.,"按下按钮")] for j,ch in enumerate(txt)]
        return [dict(_acoustic_words=refs)]
    monkeypatch.setattr(tr,"_run_sofa_forced_alignment",fake_sofa)
    return tr.run_transcribe_score_pipeline(dict(vocal_path=str(wav),lyrics_text=words,output_score_path=str(tmp_path/"score.json"),existing_score=existing))["score"]


def test_calibrated_lines_never_invent_character_evidence(tmp_path,monkeypatch):
    sc = _run(tmp_path,monkeypatch,"[00:06]抬起手腕\n[00:09]按下按钮",[cue(1,"抬起手腕"),cue(4,"按下按钮")])
    assert sc["lyric_alignment"]["offset_sec"] == -5
    assert [p["start"] for p in sc["phrases"]] == [1.,4.]
    for p in sc["phrases"]:
        assert p["lyric_alignment"]["level"] == "line"
        assert "words" not in p["lyric_alignment"]


def test_only_sofa_confirmed_words_bind_word_times(tmp_path,monkeypatch):
    sc = _run(tmp_path,monkeypatch,"抬起手腕\n按下按钮",[cue(1,"抬起手腕"),cue(4,"按下按钮")],sofa=True)
    for p in sc["phrases"]:
        assert p["lyric_alignment"]["level"] == "word"
        ws = p["lyric_alignment"]["words"]
        assert [(n["char"],n["start"],n["end"]) for n in p["notes"]] == [(w["text"],w["start"],w["end"]) for w in ws]


@pytest.mark.parametrize("kind",["wrong_version","missing_weights","silence","no_text"])
def test_bad_evidence_never_auto_resings(tmp_path,monkeypatch,kind):
    txt = "" if kind == "no_text" else "[00:01]抬起手腕\n[00:04]按下按钮"
    obs = [] if kind == "missing_weights" else [cue(1,"打开水瓶"),cue(4,"拿出纸杯")] if kind == "wrong_version" else [cue(1,"抬起手腕"),cue(4,"按下按钮")]
    sc = _run(tmp_path,monkeypatch,txt,obs,silent=kind=="silence")
    assert sc["phrases"]
    assert all(not p["lyrics_confirmed"] and not evaluate_lyrics(p)["ok"] for p in sc["phrases"])
    assert not any(p["lyric_alignment"]["level"] == "word" for p in sc["phrases"])
    if kind == "wrong_version":
        assert [p["new_lyrics"] for p in sc["phrases"]] == ["打开水瓶","拿出纸杯"]


def test_same_ordinal_on_different_time_does_not_transplant_confirmed_lyric():
    locked = dict(id="phr_001",start=1.,end=2.,new_lyrics="保留",lyrics_source="confirmed",lyrics_confirmed=True,lyrics_revision=4)
    fresh = [dict(id="phr_001",start=3.,end=4.,new_lyrics="别句",notes=[])]
    src = deepcopy(locked)
    result = tr.merge_confirmed_lyrics_into_phrases(fresh,[locked])
    assert result[0] == src and locked == src and result[1]["id"] != "phr_001" and result[1]["new_lyrics"] == "别句"


def test_asr_cross_line_resegmentation_uses_real_token_clock_not_character_ratio():
    from worker.pipelines.lyric_alignment import resegment_observations
    refs = [cue(1,"检查前端"),cue(5,"检查后端")]
    obs = [{"text":"检查前端检查后端", "start":1., "end":6., "words":[
        {"start":1.,"end":1.4,"text":"检查"}, {"start":1.4,"end":2.3,"text":"前端"},
        {"start":5.,"end":5.2,"text":"检查"}, {"start":5.2,"end":6.,"text":"后端"},
    ]}]
    corrected = resegment_observations(refs,obs)
    assert [(r["start"],r["end"]) for r in corrected] == [(1.,2.3),(5.,6.)]
    assert calibrate(refs,corrected,7.,timed=True)[1]["status"] == "aligned"
    obs[0]["words"] = [{"text":"检查前端检查后端","start":1.,"end":6.}]
    assert resegment_observations(refs,obs) is obs


def test_verified_rapid_last_line_stays_inside_take_no_auto_resing(tmp_path,monkeypatch):
    obs = [cue(1,"抬起手腕"),dict(start=6.8,end=7.,text="这是一条很快的测试指令")]
    sc=_run(tmp_path,monkeypatch,"[00:01]抬起手腕\n[00:06.80]这是一条很快的测试指令",obs)
    last=sc["phrases"][-1]
    assert last["lyric_alignment"]["level"] == "line" and last["end"] <= 7.
    assert not last["lyrics_confirmed"] and not evaluate_lyrics(last)["ok"]
