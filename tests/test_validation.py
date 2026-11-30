"""Offline tests for validate_audio and the run_inference error paths.

All models (wav2vec2, Whisper, MiniLM, NLI cross-encoder) are replaced with fakes,
so these tests need no network and run in a few seconds.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import analysis
import content_analysis
from analysis import validate_audio, run_inference, MAX_SECONDS


# ---------- synthetic audio ----------

def tone(seconds, sr=16000, freq=220.0, amp=0.5):
    """Speech-like test signal: a tone with a slow amplitude envelope."""
    t = np.arange(int(seconds * sr)) / sr
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)
    return (amp * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ---------- fakes ----------

class FakeExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, audio, sampling_rate, return_tensors, padding):
        self.calls.append((np.asarray(audio), sampling_rate))
        return {"input_values": torch.tensor(np.asarray(audio))[None, :]}


class FakeModel:
    def __init__(self, logits=(2.0, 0.5, 0.1), fail=False):
        self.logits, self.fail = logits, fail

    def __call__(self, input_values):
        if self.fail:
            raise RuntimeError("forward failed")
        return SimpleNamespace(logits=torch.tensor([self.logits]))


FAKE_CONTENT = {
    "score": 0.2, "semantic_score": 0.2, "nli_score": 0.2,
    "nli_high": 0.1, "nli_medium": 0.2, "nli_low": 0.7,
    "avg_risk_sim": 0.1, "avg_safe_sim": 0.4, "top_risk_sim": 0.2, "top_safe_sim": 0.5,
    "risk_sims": [0.1] * 6, "safe_sims": [0.4] * 5,
    "transcript": "I have a stable job", "available": True,
}
real_content_risk_score = content_analysis.content_risk_score


@pytest.fixture
def fakes(monkeypatch):
    """Patch every model-backed call in analysis; return handles for assertions."""
    extractor = FakeExtractor()
    state = SimpleNamespace(extractor=extractor, model=FakeModel())
    monkeypatch.setattr(analysis, "load_model", lambda: (state.model, extractor))
    monkeypatch.setattr(analysis, "transcribe", lambda audio, sr: "I have a stable job")

    def fake_content(text):
        if len(text.strip()) < 3:
            return real_content_risk_score(text)   # neutral fallback, loads no model
        return dict(FAKE_CONTENT, transcript=text)

    monkeypatch.setattr(analysis, "content_risk_score", fake_content)
    return state


# ---------- validate_audio ----------

@pytest.mark.parametrize("audio", [None, np.array([], dtype=np.float32), [0.1, 0.2]])
def test_rejects_missing_audio(audio):
    clean, err = validate_audio(audio, 16000)
    assert clean is None and "No audio" in err


def test_rejects_silent_clip():
    clean, err = validate_audio(np.zeros(16000 * 2, dtype=np.float32), 16000)
    assert clean is None and "silent" in err


def test_rejects_near_silent_int16_dither():
    # ±1 LSB of int16 noise is silence, even though the raw peak is 1.0
    audio = np.random.default_rng(0).choice([-1.0, 1.0], size=32000) * 2.0
    clean, err = validate_audio(audio, 16000)
    assert clean is None and "silent" in err


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite(bad):
    audio = tone(2)
    audio[100] = bad
    clean, err = validate_audio(audio, 16000)
    assert clean is None and "corrupted" in err


def test_rejects_clip_over_max():
    clean, err = validate_audio(tone(MAX_SECONDS + 1, sr=8000), 8000)
    assert clean is None and "too long" in err


def test_accepts_clip_at_max():
    clean, err = validate_audio(tone(MAX_SECONDS, sr=8000), 8000)
    assert err is None and clean is not None


@pytest.mark.parametrize("sr", [4000, 96000, 16000.0, "16000", None, True])
def test_rejects_bad_sample_rate(sr):
    clean, err = validate_audio(tone(2), sr)
    assert clean is None and "sample rate" in err


@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000, np.int64(16000)])
def test_accepts_standard_sample_rates(sr):
    clean, err = validate_audio(tone(2, sr=int(sr)), sr)
    assert err is None and clean.dtype == np.float32


def test_stereo_frames_by_channels_is_mixed_to_mono():
    mono = tone(2)
    clean, err = validate_audio(np.stack([mono, mono], axis=1), 16000)
    assert err is None and clean.shape == mono.shape
    np.testing.assert_allclose(clean, mono, atol=1e-6)


def test_stereo_channels_by_frames_is_mixed_to_mono():
    mono = tone(2)
    clean, err = validate_audio(np.stack([mono, mono], axis=0), 16000)
    assert err is None and clean.shape == mono.shape


def test_stereo_with_one_silent_channel_is_kept():
    mono = tone(2)
    clean, err = validate_audio(np.stack([mono, np.zeros_like(mono)], axis=1), 16000)
    assert err is None and np.abs(clean).max() > 0.2


def test_rejects_3d_audio():
    clean, err = validate_audio(np.zeros((2, 2, 16000), dtype=np.float32) + 0.1, 16000)
    assert clean is None and "layout" in err


def test_int16_range_is_normalised():
    clean, err = validate_audio(tone(2) * 32767, 16000)
    assert err is None and 0.2 < np.abs(clean).max() <= 1.0


# ---------- run_inference ----------

def test_run_inference_silent_clip(fakes):
    assert "silent" in run_inference(np.zeros(32000, dtype=np.float32), 16000)["error"]
    assert fakes.extractor.calls == []          # never reached the model


def test_run_inference_clip_under_half_second(fakes):
    result = run_inference(tone(0.3), 16000)
    assert "too short" in result["error"]
    assert fakes.extractor.calls == []


def test_run_inference_short_after_trimming(fakes):
    audio = np.concatenate([np.zeros(32000, np.float32), tone(0.2), np.zeros(32000, np.float32)])
    assert "too short" in run_inference(audio, 16000)["error"]


def test_run_inference_clip_over_60s(fakes):
    assert "too long" in run_inference(tone(61, sr=8000), 8000)["error"]


def test_run_inference_nan_audio(fakes):
    audio = tone(2)
    audio[::50] = np.nan
    assert "corrupted" in run_inference(audio, 16000)["error"]


def test_run_inference_stereo_44k_is_resampled_to_16k(fakes):
    mono = tone(5, sr=44100)
    result = run_inference(np.stack([mono, mono], axis=1), 44100)
    assert "error" not in result, result
    s1_audio, s1_sr = fakes.extractor.calls[0]
    assert s1_sr == 16000
    assert len(s1_audio) == analysis.TRAIN_SAMPLES    # Stage 1 gets the 4 s window
    assert result["duration"] == pytest.approx(5.0, abs=0.1)
    assert np.isclose(sum(result["blended_probs"]), 1.0)
    assert result["warnings"] == []


def test_run_inference_8k_is_upsampled(fakes):
    result = run_inference(tone(2, sr=8000), 8000)
    assert "error" not in result
    assert result["duration"] == pytest.approx(2.0, abs=0.1)


def test_run_inference_model_load_failure(fakes, monkeypatch):
    def boom():
        raise OSError("hub unreachable")
    monkeypatch.setattr(analysis, "load_model", boom)
    assert "could not be loaded" in run_inference(tone(2), 16000)["error"]


def test_run_inference_model_forward_failure(fakes):
    fakes.model = FakeModel(fail=True)
    assert "Voice-emotion analysis failed" in run_inference(tone(2), 16000)["error"]


def test_run_inference_transcription_failure_warns_once_and_is_neutral(fakes, monkeypatch):
    def boom(audio, sr):
        raise RuntimeError("whisper crashed")
    monkeypatch.setattr(analysis, "transcribe", boom)
    result = run_inference(tone(2), 16000)
    assert "error" not in result
    assert len(result["warnings"]) == 1 and "Speech-to-text failed" in result["warnings"][0]
    assert result["content"]["available"] is False
    # Content stage contributes a uniform distribution rather than leaning High
    np.testing.assert_allclose(result["content_probs"], [1 / 3] * 3)
    expected = analysis.combine_all(np.array(result["model_probs"]), result["sig_score"],
                                    np.full(3, 1 / 3))
    np.testing.assert_allclose(result["blended_probs"], expected, atol=1e-6)


def test_run_inference_empty_transcript_warns(fakes, monkeypatch):
    monkeypatch.setattr(analysis, "transcribe", lambda audio, sr: "  ")
    result = run_inference(tone(2), 16000)
    assert len(result["warnings"]) == 1 and "No speech" in result["warnings"][0]


def test_run_inference_content_model_failure_warns(fakes, monkeypatch):
    def boom(text):
        if text.strip():
            raise RuntimeError("NLI model missing")
        return real_content_risk_score(text)
    monkeypatch.setattr(analysis, "content_risk_score", boom)
    result = run_inference(tone(2), 16000)
    assert "error" not in result
    assert result["warnings"] == ["Content analysis failed, so the content stage was left neutral."]


def test_run_inference_happy_path_shape(fakes):
    result = run_inference(tone(3), 16000)
    for key in ("final_pred", "confidence", "blended_probs", "wav_pred", "model_probs",
                "feats", "sig_score", "sig_reasons", "content", "duration", "warnings"):
        assert key in result
    assert result["final_pred"] in (0, 1, 2)
    assert 0.0 < result["confidence"] <= 1.0
    np.testing.assert_allclose(result["content_probs"],
                               content_analysis.stage3_probs(result["content"]), atol=1e-6)


def test_run_inference_uses_stage3_distribution_with_fixed_weights(fakes):
    result = run_inference(tone(3), 16000)
    m = np.array(result["model_probs"])
    s = result["sig_score"]
    c = np.array(result["content_probs"])
    sig_high = min(s * 1.2, 1.0); sig_low = max(1.0 - s * 1.5, 0.0)
    sig = np.array([sig_low, max(1.0 - sig_high - sig_low, 0.0), sig_high]); sig /= sig.sum()
    expected = 0.30 * m + 0.20 * sig + 0.50 * c
    np.testing.assert_allclose(result["blended_probs"], expected / expected.sum(), atol=1e-6)


# ---------- content_analysis ----------

def test_entailment_index_reads_model_config():
    fake = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"})))
    assert content_analysis.entailment_index(fake) == 1


def _content(nli_low, nli_medium, nli_high, semantic, available=True):
    # on-topic anchor similarities so the off-topic rule does not interfere
    return {"nli_low": nli_low, "nli_medium": nli_medium, "nli_high": nli_high,
            "semantic_score": semantic, "available": available,
            "top_risk_sim": 0.6, "top_safe_sim": 0.6}


def test_stage3_uniform_when_unavailable():
    np.testing.assert_allclose(content_analysis.stage3_probs(_content(0.9, 0.05, 0.05, 0.1, False)),
                               [1 / 3] * 3)
    np.testing.assert_allclose(content_analysis.stage3_probs(real_content_risk_score("")), [1 / 3] * 3)


def test_stage3_is_option_b_mix():
    C = _content(0.1, 0.2, 0.7, 0.6)
    expected = 0.7 * np.array([0.1, 0.2, 0.7]) + 0.3 * content_analysis.content_to_probs(0.6)
    np.testing.assert_allclose(content_analysis.stage3_probs(C), expected / expected.sum())


@pytest.mark.parametrize("nli, cls", [((0.9, 0.05, 0.05), 0), ((0.05, 0.9, 0.05), 1),
                                      ((0.05, 0.05, 0.9), 2)])
def test_stage3_maps_nli_straight_across(nli, cls):
    # neutral semantic score: the NLI verdict decides the Stage 3 argmax
    probs = content_analysis.stage3_probs(_content(*nli, semantic=0.5))
    assert int(np.argmax(probs)) == cls
    assert probs.sum() == pytest.approx(1.0) and np.all(probs >= 0)


def test_stage3_does_not_use_combined_score():
    a = _content(0.2, 0.6, 0.2, 0.4); a["score"] = 0.0
    b = dict(a, score=1.0)
    np.testing.assert_allclose(content_analysis.stage3_probs(a), content_analysis.stage3_probs(b))


# ---------- final Stage 3 design: off-topic rule, G-sem guard, boost + Medium floor ----------
# Values are the real model outputs for each sentence (rounded), so no model is loaded.

def _measured(nli_h, nli_m, nli_l, sem, avg_r, avg_s, top_r, top_s):
    return {"available": True, "transcript": "x" * 10, "score": 0.5,
            "nli_high": nli_h, "nli_medium": nli_m, "nli_low": nli_l, "semantic_score": sem,
            "avg_risk_sim": avg_r, "avg_safe_sim": avg_s, "top_risk_sim": top_r, "top_safe_sim": top_s}

LOW, MED, HIGH = 0, 1, 2
CALM  = np.array([0.90, 0.08, 0.02])
AGIT  = np.array([0.05, 0.25, 0.70])
SIG_SCORE = 0.2

# id, sentence, measured values, off_topic, boost, min class calm, min class agitated, exact?
SENTENCES = [
    ("i1", "Kids are talking by the door.",
     _measured(0.096, 0.799, 0.106, 0.489, -0.051, -0.030, 0.005, 0.022), True, False, LOW, HIGH),
    ("i2", "Dogs are sitting by the door!",
     _measured(0.136, 0.740, 0.124, 0.502, 0.001, -0.004, 0.051, 0.069), True, False, LOW, HIGH),
    ("i3", "Hello, how are you today?",
     _measured(0.046, 0.880, 0.074, 0.490, 0.070, 0.091, 0.094, 0.163), True, False, LOW, HIGH),
    ("i4", "I would like to apply for a small loan.",
     _measured(0.038, 0.726, 0.236, 0.515, 0.443, 0.413, 0.496, 0.547), False, False, LOW, MED),
    ("i5", "The weather is nice today.",
     _measured(0.049, 0.834, 0.117, 0.497, 0.058, 0.063, 0.089, 0.135), True, False, LOW, HIGH),
    ("1", "I have no job and no income. I have no way of repaying this loan.",
     _measured(0.329, 0.617, 0.054, 0.583, 0.632, 0.465, 0.727, 0.673), False, True, MED, HIGH),
    ("2", "I would still like you to offer me a loan despite having no income.",
     _measured(0.062, 0.843, 0.095, 0.545, 0.535, 0.446, 0.598, 0.670), False, True, MED, MED),
    ("3", "I am unemployed and have large debts, but I would like a loan.",
     _measured(0.365, 0.598, 0.037, 0.550, 0.577, 0.476, 0.666, 0.696), False, True, MED, HIGH),
    ("4", "I have a stable salaried job and savings, I can easily repay.",
     _measured(0.029, 0.168, 0.803, 0.442, 0.527, 0.643, 0.581, 0.755), False, False, LOW, LOW),
    ("5", "I work part time and my income varies month to month.",
     _measured(0.034, 0.927, 0.039, 0.469, 0.297, 0.358, 0.450, 0.536), False, False, LOW, MED),
]
# Sentence 3 with a calm voice is a Medium/High near-tie (0.35 vs 0.35): only require >= Medium.
NEAR_TIES = {("3", "calm")}


@pytest.mark.parametrize("sid, text, C, off_topic, boost, calm_cls, agit_cls", SENTENCES,
                         ids=[s[0] for s in SENTENCES])
def test_ten_sentences_final_design(sid, text, C, off_topic, boost, calm_cls, agit_cls):
    for voice, st1, want in (("calm", CALM, calm_cls), ("agit", AGIT, agit_cls)):
        r = analysis.fuse_stages(st1, SIG_SCORE, C)
        assert r["off_topic"] is off_topic, (sid, voice)
        assert r["content_boost"] is boost, (sid, voice)
        if (sid, voice) in NEAR_TIES:
            assert r["final_pred"] >= want, (sid, voice, r["blended_probs"])
        else:
            assert r["final_pred"] == want, (sid, voice, r["blended_probs"])
        if off_topic:
            np.testing.assert_allclose(r["content_probs"], [1 / 3] * 3)
        if boost:
            assert r["weights"] == list(analysis.BOOST_WEIGHTS)
            assert r["final_pred"] >= MED
        else:
            assert r["weights"] == list(analysis.BASE_WEIGHTS)


def test_irrelevant_sentences_never_get_the_floor():
    for sid, _, C, *_ in SENTENCES[:5]:
        for st1 in (CALM, AGIT):
            r = analysis.fuse_stages(st1, SIG_SCORE, C)
            assert not r["content_boost"] and not r["floor_applied"], sid


def test_calm_voice_risky_sentences_raised_by_boost():
    # With the base 0.30/0.20/0.50 weights these come out Low (vocal tone dominates);
    # the 0.70 content weight alone lifts them to Medium, so the floor is not needed.
    for sid in ("1", "2"):
        C = next(s[2] for s in SENTENCES if s[0] == sid)
        plain = analysis.combine_all(CALM, SIG_SCORE, content_analysis.stage3_probs(C))
        assert int(plain.argmax()) == LOW
        r = analysis.fuse_stages(CALM, SIG_SCORE, C)
        assert r["final_pred"] == MED and r["content_boost"] and not r["floor_applied"]


def test_floor_raises_low_to_medium_when_boost_weights_are_not_enough():
    very_calm = np.array([1.0, 0.0, 0.0])
    C = SENTENCES[5][2]                                   # sentence 1: boost fires
    blended = analysis.combine_all(very_calm, 0.0, content_analysis.stage3_probs(C),
                                   analysis.BOOST_WEIGHTS)
    assert int(np.argmax(blended)) == LOW                 # argmax alone would say Low
    r = analysis.fuse_stages(very_calm, 0.0, C)
    assert r["final_pred"] == MED and r["floor_applied"]
    assert r["confidence"] == pytest.approx(r["blended_probs"][MED])


def test_guard_blocks_boost_when_semantics_not_risky():
    # Stage 3 leans Medium/High (trigger alone would fire) but risk - safe sim = 0.03 < 0.05
    C = SENTENCES[3][2]                                   # i4, on-topic loan request
    probs = content_analysis.stage3_probs(C)
    assert probs[1] + probs[2] >= content_analysis.BOOST_MED_HIGH
    assert not content_analysis.content_signals_risk(C, probs)
    for diff, fires in ((0.049, False), (0.051, True)):    # either side of the 0.05 guard
        C2 = dict(C, avg_risk_sim=C["avg_safe_sim"] + diff)
        assert content_analysis.content_signals_risk(C2, content_analysis.stage3_probs(C2)) is fires


def test_trigger_required_for_boost():
    # Semantically risky but Stage 3 leans Low -> no boost
    C = _measured(0.05, 0.10, 0.85, 0.40, 0.60, 0.40, 0.70, 0.50)
    probs = content_analysis.stage3_probs(C)
    assert probs[1] + probs[2] < content_analysis.BOOST_MED_HIGH
    assert not content_analysis.content_signals_risk(C, probs)


@pytest.mark.parametrize("top, off", [(0.299, True), (0.30, False), (0.55, False)])
def test_off_topic_threshold(top, off):
    C = _measured(0.3, 0.6, 0.1, 0.6, 0.5, 0.3, top, 0.1)
    assert content_analysis.is_off_topic(C) is off
    probs = content_analysis.stage3_probs(C)
    if off:
        np.testing.assert_allclose(probs, [1 / 3] * 3)
        assert not content_analysis.content_signals_risk(C, probs)


def test_no_transcript_gets_no_boost_or_off_topic_flag():
    C = real_content_risk_score("")
    r = analysis.fuse_stages(CALM, SIG_SCORE, C)
    assert not r["content_boost"] and not r["off_topic"]
    np.testing.assert_allclose(r["content_probs"], [1 / 3] * 3)


def test_boost_weights_sum_to_one_and_keep_stage1_stage2_ratio():
    w1, w2, w3 = analysis.BOOST_WEIGHTS
    assert w1 + w2 + w3 == pytest.approx(1.0)
    assert w1 / w2 == pytest.approx(0.30 / 0.20)
