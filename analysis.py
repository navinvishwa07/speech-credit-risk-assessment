import numpy as np
import scipy.signal as sps

from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
import torch
import streamlit as st

from signal_analysis import extract_signal_features, signal_stress_score, trim_silence
from content_analysis import (transcribe, content_risk_score, stage3_probs,
                              content_signals_risk, is_off_topic)

MODEL_PATH  = "beanzu/speech-credit-risk-assessment"
ID2LABEL    = {0: "Low Stress", 1: "Medium Stress", 2: "High Stress"}
EMOTION_MAP = {0: "Neutral / Calm / Happy", 1: "Sad / Disgust", 2: "Angry / Fearful / Surprised"}

MIN_SECONDS   = 0.5     # shortest usable clip after silence trimming
MAX_SECONDS   = 60.0    # longest accepted clip (bounds latency / memory)
MIN_PEAK      = 1e-3    # below this the clip is treated as silence
TRAIN_SAMPLES = 64000   # wav2vec2 was fine-tuned on 4.0 s windows at 16 kHz
EMOJI       = {0: "🟢", 1: "🟡", 2: "🔴"}

BASE_WEIGHTS  = (0.30, 0.20, 0.50)   # Stage 1 / 2 / 3
BOOST_WEIGHTS = (0.18, 0.12, 0.70)   # when the content clearly signals financial risk

@st.cache_resource
def load_model():
    model     = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    model.eval()
    return model, extractor

def validate_audio(audio, sr):
    """Return (clean_audio, None) or (None, user_message). Runs before any model call.

    clean_audio is mono float32 in [-1, 1] at the original sample rate.
    """
    if audio is None or not isinstance(audio, np.ndarray) or audio.size == 0:
        return None, "No audio received — please upload or record a clip."
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or not (8000 <= sr <= 48000):
        return None, "Unsupported sample rate — please use a standard WAV (8–48 kHz)."
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        # soundfile gives (frames, channels); also accept (channels, frames)
        if audio.shape[0] < audio.shape[1] and audio.shape[0] <= 8:
            audio = audio.T
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        return None, "Unsupported audio layout — please upload a mono or stereo WAV."
    if not np.all(np.isfinite(audio)):
        return None, "The audio file is corrupted (contains invalid values)."
    if len(audio) / sr > MAX_SECONDS:
        return None, f"Clip too long — please keep it under {int(MAX_SECONDS)} seconds."
    peak = float(np.abs(audio).max())
    if peak > 1.0:                      # integer-range samples -> [-1, 1]
        audio = audio / (32768.0 if 1.5 < peak <= 32768.0 else peak)
    if float(np.abs(audio).max()) < MIN_PEAK:
        return None, "The recording is silent — please check your microphone and try again."
    return audio.astype(np.float32), None

def combine_all(model_probs, signal_score, content_probs, weights=BASE_WEIGHTS):
    """Blend Stage 1 probs, the Stage 2 score and the Stage 3 distribution (all [L, M, H])."""
    sig_high   = float(np.clip(signal_score * 1.2, 0.0, 1.0))
    sig_low    = float(np.clip(1.0 - signal_score * 1.5, 0.0, 1.0))
    sig_medium = float(np.clip(1.0 - sig_high - sig_low, 0.0, 1.0))
    sig_probs  = np.array([sig_low, sig_medium, sig_high])
    sig_probs  = sig_probs / sig_probs.sum()
    w1, w2, w3 = weights
    blended = w1 * np.asarray(model_probs) + w2 * sig_probs + w3 * np.asarray(content_probs)
    return blended / blended.sum()

def fuse_stages(model_probs, signal_score, C):
    """Final decision from the three stages.

    Off-topic or missing transcript -> Stage 3 is a uniform 1/3 split.
    If the content clearly signals risk (content_signals_risk), Stage 3 weight rises to 0.70
    and the final class is at least Medium. Otherwise the 0.30/0.20/0.50 blend decides.
    """
    content_probs = stage3_probs(C)
    boost   = content_signals_risk(C, content_probs)
    weights = BOOST_WEIGHTS if boost else BASE_WEIGHTS
    blended = combine_all(model_probs, signal_score, content_probs, weights)
    argmax  = int(blended.argmax())
    final   = max(argmax, 1) if boost else argmax
    return {
        "final_pred": final, "confidence": float(blended[final]),
        "blended_probs": blended.tolist(), "content_probs": content_probs.tolist(),
        "weights": list(weights), "content_boost": boost,
        "floor_applied": final != argmax,
        "off_topic": bool(C.get("available")) and is_off_topic(C),
    }

def run_inference(audio, sr):
    audio, err = validate_audio(audio, sr)
    if err:
        return {"error": err}

    audio = trim_silence(audio, sr)
    if len(audio) < sr * MIN_SECONDS:
        return {"error": f"Recording too short — less than {MIN_SECONDS} s of sound after "
                          "removing silence. Please speak for at least 2 seconds."}
    if sr != 16000:
        audio = sps.resample_poly(audio, 16000, sr).astype(np.float32)
        sr = 16000

    warnings = []
    try:
        model, extractor = load_model()
    except Exception:
        return {"error": "The classification model could not be loaded. Please retry in a minute."}

    # Stage 1 sees the same 4 s window the model was trained on
    s1_audio = audio[:TRAIN_SAMPLES]
    try:
        inputs = extractor(s1_audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**inputs).logits
        model_probs = torch.softmax(logits, dim=-1)[0].numpy()
    except Exception:
        return {"error": "Voice-emotion analysis failed for this recording. Please try another clip."}
    wav_pred = int(model_probs.argmax())

    feats = extract_signal_features(audio, sr)
    sig_score, sig_reasons = signal_stress_score(feats)

    try:
        transcript = transcribe(audio, sr)
    except Exception:
        transcript = ""
        warnings.append("Speech-to-text failed, so the content stage was left neutral.")
    else:
        if len(transcript.strip()) < 3:
            warnings.append("No speech could be transcribed, so the content stage was left neutral.")
    try:
        C = content_risk_score(transcript)
    except Exception:
        warnings.append("Content analysis failed, so the content stage was left neutral.")
        C = content_risk_score("")

    return {
        **fuse_stages(model_probs, sig_score, C),
        "wav_pred": wav_pred, "model_probs": model_probs.tolist(),
        "feats": feats, "sig_score": sig_score, "sig_reasons": sig_reasons,
        "content": C, "duration": len(audio) / sr, "warnings": warnings,
    }