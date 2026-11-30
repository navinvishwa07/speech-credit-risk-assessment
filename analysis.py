import numpy as np
import soundfile as sf
import tempfile
import os

from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
import torch
import streamlit as st

from signal_analysis import extract_signal_features, signal_stress_score, trim_silence
from content_analysis import transcribe, content_risk_score, content_to_probs

MODEL_PATH  = "beanzu/speech-credit-risk-assessment"
ID2LABEL    = {0: "Low Stress", 1: "Medium Stress", 2: "High Stress"}
EMOTION_MAP = {0: "Neutral / Calm / Happy", 1: "Sad / Disgust", 2: "Angry / Fearful / Surprised"}

MIN_SECONDS   = 0.5     # shortest usable clip after silence trimming
MAX_SECONDS   = 60.0    # longest accepted clip (bounds latency / memory)
MIN_PEAK      = 1e-3    # below this the clip is treated as silence
TRAIN_SAMPLES = 64000   # wav2vec2 was fine-tuned on 4.0 s windows at 16 kHz
EMOJI       = {0: "🟢", 1: "🟡", 2: "🔴"}

@st.cache_resource
def load_model():
    model     = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    model.eval()
    return model, extractor

def validate_audio(audio, sr):
    """Return (clean_audio, None) or (None, user_message). Runs before any model call."""
    if audio is None or not isinstance(audio, np.ndarray) or audio.size == 0:
        return None, "No audio received — please upload or record a clip."
    if not isinstance(sr, (int, np.integer)) or not (8000 <= sr <= 48000):
        return None, "Unsupported sample rate — please use a standard WAV (8–48 kHz)."
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not np.all(np.isfinite(audio)):
        return None, "The audio file is corrupted (contains invalid values)."
    if len(audio) / sr > MAX_SECONDS:
        return None, f"Clip too long — please keep it under {int(MAX_SECONDS)} seconds."
    if float(np.abs(audio).max()) < MIN_PEAK:
        return None, "The recording is silent — please check your microphone and try again."
    return audio, None

def combine_all(model_probs, signal_score, content_score):
    sig_high   = float(np.clip(signal_score * 1.2, 0.0, 1.0))
    sig_low    = float(np.clip(1.0 - signal_score * 1.5, 0.0, 1.0))
    sig_medium = float(np.clip(1.0 - sig_high - sig_low, 0.0, 1.0))
    sig_probs  = np.array([sig_low, sig_medium, sig_high])
    sig_probs  = sig_probs / sig_probs.sum()
    content_probs = content_to_probs(content_score)
    blended = 0.30 * model_probs + 0.20 * sig_probs + 0.50 * content_probs
    return blended / blended.sum()

def run_inference(audio, sr):
    audio, err = validate_audio(audio, sr)
    if err:
        return {"error": err}

    audio = trim_silence(audio, sr)
    if len(audio) < sr * MIN_SECONDS:
        return {"error": "Recording too short after removing silence — please speak for at least 2 seconds."}
    if sr != 16000:
        import scipy.signal as sps
        audio = sps.resample_poly(audio, 16000, sr).astype(np.float32)
        sr = 16000
    peak = float(np.abs(audio).max())
    if peak > 1.0:                      # integer-range audio -> [-1, 1]
        audio = audio / max(peak, 32768.0 if peak > 1.5 else peak)
    audio = audio.astype(np.float32)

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
        C = content_risk_score(transcript)
    except Exception:
        warnings.append("Speech-to-text failed, so the content stage used neutral values.")
        C = content_risk_score("")
    if not C.get("transcript"):
        warnings.append("No speech could be transcribed; the content stage used neutral values.")

    blended    = combine_all(model_probs, sig_score, C["score"])
    final_pred = int(blended.argmax())
    confidence = float(blended[final_pred])

    return {
        "final_pred": final_pred, "confidence": confidence,
        "blended_probs": blended.tolist(),
        "wav_pred": wav_pred, "model_probs": model_probs.tolist(),
        "feats": feats, "sig_score": sig_score, "sig_reasons": sig_reasons,
        "content": C, "duration": len(audio) / sr, "warnings": warnings,
    }