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
EMOTION_MAP = {0: "Calm / Happy", 1: "Fearful / Surprised", 2: "Angry / Distressed"}
EMOJI       = {0: "🟢", 1: "🟡", 2: "🔴"}

@st.cache_resource
def load_model():
    model     = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    model.eval()
    return model, extractor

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
    audio = trim_silence(audio, sr)
    if len(audio) < sr * 0.5:
        return {"error": "Recording too short or silent — please speak for at least 2 seconds."}
    if sr != 16000:
        import scipy.signal as sps
        audio = sps.resample_poly(audio, 16000, sr).astype(np.float32)
        sr = 16000
    if audio.max() > 1.0:
        audio = audio / 32768.0
    audio = audio.astype(np.float32)

    model, extractor = load_model()
    inputs = extractor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    model_probs = torch.softmax(logits, dim=-1)[0].numpy()
    wav_pred    = int(model_probs.argmax())

    feats = extract_signal_features(audio, sr)
    sig_score, sig_reasons = signal_stress_score(feats)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio, sr)
        tmp_path = f.name
    try:
        transcript = transcribe(tmp_path)
        C          = content_risk_score(transcript)
    finally:
        os.unlink(tmp_path)

    blended    = combine_all(model_probs, sig_score, C["score"])
    final_pred = int(blended.argmax())
    confidence = float(blended[final_pred])

    return {
        "final_pred": final_pred, "confidence": confidence,
        "blended_probs": blended.tolist(),
        "wav_pred": wav_pred, "model_probs": model_probs.tolist(),
        "feats": feats, "sig_score": sig_score, "sig_reasons": sig_reasons,
        "content": C, "duration": len(audio) / sr,
    }
