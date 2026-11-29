import numpy as np
import soundfile as sf
from scipy.signal import resample
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification
import streamlit as st

MODEL_PATH = "beanzu/speech-credit-risk-assessment"

ID2LABEL = {0: "Low Stress", 1: "Medium Stress", 2: "High Stress"}
EMOTION_MAP = {0: "Calm / Happy", 1: "Fearful / Surprised", 2: "Angry / Distressed"}
EMOJI = {0: "🟢", 1: "🟡", 2: "🔴"}

RECOMMEND = {
    0: "✅ Low Risk — Proceed with loan processing",
    1: "⚠️ Medium Risk — Request additional income documents",
    2: "🔴 High Risk — Escalate to manual review",
}
ACTION = {
    0: ["Proceed to credit bureau check", "Standard KYC verification", "Auto-approve if score > 700"],
    1: ["Request last 3 months bank statements", "Verify employment letter", "Re-interview if needed"],
    2: ["Flag for senior loan officer", "Request collateral documents", "Do not auto-approve"],
}

@st.cache_resource
def load_model():
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return fe, model

def extract_signal_features(audio, sr=16000):
    frame_size = int(0.025 * sr)
    hop_size   = int(0.010 * sr)
    frames = [audio[i:i+frame_size] for i in range(0, len(audio)-frame_size, hop_size)]

    energies = np.array([np.sqrt(np.mean(f**2)) for f in frames])
    voiced   = energies > (0.02 * np.max(energies))
    zcr      = np.array([np.mean(np.abs(np.diff(np.sign(f)))) / 2 for f in frames])

    pitch_variance  = float(np.std(zcr[voiced])) if voiced.sum() > 0 else 0.0
    speech_ratio    = voiced.sum() / len(frames) if len(frames) > 0 else 0.0
    pause_ratio     = 1.0 - speech_ratio
    energy_variance = float(np.std(energies))

    fft_frames    = np.array([np.abs(np.fft.rfft(f, n=frame_size)) for f in frames])
    spectral_flux = float(np.mean(np.sqrt(np.sum(np.diff(fft_frames, axis=0)**2, axis=1))))

    return {
        "pitch_variance":   pitch_variance,
        "speech_ratio":     speech_ratio,
        "pause_ratio":      pause_ratio,
        "energy_variance":  energy_variance,
        "spectral_flux":    spectral_flux,
    }

def signal_stress_score(feats):
    score, reasons = 0.0, []

    if feats["pitch_variance"] > 0.15:
        score += 0.30
        reasons.append(f"High pitch variability ({feats['pitch_variance']:.3f})")
    elif feats["pitch_variance"] > 0.08:
        score += 0.15
        reasons.append(f"Moderate pitch variability ({feats['pitch_variance']:.3f})")

    if feats["pause_ratio"] > 0.50:
        score += 0.25
        reasons.append(f"High pause ratio ({feats['pause_ratio']:.1%})")
    elif feats["pause_ratio"] > 0.35:
        score += 0.12
        reasons.append(f"Moderate pausing ({feats['pause_ratio']:.1%})")

    if feats["energy_variance"] > 0.08:
        score += 0.25
        reasons.append(f"High energy fluctuation ({feats['energy_variance']:.3f})")
    elif feats["energy_variance"] > 0.04:
        score += 0.12

    if feats["spectral_flux"] > 5.0:
        score += 0.20
        reasons.append(f"High spectral flux ({feats['spectral_flux']:.2f})")
    elif feats["spectral_flux"] > 2.5:
        score += 0.10

    return min(score, 1.0), reasons

def combine_scores(model_probs, signal_score):
    sig_low    = max(0.0, 1.0 - signal_score * 2)
    sig_high   = min(1.0, signal_score * 1.5)
    sig_medium = max(0.0, 1.0 - sig_low - sig_high)
    sig_probs  = np.array([sig_low, sig_medium, sig_high])
    sig_probs  = sig_probs / sig_probs.sum()

    blended = 0.60 * model_probs + 0.40 * sig_probs
    blended = blended / blended.sum()
    pred    = int(np.argmax(blended))
    return pred, blended, sig_probs

def run_inference(audio, sr):
    duration = len(audio) / sr
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample(audio, int(len(audio) * 16000 / sr))
    audio = audio.astype(np.float32)

    fe, model = load_model()
    inputs = fe(audio, sampling_rate=16000, return_tensors="pt",
                max_length=64000, truncation=True, padding="max_length")
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    model_probs = torch.softmax(logits, dim=-1).numpy()[0]

    feats        = extract_signal_features(audio, 16000)
    signal_score, reasons = signal_stress_score(feats)
    pred, blended, sig_probs = combine_scores(model_probs, signal_score)

    return {
        "pred":         pred,
        "blended":      blended,
        "model_probs":  model_probs,
        "sig_probs":    sig_probs,
        "signal_score": signal_score,
        "signal_flags": reasons,
        "feats":        feats,
        "duration":     duration,
    }
