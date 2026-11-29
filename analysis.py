import numpy as np
import soundfile as sf
from scipy.signal import resample
import torch
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
    pipeline,
)
from sentence_transformers import SentenceTransformer, util
import streamlit as st

MODEL_PATH = "beanzu/speech-credit-risk-assessment"

ID2LABEL    = {0: "Low Stress", 1: "Medium Stress", 2: "High Stress"}
EMOTION_MAP = {0: "Calm / Happy", 1: "Fearful / Surprised", 2: "Angry / Distressed"}
EMOJI       = {0: "🟢", 1: "🟡", 2: "🔴"}
RECOMMEND   = {
    0: "✅ Low Risk — Proceed with loan processing",
    1: "⚠️ Medium Risk — Request additional income documents",
    2: "🔴 High Risk — Escalate to manual review",
}
ACTION = {
    0: ["Proceed to credit bureau check", "Standard KYC verification", "Auto-approve if score > 700"],
    1: ["Request last 3 months bank statements", "Verify employment letter", "Re-interview if needed"],
    2: ["Flag for senior loan officer", "Request collateral documents", "Do not auto-approve"],
}

# ── Semantic anchor phrases (not keywords — concept anchors) ──
# These are embedded once and used for cosine similarity scoring.
# The model finds meaning, not exact matches.
RISK_ANCHORS = [
    "I have no income or financial stability",
    "I am unemployed and struggling financially",
    "I cannot repay any loans or debts",
    "I have no assets, savings or collateral",
    "I am in a desperate financial situation",
    "I have significant debt I cannot manage",
]
SAFE_ANCHORS = [
    "I have a stable job and regular income",
    "I have savings and financial security",
    "I can comfortably repay a loan",
    "I own assets and have collateral",
    "My financial situation is stable and consistent",
]

# ── Model loaders ─────────────────────────────────────────
@st.cache_resource
def load_wav2vec():
    fe    = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return fe, model

@st.cache_resource
def load_whisper():
    return pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device="cpu",
    )

@st.cache_resource
def load_sentence_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_sentiment():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device="cpu",
    )

@st.cache_resource
def get_anchor_embeddings():
    smodel = load_sentence_model()
    risk_embs = smodel.encode(RISK_ANCHORS,  convert_to_tensor=True)
    safe_embs = smodel.encode(SAFE_ANCHORS,  convert_to_tensor=True)
    return risk_embs, safe_embs

# ── Stage 2: Signal features ──────────────────────────────
def extract_signal_features(audio, sr=16000):
    frame_size = int(0.025 * sr)
    hop_size   = int(0.010 * sr)
    frames     = [audio[i:i+frame_size] for i in range(0, len(audio)-frame_size, hop_size)]

    energies        = np.array([np.sqrt(np.mean(f**2)) for f in frames])
    voiced          = energies > (0.02 * np.max(energies))
    zcr             = np.array([np.mean(np.abs(np.diff(np.sign(f)))) / 2 for f in frames])
    pitch_variance  = float(np.std(zcr[voiced])) if voiced.sum() > 0 else 0.0
    speech_ratio    = voiced.sum() / len(frames) if len(frames) > 0 else 0.0
    pause_ratio     = 1.0 - speech_ratio
    energy_variance = float(np.std(energies))
    fft_frames      = np.array([np.abs(np.fft.rfft(f, n=frame_size)) for f in frames])
    spectral_flux   = float(np.mean(np.sqrt(np.sum(np.diff(fft_frames, axis=0)**2, axis=1))))

    return {
        "pitch_variance":   pitch_variance,
        "speech_ratio":     speech_ratio,
        "pause_ratio":      pause_ratio,
        "energy_variance":  energy_variance,
        "spectral_flux":    spectral_flux,
    }

def signal_stress_score(feats):
    score, reasons = 0.0, []
    if feats["pitch_variance"] > 0.10:
        score += 0.30
        reasons.append(f"High pitch variability ({feats['pitch_variance']:.3f})")
    elif feats["pitch_variance"] > 0.05:
        score += 0.15
        reasons.append(f"Moderate pitch variability ({feats['pitch_variance']:.3f})")
    if feats["pause_ratio"] > 0.40:
        score += 0.25
        reasons.append(f"High pause ratio ({feats['pause_ratio']:.1%})")
    elif feats["pause_ratio"] > 0.25:
        score += 0.12
        reasons.append(f"Moderate pausing ({feats['pause_ratio']:.1%})")
    if feats["energy_variance"] > 0.05:
        score += 0.25
        reasons.append(f"High energy fluctuation ({feats['energy_variance']:.3f})")
    elif feats["energy_variance"] > 0.02:
        score += 0.12
    if feats["spectral_flux"] > 3.0:
        score += 0.20
        reasons.append(f"High spectral flux ({feats['spectral_flux']:.2f})")
    elif feats["spectral_flux"] > 1.5:
        score += 0.10
    return min(score, 1.0), reasons

# ── Stage 3: Semantic + sentiment content analysis ────────
def transcribe(audio, sr=16000):
    whisper = load_whisper()
    result  = whisper({"raw": audio, "sampling_rate": sr})
    return result["text"].strip()

def content_risk_score(transcript):
    """
    Two sub-signals:
    1. Semantic similarity — how close is the transcript to
       high-risk vs safe financial situations (via embeddings)
    2. Sentiment polarity — how negative is the overall tone
       of what was said (via DistilBERT SST-2)
    """
    smodel          = load_sentence_model()
    sentiment_pipe  = load_sentiment()
    risk_embs, safe_embs = get_anchor_embeddings()

    # Embed transcript
    t_emb = smodel.encode(transcript, convert_to_tensor=True)

    # Cosine similarity to risk and safe anchors
    risk_sims = util.cos_sim(t_emb, risk_embs)[0].numpy()
    safe_sims = util.cos_sim(t_emb, safe_embs)[0].numpy()

    avg_risk_sim = float(np.mean(risk_sims))
    avg_safe_sim = float(np.mean(safe_sims))
    top_risk_sim = float(np.max(risk_sims))
    top_safe_sim = float(np.max(safe_sims))

    # Semantic risk score: how much closer to risk than safe
    semantic_score = (avg_risk_sim - avg_safe_sim + 1.0) / 2.0  # normalise to 0–1

    # Sentiment polarity
    sent_result  = sentiment_pipe(transcript[:512])[0]
    sentiment    = sent_result["label"]   # POSITIVE or NEGATIVE
    sent_conf    = sent_result["score"]   # 0–1

    # Negative sentiment → higher risk
    if sentiment == "NEGATIVE":
        sentiment_score = sent_conf          # 0.9 negative → 0.9 risk
    else:
        sentiment_score = 1.0 - sent_conf   # 0.9 positive → 0.1 risk

    # Blend: 60% semantic meaning, 40% sentiment polarity
    final_score = 0.60 * semantic_score + 0.40 * sentiment_score

    return {
        "score":          float(np.clip(final_score, 0.0, 1.0)),
        "semantic_score": semantic_score,
        "sentiment":      sentiment,
        "sent_conf":      sent_conf,
        "sentiment_score":sentiment_score,
        "avg_risk_sim":   avg_risk_sim,
        "avg_safe_sim":   avg_safe_sim,
        "top_risk_sim":   top_risk_sim,
        "top_safe_sim":   top_safe_sim,
        "risk_sims":      risk_sims.tolist(),
        "safe_sims":      safe_sims.tolist(),
    }

def content_to_probs(score):
    high   = float(np.clip(score * 1.2, 0.0, 1.0))
    low    = float(np.clip(1.0 - score * 1.5, 0.0, 1.0))
    medium = float(np.clip(1.0 - high - low, 0.0, 1.0))
    probs  = np.array([low, medium, high])
    return probs / probs.sum()

# ── Final blend ───────────────────────────────────────────
def combine_all(model_probs, signal_score, content_score):
    sig_low    = max(0.0, 1.0 - signal_score * 2)
    sig_high   = min(1.0, signal_score * 1.5)
    sig_medium = max(0.0, 1.0 - sig_low - sig_high)
    sig_probs  = np.array([sig_low, sig_medium, sig_high])
    sig_probs  = sig_probs / sig_probs.sum()

    content_probs = content_to_probs(content_score)

    # Weights: 30% vocal model, 20% signal, 50% content
    blended = (0.30 * model_probs +
               0.20 * sig_probs   +
               0.50 * content_probs)
    blended = blended / blended.sum()
    pred    = int(np.argmax(blended))
    return pred, blended, sig_probs, content_probs

# ── Main ─────────────────────────────────────────────────
def run_inference(audio, sr):
    duration = len(audio) / sr
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample(audio, int(len(audio) * 16000 / sr))
    audio = audio.astype(np.float32)

    # Stage 1 — wav2vec2
    fe, model   = load_wav2vec()
    inputs      = fe(audio, sampling_rate=16000, return_tensors="pt",
                     max_length=64000, truncation=True, padding="max_length")
    with torch.no_grad():
        logits  = model(inputs.input_values).logits
    model_probs = torch.softmax(logits, dim=-1).numpy()[0]

    # Stage 2 — signal
    feats        = extract_signal_features(audio, 16000)
    signal_score, signal_flags = signal_stress_score(feats)

    # Stage 3 — content
    transcript   = transcribe(audio, 16000)
    content      = content_risk_score(transcript)

    # Blend
    pred, blended, sig_probs, content_probs = combine_all(
        model_probs, signal_score, content["score"]
    )

    return {
        "pred":          pred,
        "blended":       blended,
        "model_probs":   model_probs,
        "sig_probs":     sig_probs,
        "content_probs": content_probs,
        "signal_score":  signal_score,
        "signal_flags":  signal_flags,
        "content":       content,
        "transcript":    transcript,
        "feats":         feats,
        "duration":      duration,
    }
