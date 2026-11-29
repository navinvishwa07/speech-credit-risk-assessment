import numpy as np
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import streamlit as st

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

# NLI labels — model picks which fits the transcript
NLI_LABELS = [
    "this person is a high credit risk and cannot repay a loan",
    "this person is a medium credit risk and needs verification",
    "this person is a low credit risk and can repay a loan",
]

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
def load_nli():
    # Zero-shot NLI — understands financial meaning, not just polarity
    return pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device="cpu",
    )

@st.cache_resource
def get_anchor_embeddings():
    smodel    = load_sentence_model()
    risk_embs = smodel.encode(RISK_ANCHORS, convert_to_tensor=True)
    safe_embs = smodel.encode(SAFE_ANCHORS, convert_to_tensor=True)
    return risk_embs, safe_embs

def transcribe(audio, sr=16000):
    whisper = load_whisper()
    result  = whisper({"raw": audio, "sampling_rate": sr})
    return result["text"].strip()

def content_risk_score(transcript):
    smodel       = load_sentence_model()
    nli_pipe     = load_nli()
    risk_embs, safe_embs = get_anchor_embeddings()

    # Sub-signal 1: semantic similarity via sentence embeddings
    t_emb        = smodel.encode(transcript, convert_to_tensor=True)
    risk_sims    = util.cos_sim(t_emb, risk_embs)[0].numpy()
    safe_sims    = util.cos_sim(t_emb, safe_embs)[0].numpy()

    avg_risk_sim   = float(np.mean(risk_sims))
    avg_safe_sim   = float(np.mean(safe_sims))
    top_risk_sim   = float(np.max(risk_sims))
    top_safe_sim   = float(np.max(safe_sims))
    semantic_score = (avg_risk_sim - avg_safe_sim + 1.0) / 2.0

    # Sub-signal 2: NLI zero-shot financial risk classification
    # Understands meaning — "I want a loan but can't repay" → high risk
    nli_result   = nli_pipe(transcript, candidate_labels=NLI_LABELS)
    label_scores = dict(zip(nli_result["labels"], nli_result["scores"]))

    nli_high   = label_scores.get(NLI_LABELS[0], 0.0)
    nli_medium = label_scores.get(NLI_LABELS[1], 0.0)
    nli_low    = label_scores.get(NLI_LABELS[2], 0.0)

    # NLI risk score: weighted sum (high=1.0, medium=0.5, low=0.0)
    nli_score  = nli_high * 1.0 + nli_medium * 0.5 + nli_low * 0.0

    # Blend: 50% semantic embeddings, 50% NLI classification
    final_score = 0.50 * semantic_score + 0.50 * nli_score

    return {
        "score":          float(np.clip(final_score, 0.0, 1.0)),
        "semantic_score": semantic_score,
        "nli_score":      nli_score,
        "nli_high":       nli_high,
        "nli_medium":     nli_medium,
        "nli_low":        nli_low,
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
