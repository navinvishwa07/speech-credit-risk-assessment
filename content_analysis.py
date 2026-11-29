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
    smodel    = load_sentence_model()
    risk_embs = smodel.encode(RISK_ANCHORS, convert_to_tensor=True)
    safe_embs = smodel.encode(SAFE_ANCHORS, convert_to_tensor=True)
    return risk_embs, safe_embs

def transcribe(audio, sr=16000):
    whisper = load_whisper()
    result  = whisper({"raw": audio, "sampling_rate": sr})
    return result["text"].strip()

def content_risk_score(transcript):
    smodel         = load_sentence_model()
    sentiment_pipe = load_sentiment()
    risk_embs, safe_embs = get_anchor_embeddings()

    t_emb         = smodel.encode(transcript, convert_to_tensor=True)
    risk_sims     = util.cos_sim(t_emb, risk_embs)[0].numpy()
    safe_sims     = util.cos_sim(t_emb, safe_embs)[0].numpy()

    avg_risk_sim   = float(np.mean(risk_sims))
    avg_safe_sim   = float(np.mean(safe_sims))
    top_risk_sim   = float(np.max(risk_sims))
    top_safe_sim   = float(np.max(safe_sims))
    semantic_score = (avg_risk_sim - avg_safe_sim + 1.0) / 2.0

    sent_result     = sentiment_pipe(transcript[:512])[0]
    sentiment       = sent_result["label"]
    sent_conf       = sent_result["score"]
    sentiment_score = sent_conf if sentiment == "NEGATIVE" else 1.0 - sent_conf

    final_score = 0.60 * semantic_score + 0.40 * sentiment_score

    return {
        "score":           float(np.clip(final_score, 0.0, 1.0)),
        "semantic_score":  semantic_score,
        "sentiment":       sentiment,
        "sent_conf":       sent_conf,
        "sentiment_score": sentiment_score,
        "avg_risk_sim":    avg_risk_sim,
        "avg_safe_sim":    avg_safe_sim,
        "top_risk_sim":    top_risk_sim,
        "top_safe_sim":    top_safe_sim,
        "risk_sims":       risk_sims.tolist(),
        "safe_sims":       safe_sims.tolist(),
    }

def content_to_probs(score):
    high   = float(np.clip(score * 1.2, 0.0, 1.0))
    low    = float(np.clip(1.0 - score * 1.5, 0.0, 1.0))
    medium = float(np.clip(1.0 - high - low, 0.0, 1.0))
    probs  = np.array([low, medium, high])
    return probs / probs.sum()
