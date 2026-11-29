import numpy as np
import streamlit as st
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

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

NLI_LABELS = [
    "this person is a high credit risk and cannot repay a loan",
    "this person is a medium credit risk and needs verification",
    "this person is a low credit risk and can repay a loan",
]

@st.cache_resource
def load_whisper():
    import whisper
    return whisper.load_model("small")

@st.cache_resource
def load_sentence_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_nli():
    return pipeline(
        "zero-shot-classification",
        model="typeform/distilbart-mnli-12-3",
        device="cpu",
    )

@st.cache_resource
def get_anchor_embeddings():
    smodel = load_sentence_model()
    risk_embs = smodel.encode(RISK_ANCHORS, convert_to_tensor=True)
    safe_embs = smodel.encode(SAFE_ANCHORS,  convert_to_tensor=True)
    return risk_embs, safe_embs

def transcribe(audio_path: str) -> str:
    model = load_whisper()
    result = model.transcribe(audio_path, fp16=False)
    return result["text"].strip()

def content_risk_score(transcript: str) -> dict:
    if not transcript or len(transcript.strip()) < 3:
        return {
            "score": 0.5, "semantic_score": 0.5,
            "nli_score": 0.5,
            "nli_high": 0.33, "nli_medium": 0.34, "nli_low": 0.33,
            "avg_risk_sim": 0.0, "avg_safe_sim": 0.0,
            "top_risk_sim": 0.0, "top_safe_sim": 0.0,
            "risk_sims": [], "safe_sims": [],
            "transcript": transcript,
        }

    smodel = load_sentence_model()
    nli_pipe = load_nli()
    risk_embs, safe_embs = get_anchor_embeddings()

    t_emb = smodel.encode(transcript, convert_to_tensor=True)
    risk_sims = util.cos_sim(t_emb, risk_embs)[0].cpu().numpy()
    safe_sims = util.cos_sim(t_emb, safe_embs)[0].cpu().numpy()

    avg_risk_sim = float(risk_sims.mean())
    avg_safe_sim = float(safe_sims.mean())
    top_risk_sim = float(risk_sims.max())
    top_safe_sim = float(safe_sims.max())

    semantic_score = float(np.clip((avg_risk_sim - avg_safe_sim + 1.0) / 2.0, 0.0, 1.0))

    nli_result = nli_pipe(transcript, NLI_LABELS, multi_label=False)
    label_score = dict(zip(nli_result["labels"], nli_result["scores"]))

    nli_high   = float(label_score.get(NLI_LABELS[0], 0.33))
    nli_medium = float(label_score.get(NLI_LABELS[1], 0.34))
    nli_low    = float(label_score.get(NLI_LABELS[2], 0.33))

    nli_score = float(np.clip(nli_high * 1.0 + nli_medium * 0.5 + nli_low * 0.0, 0.0, 1.0))
    final_score = float(np.clip(0.50 * semantic_score + 0.50 * nli_score, 0.0, 1.0))

    return {
        "score":          final_score,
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
        "transcript":     transcript,
    }

def content_to_probs(score: float):
    high   = float(np.clip(score * 1.2, 0.0, 1.0))
    low    = float(np.clip(1.0 - score * 1.5, 0.0, 1.0))
    medium = float(np.clip(1.0 - high - low, 0.0, 1.0))
    probs  = np.array([low, medium, high])
    return probs / probs.sum()
