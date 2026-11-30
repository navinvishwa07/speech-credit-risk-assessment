import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer, CrossEncoder, util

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

NLI_HYPOTHESES = [
    ("This person is a high credit risk and cannot repay a loan.",   "high"),
    ("This person is a medium credit risk and needs verification.",  "medium"),
    ("This person is a low credit risk and can repay a loan.",       "low"),
]

@st.cache_resource
def load_whisper():
    import whisper
    return whisper.load_model("small")

@st.cache_resource
def load_sentence_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_nli_model():
    return CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768")

@st.cache_resource
def get_anchor_embeddings():
    smodel = load_sentence_model()
    risk_embs = smodel.encode(RISK_ANCHORS, convert_to_tensor=True)
    safe_embs = smodel.encode(SAFE_ANCHORS,  convert_to_tensor=True)
    return risk_embs, safe_embs

def entailment_index(nli_model) -> int:
    """Logit column for 'entailment'. For nli-MiniLM2-L6-H768 the order is
    contradiction / entailment / neutral, so it is 1, not 2."""
    id2label = getattr(getattr(nli_model, "config", None), "id2label", None) \
        or nli_model.model.config.id2label
    for idx, label in id2label.items():
        if str(label).lower() == "entailment":
            return int(idx)
    raise ValueError(f"NLI model has no 'entailment' label: {id2label}")

def transcribe(audio: np.ndarray, sr: int = 16000) -> str:
    import torch
    model = load_whisper()
    audio_t = torch.from_numpy(audio.astype(np.float32))
    result = model.transcribe(audio_t, fp16=False)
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
            "transcript": transcript, "available": False,
        }

    smodel    = load_sentence_model()
    nli_model = load_nli_model()
    risk_embs, safe_embs = get_anchor_embeddings()

    t_emb     = smodel.encode(transcript, convert_to_tensor=True)
    risk_sims = util.cos_sim(t_emb, risk_embs)[0].cpu().numpy()
    safe_sims = util.cos_sim(t_emb, safe_embs)[0].cpu().numpy()

    avg_risk_sim   = float(risk_sims.mean())
    avg_safe_sim   = float(safe_sims.mean())
    top_risk_sim   = float(risk_sims.max())
    top_safe_sim   = float(safe_sims.max())
    semantic_score = float(np.clip((avg_risk_sim - avg_safe_sim + 1.0) / 2.0, 0.0, 1.0))

    pairs  = [(transcript, hyp) for hyp, _ in NLI_HYPOTHESES]
    logits = nli_model.predict(pairs)
    entail_idx    = entailment_index(nli_model)
    entail_scores = np.array([float(l[entail_idx]) for l in logits])
    exp_scores    = np.exp(entail_scores - entail_scores.max())
    probs         = exp_scores / exp_scores.sum()

    nli_high, nli_medium, nli_low = float(probs[0]), float(probs[1]), float(probs[2])
    nli_score   = float(np.clip(nli_high * 1.0 + nli_medium * 0.5 + nli_low * 0.0, 0.0, 1.0))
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
        "available":      True,
    }

def content_to_probs(score: float) -> np.ndarray:
    high   = float(np.clip(score * 1.2, 0.0, 1.0))
    low    = float(np.clip(1.0 - score * 1.5, 0.0, 1.0))
    medium = float(np.clip(1.0 - high - low, 0.0, 1.0))
    probs  = np.array([low, medium, high])
    return probs / probs.sum()

NLI_WEIGHT      = 0.7   # share of the Stage 3 distribution taken from NLI directly
SEMANTIC_WEIGHT = 0.3   # share taken from the embedding-similarity score

# Hand-set from ~10 example sentences; not validated on real applicant speech.
OFF_TOPIC_SIM   = 0.3   # closest anchor similarity below this -> transcript is off-topic
BOOST_MED_HIGH  = 0.6   # Stage 3 P(Medium) + P(High) needed for the risk boost
BOOST_SIM_DIFF  = 0.05  # and avg_risk_sim - avg_safe_sim must reach this (G-sem guard)

def is_off_topic(C: dict) -> bool:
    """A transcript that resembles none of the risk/safe anchors says nothing about finances."""
    return max(C["top_risk_sim"], C["top_safe_sim"]) < OFF_TOPIC_SIM

def stage3_probs(C: dict) -> np.ndarray:
    """Stage 3 distribution over [Low, Medium, High].

    0.7 * NLI probs (low/medium/high mapped straight across) + 0.3 * content_to_probs
    of the semantic score. Uniform when there is no usable transcript or it is off-topic
    (the NLI softmax is relative, so off-topic text otherwise defaults to ~0.6 Medium).
    """
    if not C.get("available") or is_off_topic(C):
        return np.full(3, 1.0 / 3.0)
    nli   = np.array([C["nli_low"], C["nli_medium"], C["nli_high"]], dtype=float)
    probs = NLI_WEIGHT * nli + SEMANTIC_WEIGHT * content_to_probs(C["semantic_score"])
    return probs / probs.sum()

def content_signals_risk(C: dict, probs: np.ndarray) -> bool:
    """True when the content clearly points to financial risk: Stage 3 leans Medium/High
    AND the transcript is semantically closer to the risk anchors than the safe ones."""
    if not C.get("available") or is_off_topic(C):
        return False
    return bool(probs[1] + probs[2] >= BOOST_MED_HIGH
                and C["avg_risk_sim"] - C["avg_safe_sim"] >= BOOST_SIM_DIFF)
