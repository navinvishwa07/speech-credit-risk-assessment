import streamlit as st
import numpy as np
import soundfile as sf
import io
from analysis import (
    run_inference, ID2LABEL, EMOTION_MAP,
    EMOJI, RECOMMEND, ACTION,
)
from content_analysis import RISK_ANCHORS, SAFE_ANCHORS

st.title("🎙️ Speech-Based Credit Risk Assessor")
st.markdown("Three-stage analysis: **vocal emotion** × **acoustic signals** × **semantic content + NLI risk classification**")
st.caption("wav2vec2 + signal analysis + Whisper + sentence-transformers + BART-MNLI · CDS301 Deep Learning, Sai University 2026")
st.divider()

mode = st.radio("Input method", ["📁 Upload .wav file", "🎤 Record voice"], horizontal=True)
audio_data, sr_data = None, None

if mode == "📁 Upload .wav file":
    uploaded = st.file_uploader("Upload a .wav file (3–5 seconds)", type=["wav"])
    if uploaded:
        st.audio(uploaded, format="audio/wav")
        audio_data, sr_data = sf.read(io.BytesIO(uploaded.read()))

elif mode == "🎤 Record voice":
    st.info("Speak naturally for 3–5 seconds about your financial situation.")
    recorded = st.audio_input("Record your voice")
    if recorded:
        st.audio(recorded, format="audio/wav")
        audio_data, sr_data = sf.read(io.BytesIO(recorded.read()))

if audio_data is not None:
    with st.spinner("Running three-stage analysis..."):
        R = run_inference(audio_data, sr_data)

    pred       = R["pred"]
    confidence = float(R["blended"][pred]) * 100
    C          = R["content"]

    st.divider()
    st.subheader(f"{EMOJI[pred]} Final Result: {ID2LABEL[pred]}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Stress Classification", ID2LABEL[pred])
    c2.metric("Blended Confidence",    f"{confidence:.1f}%")
    c3.metric("Audio Duration",        f"{R['duration']:.2f}s")

    st.info(RECOMMEND[pred])

    st.subheader("📋 Recommended Next Steps")
    for step in ACTION[pred]:
        st.markdown(f"- {step}")

    st.divider()
    st.subheader("🔬 Three-Stage Analysis")

    with st.expander("Stage 1 — Vocal Emotion Model (wav2vec2)  ·  30% weight", expanded=True):
        st.caption("Classifies emotional affect from raw audio waveform representations")
        for i, label in enumerate(["Low Stress", "Medium Stress", "High Stress"]):
            pct  = float(R["model_probs"][i]) * 100
            bold = "**" if i == int(np.argmax(R["model_probs"])) else ""
            st.write(f"{EMOJI[i]} {bold}{label}{bold} — {pct:.1f}%")
            st.progress(float(R["model_probs"][i]))
        st.caption(f"Emotion detected: *{EMOTION_MAP[int(np.argmax(R['model_probs']))]}*")

    with st.expander("Stage 2 — Acoustic Signal Analysis  ·  20% weight", expanded=True):
        st.caption("Physics-based stress markers — pitch, pauses, energy, spectral flux")
        feats = R["feats"]
        c1, c2 = st.columns(2)
        c1.metric("Pitch Variability",   f"{feats['pitch_variance']:.3f}")
        c1.metric("Pause Ratio",         f"{feats['pause_ratio']:.1%}")
        c2.metric("Energy Variance",     f"{feats['energy_variance']:.3f}")
        c2.metric("Spectral Flux",       f"{feats['spectral_flux']:.2f}")
        st.metric("Signal Stress Score", f"{R['signal_score']:.2f} / 1.00")
        if R["signal_flags"]:
            st.warning("Acoustic stress indicators detected:")
            for flag in R["signal_flags"]:
                st.markdown(f"  - {flag}")
        else:
            st.success("No significant acoustic stress markers")

    with st.expander("Stage 3 — Semantic Content + NLI Risk Classification  ·  50% weight", expanded=True):
        st.caption("What you said — meaning via embeddings + zero-shot NLI financial risk classification")
        st.markdown(f"**Transcript:** *\"{R['transcript']}\"*")
        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Semantic Risk Analysis**")
            st.caption("Cosine similarity to financial risk/safety concept embeddings")
            st.metric("Similarity to Risk Situations", f"{C['avg_risk_sim']:.3f}")
            st.metric("Similarity to Safe Situations", f"{C['avg_safe_sim']:.3f}")
            st.metric("Semantic Risk Score",           f"{C['semantic_score']:.3f} / 1.00")
            top_risk_idx = int(np.argmax(C["risk_sims"]))
            top_safe_idx = int(np.argmax(C["safe_sims"]))
            st.caption(f"Closest risk match: *\"{RISK_ANCHORS[top_risk_idx]}\"* ({C['top_risk_sim']:.3f})")
            st.caption(f"Closest safe match: *\"{SAFE_ANCHORS[top_safe_idx]}\"* ({C['top_safe_sim']:.3f})")

        with col2:
            st.markdown("**NLI Financial Risk Classification**")
            st.caption("Zero-shot — understands financial meaning, not just polarity")
            st.metric("🔴 High Risk probability",    f"{C['nli_high']:.3f}")
            st.metric("🟡 Medium Risk probability",  f"{C['nli_medium']:.3f}")
            st.metric("🟢 Low Risk probability",     f"{C['nli_low']:.3f}")
            st.metric("NLI Risk Score",              f"{C['nli_score']:.3f} / 1.00")

        st.divider()
        st.metric("Combined Content Risk Score", f"{C['score']:.3f} / 1.00")
        st.caption("50% semantic embeddings + 50% NLI classification")

    st.divider()
    st.subheader("⚖️ Final Blended Probabilities")
    st.caption("30% vocal model · 20% acoustic signal · 50% semantic content")
    for i, label in enumerate(["Low Stress", "Medium Stress", "High Stress"]):
        pct  = float(R["blended"][i]) * 100
        bold = "**" if i == pred else ""
        st.write(f"{EMOJI[i]} {bold}{label}{bold} — {pct:.1f}%")
        st.progress(float(R["blended"][i]))

    with st.expander("ℹ️ About this pipeline"):
        st.markdown("""
        **Stage 1 — Wav2Vec2 (30%):** Fine-tuned on RAVDESS. Classifies vocal affect from raw waveform.

        **Stage 2 — Signal Analysis (20%):** Pitch variability, pause ratio, energy variance, spectral flux — pure audio physics.

        **Stage 3 — Semantic + NLI (50%):**
        - **Whisper** transcribes speech to text
        - **all-MiniLM-L6-v2** embeds transcript, computes cosine similarity to financial risk/safety concept anchors
        - **BART-MNLI** zero-shot classification: given the transcript, it scores probability of "high credit risk", "medium credit risk", "low credit risk" — understands financial meaning, not just positive/negative polarity
        - Blended 50/50 into final content risk score

        "I need a loan but have no job and no income" → NLI correctly scores this as high credit risk even though the sentence is grammatically polite.
        """)
