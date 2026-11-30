import streamlit as st
import numpy as np
import soundfile as sf
import io, os, tempfile

from analysis import run_inference, ID2LABEL, EMOTION_MAP, EMOJI

st.set_page_config(page_title="Speech Credit Risk Assessor", page_icon="🎙️", layout="centered")
st.title("🎙️ Speech-Based Credit Risk Assessor")
st.caption(
    "Three-stage analysis: vocal emotion × acoustic signals × semantic content + NLI risk classification\n\n"
    "wav2vec2 + signal analysis + Whisper + sentence-transformers + cross-encoder NLI  ·  "
    "CDS301 Deep Learning, Sai University 2026"
)

st.subheader("Input method")
mode = st.radio("", ["📁 Upload .wav file", "🎤 Record voice"], horizontal=True, label_visibility="collapsed")

audio_data, sr = None, 16000

if mode == "📁 Upload .wav file":
    uploaded = st.file_uploader("Upload a .wav file (3–5 seconds)", type=["wav"])
    if uploaded:
        audio_data, sr = sf.read(io.BytesIO(uploaded.read()))
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)
        audio_data = audio_data.astype(np.float32)
else:
    st.write("Speak naturally for 3–5 seconds about your financial situation.")
    mic = st.audio_input("Record your voice")
    if mic:
        audio_data, sr = sf.read(io.BytesIO(mic.read()))
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)
        audio_data = audio_data.astype(np.float32)

if audio_data is not None:
    with st.spinner("Analysing…"):
        result = run_inference(audio_data, sr)

    if "error" in result:
        st.error(result["error"])
        st.stop()

    for w in result.get("warnings", []):
        st.warning(w)

    final_pred  = result["final_pred"]
    confidence  = result["confidence"]
    wav_pred    = result["wav_pred"]
    feats       = result["feats"]
    sig_score   = result["sig_score"]
    sig_reasons = result["sig_reasons"]
    C           = result["content"]
    duration    = result["duration"]

    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Stress Classification", ID2LABEL[final_pred])
    col2.metric("Blended Confidence",    f"{confidence*100:.1f}%")
    col3.metric("Audio Duration",        f"{duration:.2f}s")

    emoji = EMOJI[final_pred]
    if final_pred == 2:
        st.error(f"{emoji} **Final Result: {ID2LABEL[final_pred]}**")
        st.warning("🔴 **High Risk — Escalate to manual review**")
        st.markdown("**📋 Recommended Next Steps**\n- Flag for senior loan officer\n- Request collateral documents\n- Do not auto-approve")
    elif final_pred == 1:
        st.warning(f"{emoji} **Final Result: {ID2LABEL[final_pred]}**")
        st.info("🟡 **Medium Risk — Additional verification required**")
        st.markdown("**📋 Recommended Next Steps**\n- Request income proof\n- Verify employment status\n- Run credit bureau check")
    else:
        st.success(f"{emoji} **Final Result: {ID2LABEL[final_pred]}**")
        st.success("🟢 **Low Risk — Proceed with standard process**")
        st.markdown("**📋 Recommended Next Steps**\n- Proceed with standard KYC\n- Auto-approval eligible\n- Standard interest rate")

    st.subheader("🔬 Three-Stage Analysis")

    with st.expander("Stage 1 — Vocal Emotion Model (wav2vec2) · 30% weight", expanded=True):
        st.caption("Classifies emotional affect from raw audio waveform representations")
        mp = result["model_probs"]
        for i, label in {0: "🟢 Low Stress", 1: "🟡 Medium Stress", 2: "🔴 High Stress"}.items():
            st.write(f"{label} — {mp[i]*100:.1f}%")
        st.write(f"**Emotion detected:** {EMOTION_MAP[wav_pred]}")

    with st.expander("Stage 2 — Acoustic Signal Analysis · 20% weight", expanded=True):
        st.caption("Physics-based stress markers — pitch, pauses, energy, spectral flux")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pitch Variability", f"{feats['pitch_variance']:.3f}")
        c2.metric("Pause Ratio",       f"{feats['pause_ratio']*100:.1f}%")
        c3.metric("Energy Variance",   f"{feats['energy_variance']:.3f}")
        c4.metric("Spectral Flux",     f"{feats['spectral_flux']:.2f}")
        st.write(f"**Signal Stress Score:** {sig_score:.2f} / 1.00")
        if sig_reasons:
            st.write("**Acoustic stress indicators detected:**")
            for r in sig_reasons:
                st.write(f"- {r}")

    with st.expander("Stage 3 — Semantic Content + NLI Risk Classification · 50% weight", expanded=True):
        st.caption("What you said — meaning via embeddings + zero-shot NLI financial risk classification")
        st.write(f"**Transcript:** \"{C['transcript']}\"")

        st.markdown("#### Semantic Risk Analysis")
        st.caption("Cosine similarity to financial risk/safety concept embeddings")
        s1, s2 = st.columns(2)
        s1.metric("Similarity to Risk Situations", f"{C['avg_risk_sim']:.3f}")
        s2.metric("Similarity to Safe Situations",  f"{C['avg_safe_sim']:.3f}")
        st.write(f"**Semantic Risk Score:** {C['semantic_score']:.3f} / 1.00")

        if C["risk_sims"]:
            from content_analysis import RISK_ANCHORS, SAFE_ANCHORS
            top_risk_idx = int(np.argmax(C["risk_sims"]))
            top_safe_idx = int(np.argmax(C["safe_sims"]))
            st.caption(f"Closest risk match: \"{RISK_ANCHORS[top_risk_idx]}\" ({C['top_risk_sim']:.3f})")
            st.caption(f"Closest safe match: \"{SAFE_ANCHORS[top_safe_idx]}\" ({C['top_safe_sim']:.3f})")

        st.markdown("#### NLI Financial Risk Classification")
        st.caption("Zero-shot cross-encoder NLI — understands financial meaning, not just polarity")
        n1, n2, n3 = st.columns(3)
        n1.metric("🔴 High Risk",   f"{C['nli_high']:.3f}")
        n2.metric("🟡 Medium Risk", f"{C['nli_medium']:.3f}")
        n3.metric("🟢 Low Risk",    f"{C['nli_low']:.3f}")
        st.write(f"**NLI Risk Score:** {C['nli_score']:.3f} / 1.00")
        st.write(f"**Combined Content Score:** {C['score']:.3f} / 1.00")

        st.markdown("#### Why NLI?")
        st.info(
            "Unlike sentiment analysis (positive/negative), NLI evaluates whether a statement "
            "entails a financial risk hypothesis. "
            "\"I need a loan but have no job and no income\" → correctly scored as high credit risk "
            "even though the sentence is grammatically neutral."
        )