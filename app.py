import streamlit as st
import numpy as np
import soundfile as sf
import io
from analysis import (
    run_inference, ID2LABEL, EMOTION_MAP,
    EMOJI, RECOMMEND, ACTION
)

st.title("🎙️ Speech-Based Credit Risk Assessor")
st.markdown("Two-stage analysis: **vocal emotion model** × **acoustic signal features** → stress classification")
st.caption("wav2vec2 + signal analysis · CDS301 Deep Learning, Sai University 2026")
st.divider()

mode = st.radio("Input method", ["📁 Upload .wav file", "🎤 Record voice"], horizontal=True)

audio_data, sr_data = None, None

if mode == "📁 Upload .wav file":
    uploaded = st.file_uploader("Upload a .wav file (3–5 seconds)", type=["wav"])
    if uploaded:
        st.audio(uploaded, format="audio/wav")
        audio_data, sr_data = sf.read(io.BytesIO(uploaded.read()))

elif mode == "🎤 Record voice":
    st.info("Speak naturally for 3–5 seconds — describe your income, expenses, or financial situation.")
    recorded = st.audio_input("Record your voice")
    if recorded:
        st.audio(recorded, format="audio/wav")
        audio_data, sr_data = sf.read(io.BytesIO(recorded.read()))

if audio_data is not None:
    with st.spinner("Running two-stage analysis..."):
        R = run_inference(audio_data, sr_data)

    pred       = R["pred"]
    confidence = float(R["blended"][pred]) * 100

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
    st.subheader("🔬 Two-Stage Analysis Breakdown")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Stage 1 — Vocal Emotion Model (wav2vec2)**")
        st.caption("Detects emotional affect from learned audio representations")
        for i, label in enumerate(["Low Stress", "Medium Stress", "High Stress"]):
            pct  = float(R["model_probs"][i]) * 100
            bold = "**" if i == int(np.argmax(R["model_probs"])) else ""
            st.write(f"{EMOJI[i]} {bold}{label}{bold} — {pct:.1f}%")
            st.progress(float(R["model_probs"][i]))
        st.caption(f"Emotion detected: *{EMOTION_MAP[int(np.argmax(R['model_probs']))]}*")

    with col2:
        st.markdown("**Stage 2 — Acoustic Signal Analysis**")
        st.caption("Independent stress markers from raw audio physics")
        feats = R["feats"]
        st.metric("Pitch Variability",   f"{feats['pitch_variance']:.3f}")
        st.metric("Pause Ratio",         f"{feats['pause_ratio']:.1%}")
        st.metric("Energy Variance",     f"{feats['energy_variance']:.3f}")
        st.metric("Spectral Flux",       f"{feats['spectral_flux']:.2f}")
        st.metric("Signal Stress Score", f"{R['signal_score']:.2f} / 1.00")
        if R["signal_flags"]:
            st.warning("Stress indicators detected:")
            for flag in R["signal_flags"]:
                st.markdown(f"  - {flag}")
        else:
            st.success("No significant acoustic stress markers")

    st.divider()
    st.subheader("⚖️ Cross-Referenced Final Probabilities")
    st.caption("60% vocal model · 40% acoustic signal")
    for i, label in enumerate(["Low Stress", "Medium Stress", "High Stress"]):
        pct  = float(R["blended"][i]) * 100
        bold = "**" if i == pred else ""
        st.write(f"{EMOJI[i]} {bold}{label}{bold} — {pct:.1f}%")
        st.progress(float(R["blended"][i]))

    with st.expander("ℹ️ About this pipeline"):
        st.markdown("""
        **Stage 1 — Wav2Vec2 Emotion Model**  
        Fine-tuned on RAVDESS (1,440 clips, 24 actors). Classifies vocal affect into 3 stress tiers.

        **Stage 2 — Acoustic Signal Analysis**  
        Physics-based: pitch variability, pause ratio, RMS energy variance, spectral flux.

        **Stage 3 — Cross-Reference**  
        60/40 weighted blend. If model says low stress but signal flags high pitch variance, final score shifts accordingly.
        """)
