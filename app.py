import streamlit as st
import torch
import numpy as np
import soundfile as sf
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

MODEL_PATH = "/Users/navinvishwa/Downloads/voice_risk/voicerisk-final"
ID2LABEL   = {0: "Low Stress", 1: "Medium Stress", 2: "High Stress"}
RECOMMEND  = {
    0: ("✅ Low Risk — Proceed", "green"),
    1: ("⚠️ Medium Risk — Verify Income Documents", "orange"),
    2: ("🔴 High Risk — Refer for Manual Review", "red"),
}

@st.cache_resource
def load_model():
    fe    = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return fe, model

def predict(audio_path, fe, model):
    audio, sr = sf.read(audio_path)
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import resampy
        audio = resampy.resample(audio, sr, 16000)
    audio = audio.astype(np.float32)
    inputs = fe(audio, sampling_rate=16000, return_tensors="pt",
                max_length=64000, truncation=True, padding="max_length")
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    probs = torch.softmax(logits, dim=-1).numpy()[0]
    pred  = int(np.argmax(probs))
    return pred, probs

st.set_page_config(page_title="VoiceRisk", page_icon="🎙️")
st.title("🎙️ Speech-Based Financial Stress Detector")
st.caption("Upload a short audio clip to assess financial stress level for credit risk evaluation.")

fe, model = load_model()

uploaded = st.file_uploader("Upload a .wav file (3–5 seconds)", type=["wav"])

if uploaded:
    with open("temp_audio.wav", "wb") as f:
        f.write(uploaded.read())

    with st.spinner("Analysing..."):
        pred, probs = predict("temp_audio.wav", fe, model)

    st.audio("temp_audio.wav")

    label       = ID2LABEL[pred]
    rec, color  = RECOMMEND[pred]

    st.markdown(f"### Stress Level: **:{color}[{label}]**")
    st.markdown(f"### {rec}")
    st.markdown("---")
    st.markdown("**Confidence Breakdown**")
    col1, col2, col3 = st.columns(3)
    col1.metric("Low Stress",    f"{probs[0]:.1%}")
    col2.metric("Medium Stress", f"{probs[1]:.1%}")
    col3.metric("High Stress",   f"{probs[2]:.1%}")