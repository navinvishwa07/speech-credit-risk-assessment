import gradio as gr
import torch
import numpy as np
import soundfile as sf
from scipy.signal import resample
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

MODEL_PATH = "beanzu/speech-credit-risk-assessment"
ID2LABEL   = {0: "Low Stress", 1: "Medium Stress", 2: "High Stress"}
RECOMMEND  = {
    0: "✅ Low Risk — Proceed",
    1: "⚠️ Medium Risk — Verify Income Documents",
    2: "🔴 High Risk — Refer for Manual Review",
}

fe    = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def predict(audio_path):
    audio, sr = sf.read(audio_path)
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample(audio, int(len(audio) * 16000 / sr))
    audio = audio.astype(np.float32)
    inputs = fe(audio, sampling_rate=16000, return_tensors="pt",
                max_length=64000, truncation=True, padding="max_length")
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    probs  = torch.softmax(logits, dim=-1).numpy()[0]
    pred   = int(np.argmax(probs))
    label  = ID2LABEL[pred]
    rec    = RECOMMEND[pred]
    breakdown = {
        "Low Stress":    float(probs[0]),
        "Medium Stress": float(probs[1]),
        "High Stress":   float(probs[2]),
    }
    return label, rec, breakdown

demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Upload a .wav file (3–5 seconds)"),
    outputs=[
        gr.Textbox(label="Stress Level"),
        gr.Textbox(label="Risk Recommendation"),
        gr.Label(label="Confidence Breakdown"),
    ],
    title="🎙️ Speech-Based Financial Stress Detector",
    description="Upload a short audio clip to assess financial stress level for NBFC credit risk evaluation. Powered by fine-tuned wav2vec2 Transformer (91.67% accuracy on RAVDESS test set).",
    examples=None,
)

demo.launch()
