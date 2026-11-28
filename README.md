# Speech-Based Credit Risk Assessment

A deep learning system that classifies financial stress from speech using a fine-tuned wav2vec2 Transformer, applied to NBFC loan officer workflows in India.

## Results
- Test Accuracy: 91.67%
- Weighted F1: 0.9164
- Dataset: RAVDESS (1,440 clips, 24 actors)
- Architecture: wav2vec2-base fine-tuned for 3-class stress classification

## Stress Classes
- Low Stress → Proceed
- Medium Stress → Verify Income Documents  
- High Stress → Refer for Manual Review

## Stack
- Model: HuggingFace Transformers (wav2vec2)
- Frontend: Streamlit
- Audio: soundfile, scipy
- Training: PyTorch, Google Colab T4 GPU

## Run Locally
```bash
pip install streamlit transformers torch soundfile scipy numpy
streamlit run app.py
```

## Project Report
CDS301 Deep Learning — Sai University, Semester V, 2026-27
