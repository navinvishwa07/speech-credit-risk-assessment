# Speech-Based Credit Risk Assessment

A deployed deep learning application that evaluates loan applicants through **three-stage speech analysis** — vocal emotion, acoustic signals, and semantic content — producing a High / Medium / Low credit risk classification in real time.

**Live App → [speech-credit-risk-assessment.streamlit.app](https://speech-credit-risk-assessment.streamlit.app)**

---

## Overview

Traditional credit scoring ignores behavioural signals. This system analyses *how* a person speaks — vocal stress, speech pattern irregularities, and the financial meaning of what they say — to surface risk indicators that written applications cannot reveal.

| Stage | Model | Weight |
|---|---|---|
| Vocal Emotion | `wav2vec2-base` fine-tuned on RAVDESS | 30% |
| Acoustic Signals | Pitch variability · Pause ratio · Energy variance · Spectral flux | 20% |
| Semantic Content | `all-MiniLM-L6-v2` embeddings + `nli-MiniLM2-L6-H768` cross-encoder | 50% |

---

## Demo

Upload a `.wav` file or record your voice directly in the browser. The app transcribes the audio (Whisper), runs all three stages in parallel, and returns a blended risk verdict.

**Example — High Risk detection:**
> *"I have no job and no income. I have no way of repaying this loan."*
> → NLI High Risk: 0.776 · Content Score: 0.877 · **Final: High Risk**

---

## Architecture

```
app.py              — Streamlit UI: input collection, result rendering
analysis.py         — Orchestration: silence trimming, resampling, stage blending
signal_analysis.py  — Stage 2: frame-level acoustic feature extraction
content_analysis.py — Stage 3: Whisper STT + sentence-transformers + CrossEncoder NLI
```

**Pipeline:**
```
Audio input
  → trim_silence()
  → resample to 16 kHz / normalise
  ├── Stage 1: wav2vec2 → [Low, Medium, High] probs      (×0.30)
  ├── Stage 2: ZCR / RMS / spectral features → stress score (×0.20)
  └── Stage 3: Whisper → transcript
                → semantic cosine similarity (risk/safe anchors)
                → cross-encoder NLI entailment              (×0.50)
  → weighted blend → final risk class + confidence
```

---

## Model

- **Base model:** `facebook/wav2vec2-base`
- **Dataset:** RAVDESS (1,440 clips · 24 actors · 3 stress classes)
- **Training:** Google Colab T4 · 10 epochs · AdamW lr=2e-5
- **Checkpoint:** [beanzu/speech-credit-risk-assessment](https://huggingface.co/beanzu/speech-credit-risk-assessment)

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 93.10% | **91.67%** |
| Macro F1 | 0.930 | **0.9164** |

---

## Installation

```bash
git clone https://github.com/navinvishwa07/speech-credit-risk-assessment
cd speech-credit-risk-assessment
pip install -r requirements.txt
streamlit run app.py
```

**Requirements:** Python 3.9–3.12 · 4 GB RAM recommended (models load on first run)

---

## Stack

| Layer | Technology |
|---|---|
| Frontend / Deployment | Streamlit · Streamlit Cloud |
| Core model | HuggingFace Transformers · PyTorch |
| Speech transcription | OpenAI Whisper (whisper-small) |
| Semantic NLP | sentence-transformers · CrossEncoder |
| Audio processing | soundfile · scipy · numpy |

---

## Limitations

- English-only transcription (Whisper-small)
- Trained on acted speech (RAVDESS) — may not fully generalise to naturalistic audio
- CPU inference on free tier (~8–12 s per request)
- Risk score is a **supplementary signal** — human review required before any adverse credit decision

---

## Project

**Course:** CDS301 Deep Learning · Sai University, Chennai · Semester V · 2026–27  
**Author:** Navin Vishwa (Roll No. 240200089)