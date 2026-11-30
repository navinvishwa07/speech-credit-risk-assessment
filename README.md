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

Upload a `.wav` file or record your voice directly in the browser. The app validates the clip, runs the three stages in turn (Whisper transcribes the audio for Stage 3), and returns a blended risk verdict.

**Example — the same sentence with two different voices:**
> *"I have no job and no income. I have no way of repaying this loan."*
> → NLI high / medium / low: 0.329 / 0.617 / 0.054 · Stage 3 Low / Medium / High: 0.08 / 0.48 / 0.44
> → agitated voice: **High Risk** (0.48) · calm voice: **Low Risk** (0.45)

These figures use Stage 2 = 0.2 and illustrative Stage 1 vectors (calm `[0.90, 0.08, 0.02]`, agitated `[0.05, 0.25, 0.70]`). The calm-voice result shows the limitation described below.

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
  → validate_audio()  — rejects empty / silent / NaN / >60 s clips and unsupported
                        sample rates (8–48 kHz accepted); mixes stereo to mono and
                        scales integer-range samples to [-1, 1]
  → trim_silence()    — rejects clips with <0.5 s of sound left
  → resample to 16 kHz
  ├── Stage 1: wav2vec2 (first 4 s) → [Low, Medium, High] probs (×0.30)
  ├── Stage 2: ZCR / RMS / spectral features → stress score (×0.20)
  └── Stage 3: Whisper → transcript
                → semantic cosine similarity (risk/safe anchors) → semantic score
                → cross-encoder NLI entailment → [high, medium, low] probs
                → 0.7 × NLI + 0.3 × semantic → [Low, Medium, High] probs (×0.50)
  → weighted blend → final risk class + confidence
```

**Stage 3 in detail.** The NLI cross-encoder scores the transcript against three hypotheses (high, medium and low credit risk). A softmax over the entailment logits gives NLI probabilities, which map straight across: NLI low → Low, medium → Medium, high → High. The semantic score is `(mean risk-anchor similarity − mean safe-anchor similarity + 1) / 2`. `content_to_probs` turns it into a three-class distribution, and Stage 3's output is the normalised mix `0.7 × NLI + 0.3 × content_to_probs(semantic)`.

If Whisper or the content models fail, or nothing intelligible is transcribed, the app
shows a warning and Stage 3 contributes a uniform (neutral) distribution instead of
failing the whole request.

---

## Model

- **Base model:** `facebook/wav2vec2-base` with a sequence-classification head
- **Dataset:** RAVDESS speech (1,440 clips · 24 actors) · 80 / 10 / 10 train / val / test split
- **Training (Google Colab T4):** 15 epochs · AdamW lr = 3e-5 · batch size 8 · 50 warmup steps · fp16 · 4.0 s input (16 kHz) · CNN feature encoder frozen
- **Checkpoint:** [beanzu/speech-credit-risk-assessment](https://huggingface.co/beanzu/speech-credit-risk-assessment)

RAVDESS's eight emotions are mapped to three stress classes:

| Class | RAVDESS emotions |
|---|---|
| Low Stress | neutral · calm · happy |
| Medium Stress | sad · disgust |
| High Stress | angry · fearful · surprised |

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 93.10% | **91.67%** |
| Weighted F1 | 0.930 | **0.9164** |

---

## Local setup

```bash
git clone https://github.com/navinvishwa07/speech-credit-risk-assessment
cd speech-credit-risk-assessment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501. The first analysis downloads the wav2vec2 checkpoint, Whisper-small, MiniLM and the NLI cross-encoder (over 1 GB in total), so it takes a few minutes. After that the models are cached.

**Requirements:** Python 3.9–3.12 · 4 GB RAM recommended

### Tests

```bash
python -m pip install pytest
python -m pytest tests/
```

The tests use synthetic audio and mocked models, so they run offline in a few seconds.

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

- **Acted speech.** Stage 1 is trained on RAVDESS, where actors read two fixed sentences with posed emotions. Real loan conversations are spontaneous, noisier and less exaggerated, so accuracy on real audio is likely lower than the 91.67% test score.
- **Split is not speaker-independent.** The 80/10/10 split is random over clips, so the same actors appear in training and test sets. The test score therefore overstates performance on unseen speakers. A leave-actors-out split would be a fairer estimate.
- **Emotion ≠ credit risk.** The stress classes are a proxy built from emotion labels. No part of the system was trained or validated against actual repayment outcomes.
- **Heuristic Stage 2.** The acoustic thresholds (pitch variability > 0.10, pause ratio > 0.25 / 0.40, energy variance > 0.05, spectral flux > 3.0) and their score increments were hand-set, not learned or calibrated. "Pitch variability" is approximated by zero-crossing-rate variance.
- **Fixed fusion weights.** The 0.30 / 0.20 / 0.50 blend and Stage 3's 0.7 / 0.3 NLI / semantic mix were chosen by hand, not tuned on held-out data.
- **Vocal tone dominates.** For high-risk statements the NLI model tends to split between its medium and high hypotheses, so Stage 3 spreads its probability over Medium and High (0.48 / 0.44 for the example above). After the ×0.50 weight, neither class gains more than about 0.24, while a confidently calm Stage 1 adds 0.27 to Low. A calm-voiced high-risk statement can therefore still score Low: in the example above, "I have no job and no income" with a calm voice comes out Low (0.45).
- English-only transcription (Whisper-small). Stage 1 only sees the first 4 s of a clip.
- CPU inference on the free tier (~8–12 s per request).
- The risk score is a **supplementary signal**. A human must review it before any adverse credit decision.

---

## Project

**Course:** CDS301 Deep Learning · Sai University, Chennai · Semester V · 2026–27  
**Author:** Navin Vishwa (Roll No. 240200089)