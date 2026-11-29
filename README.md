# Speech-Based Credit Risk Assessment

AI-powered financial stress detection from voice for NBFC loan officer workflows.

## File Structure

- app.py — Streamlit UI
- analysis.py — Orchestration and blending
- signal_analysis.py — Stage 2 acoustic features
- content_analysis.py — Stage 3 Whisper + embeddings + sentiment

## Architecture

Stage 1: wav2vec2 vocal emotion model (30%)
Stage 2: Acoustic signal analysis — pitch, pauses, energy, flux (20%)
Stage 3: Whisper STT + semantic embeddings + DistilBERT sentiment (50%)

No keyword matching. Meaning derived from sentence embeddings.

## Results

Test Accuracy: 91.67%
Weighted F1: 0.9164
Dataset: RAVDESS (1440 clips, 24 actors)
Model: wav2vec2-base fine-tuned for sequence classification

## Run Locally

pip install -r requirements.txt
streamlit run app.py

## Project

CDS301 Deep Learning, Sai University, Semester V, 2026-27
