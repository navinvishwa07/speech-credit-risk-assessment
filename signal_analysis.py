import numpy as np

def trim_silence(audio: np.ndarray, sr: int, threshold: float = 0.01) -> np.ndarray:
    energy = audio ** 2
    peak   = energy.max()
    if peak < 1e-8:
        return audio
    mask    = energy > threshold * peak
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return audio
    return audio[indices[0]: indices[-1] + 1]

def extract_signal_features(audio: np.ndarray, sr: int = 16000) -> dict:
    frame_size = int(sr * 0.025)
    hop        = int(sr * 0.010)
    frames = [audio[i: i + frame_size] for i in range(0, len(audio) - frame_size, hop)]
    if not frames:
        return {"pitch_variance": 0.0, "speech_ratio": 0.0, "pause_ratio": 1.0,
                "energy_variance": 0.0, "spectral_flux": 0.0}

    energies      = np.array([f.var() for f in frames])
    threshold     = energies.mean() * 0.1
    speech_frames = int((energies > threshold).sum())
    pause_frames  = len(frames) - speech_frames
    speech_ratio  = speech_frames / len(frames)
    pause_ratio   = pause_frames  / len(frames)

    zcr            = np.array([((f[:-1] * f[1:]) < 0).sum() / len(f) for f in frames])
    pitch_variance = float(zcr.var())

    sp_energies     = energies[energies > threshold]
    energy_variance = float(sp_energies.var()) if len(sp_energies) > 1 else 0.0

    specs        = np.array([np.abs(np.fft.rfft(f, n=frame_size)) for f in frames])
    flux         = np.array([np.sum((specs[i] - specs[i-1])**2)**0.5 for i in range(1, len(specs))])
    spectral_flux = float(flux.mean()) if len(flux) > 0 else 0.0

    return {
        "pitch_variance":  pitch_variance,
        "speech_ratio":    float(speech_ratio),
        "pause_ratio":     float(pause_ratio),
        "energy_variance": energy_variance,
        "spectral_flux":   spectral_flux,
    }

def signal_stress_score(feats: dict) -> tuple:
    score, reasons = 0.0, []
    if feats["pitch_variance"] > 0.10:
        score += 0.30; reasons.append(f"High pitch variability ({feats['pitch_variance']:.3f})")
    if feats["pause_ratio"] > 0.40:
        score += 0.25; reasons.append(f"High pause ratio ({feats['pause_ratio']*100:.1f}%)")
    elif feats["pause_ratio"] > 0.25:
        score += 0.10; reasons.append(f"Moderate pausing ({feats['pause_ratio']*100:.1f}%)")
    if feats["energy_variance"] > 0.05:
        score += 0.25; reasons.append(f"High energy fluctuation ({feats['energy_variance']:.3f})")
    if feats["spectral_flux"] > 3.0:
        score += 0.20; reasons.append(f"High spectral flux ({feats['spectral_flux']:.2f})")
    return float(np.clip(score, 0.0, 1.0)), reasons
