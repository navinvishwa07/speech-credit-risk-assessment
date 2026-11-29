import numpy as np

def extract_signal_features(audio, sr=16000):
    frame_size = int(0.025 * sr)
    hop_size   = int(0.010 * sr)
    frames     = [audio[i:i+frame_size] for i in range(0, len(audio)-frame_size, hop_size)]

    energies        = np.array([np.sqrt(np.mean(f**2)) for f in frames])
    voiced          = energies > (0.02 * np.max(energies))
    zcr             = np.array([np.mean(np.abs(np.diff(np.sign(f)))) / 2 for f in frames])
    pitch_variance  = float(np.std(zcr[voiced])) if voiced.sum() > 0 else 0.0
    speech_ratio    = voiced.sum() / len(frames) if len(frames) > 0 else 0.0
    pause_ratio     = 1.0 - speech_ratio
    energy_variance = float(np.std(energies))
    fft_frames      = np.array([np.abs(np.fft.rfft(f, n=frame_size)) for f in frames])
    spectral_flux   = float(np.mean(np.sqrt(np.sum(np.diff(fft_frames, axis=0)**2, axis=1))))

    return {
        "pitch_variance":   pitch_variance,
        "speech_ratio":     speech_ratio,
        "pause_ratio":      pause_ratio,
        "energy_variance":  energy_variance,
        "spectral_flux":    spectral_flux,
    }

def signal_stress_score(feats):
    score, reasons = 0.0, []

    if feats["pitch_variance"] > 0.10:
        score += 0.30
        reasons.append(f"High pitch variability ({feats['pitch_variance']:.3f})")
    elif feats["pitch_variance"] > 0.05:
        score += 0.15
        reasons.append(f"Moderate pitch variability ({feats['pitch_variance']:.3f})")

    if feats["pause_ratio"] > 0.40:
        score += 0.25
        reasons.append(f"High pause ratio ({feats['pause_ratio']:.1%})")
    elif feats["pause_ratio"] > 0.25:
        score += 0.12
        reasons.append(f"Moderate pausing ({feats['pause_ratio']:.1%})")

    if feats["energy_variance"] > 0.05:
        score += 0.25
        reasons.append(f"High energy fluctuation ({feats['energy_variance']:.3f})")
    elif feats["energy_variance"] > 0.02:
        score += 0.12

    if feats["spectral_flux"] > 3.0:
        score += 0.20
        reasons.append(f"High spectral flux ({feats['spectral_flux']:.2f})")
    elif feats["spectral_flux"] > 1.5:
        score += 0.10

    return min(score, 1.0), reasons
