"""
Feature extraction for AI fake voice detection.

Extracts traditional signal processing features that capture differences
between real human speech and AI-generated/synthesized speech:
  - MFCC (Mel-frequency cepstral coefficients) + deltas
  - Spectral features (centroid, bandwidth, flatness, rolloff, contrast)
  - Zero-crossing rate
  - Short-time energy (RMS)
  - Fundamental frequency (F0) statistics
  - Chroma features
"""

import warnings
import numpy as np
from scipy import stats
import librosa


def extract_features_from_file(audio_path, sr=16000, n_mfcc=20, max_duration=10.0):
    """Load an audio file and extract a fixed-length feature vector.

    Args:
        audio_path: Path to the audio file.
        sr: Target sample rate (Hz).
        n_mfcc: Number of MFCC coefficients.
        max_duration: Maximum duration in seconds to analyze (takes center segment).

    Returns:
        dict of feature_name -> float, or None if the file is unusable.
    """
    try:
        y, sr = librosa.load(audio_path, sr=sr, mono=True)
    except Exception:
        return None

    # Trim leading/trailing silence
    y, _ = librosa.effects.trim(y, top_db=20)

    if len(y) < sr * 0.5:
        return None

    # For long files, take a center segment
    max_samples = int(max_duration * sr)
    if len(y) > max_samples:
        start = (len(y) - max_samples) // 2
        y = y[start:start + max_samples]

    return extract_features(y, sr, n_mfcc)


def extract_features(y, sr, n_mfcc=20):
    """Extract all features from a pre-loaded audio array.

    Args:
        y: Audio time series (1-D numpy array).
        sr: Sample rate.
        n_mfcc: Number of MFCC coefficients.

    Returns:
        dict of feature_name -> float.
    """
    features = {}

    # --- MFCC + Delta + Delta-Delta ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    for name, feat in [('mfcc', mfcc), ('mfcc_delta', mfcc_delta), ('mfcc_delta2', mfcc_delta2)]:
        for i in range(n_mfcc):
            features.update(_stats(feat[i], f'{name}_{i}'))

    # --- Spectral features ---
    features.update(_stats(
        librosa.feature.spectral_centroid(y=y, sr=sr)[0], 'spectral_centroid'))
    features.update(_stats(
        librosa.feature.spectral_bandwidth(y=y, sr=sr)[0], 'spectral_bandwidth'))
    features.update(_stats(
        librosa.feature.spectral_flatness(y=y)[0], 'spectral_flatness'))
    features.update(_stats(
        librosa.feature.spectral_rolloff(y=y, sr=sr)[0], 'spectral_rolloff'))

    # Spectral contrast (7 bands)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    for i in range(spectral_contrast.shape[0]):
        features.update(_stats(spectral_contrast[i], f'spectral_contrast_{i}'))

    # --- Zero-crossing rate ---
    features.update(_stats(librosa.feature.zero_crossing_rate(y)[0], 'zcr'))

    # --- RMS energy ---
    rms = librosa.feature.rms(y=y)[0]
    features.update(_stats(rms, 'rms'))

    # Additional energy statistics
    features['rms_range'] = float(np.max(rms) - np.min(rms))
    features['rms_q25'] = float(np.percentile(rms, 25))
    features['rms_q75'] = float(np.percentile(rms, 75))

    # --- Pitch (F0) via PYIN ---
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'), sr=sr
        )

    f0_voiced = f0[voiced_flag] if voiced_flag is not None and np.any(voiced_flag) else np.array([])

    if len(f0_voiced) > 0:
        features['f0_mean'] = float(np.mean(f0_voiced))
        features['f0_std'] = float(np.std(f0_voiced))
        features['f0_min'] = float(np.min(f0_voiced))
        features['f0_max'] = float(np.max(f0_voiced))
        features['f0_range'] = features['f0_max'] - features['f0_min']
        features['f0_median'] = float(np.median(f0_voiced))
        # Jitter approximation: mean absolute difference between consecutive F0 values
        if len(f0_voiced) > 1:
            features['f0_jitter'] = float(np.mean(np.abs(np.diff(f0_voiced))))
        else:
            features['f0_jitter'] = 0.0
    else:
        for key in ['f0_mean', 'f0_std', 'f0_min', 'f0_max', 'f0_range', 'f0_median', 'f0_jitter']:
            features[key] = 0.0

    features['voiced_ratio'] = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0

    # --- Chroma features (capture harmonic/timbral content) ---
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    for i in range(12):
        features.update(_stats(chroma[i], f'chroma_{i}'))

    # --- High-frequency energy ratio ---
    stft = np.abs(librosa.stft(y, n_fft=2048))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    high_band = freqs > 4000
    total_energy = np.sum(stft, axis=0)
    high_energy = np.sum(stft[high_band], axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        hf_ratio = np.where(total_energy > 0, high_energy / total_energy, 0)
    features.update(_stats(hf_ratio, 'hf_energy_ratio'))

    return features


def _stats(x, name):
    """Compute mean and std for a 1-D array, returning keyed dict entries."""
    return {
        f'{name}_mean': float(np.mean(x)),
        f'{name}_std': float(np.std(x)),
    }


def features_to_array(feature_dicts, feature_order=None):
    """Convert a list of feature dicts to a 2-D numpy array.

    If feature_order is None, it is inferred from the first dict.
    """
    if feature_order is None:
        feature_order = sorted(feature_dicts[0].keys())
    X = np.array([[d.get(k, 0.0) for k in feature_order] for d in feature_dicts])
    return X, feature_order
