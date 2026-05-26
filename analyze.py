#!/usr/bin/env python3
"""
Analyze and visualize differences between real and AI-generated speech.

Produces comprehensive comparison plots covering time-domain waveform,
spectrum, Mel spectrogram, MFCC, fundamental frequency, and energy distribution.

Usage:
    python analyze.py --real real_sample.wav --fake fake_sample.wav
    python analyze.py --real-dir data/real --fake-dir data/fake --output analysis/
"""

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def analyze_pair(real_path, fake_path, output_dir='.'):
    """Generate detailed comparison plots for a pair of audio files."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    real_y, sr = librosa.load(real_path, sr=16000, mono=True)
    fake_y, _ = librosa.load(fake_path, sr=16000, mono=True)

    real_y, _ = librosa.effects.trim(real_y, top_db=20)
    fake_y, _ = librosa.effects.trim(fake_y, top_db=20)

    min_len = min(len(real_y), len(fake_y), sr * 8)
    real_y, fake_y = real_y[:min_len], fake_y[:min_len]
    times = np.arange(min_len) / sr

    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    fig.suptitle('Real vs AI-Generated Speech Analysis', fontsize=14, fontweight='bold')

    # Row 1: Waveform
    for ax, y, title in [(axes[0, 0], real_y, 'Real - Waveform'),
                           (axes[0, 1], fake_y, 'Fake - Waveform')]:
        ax.plot(times, y, linewidth=0.4, color='steelblue')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_xlim(0, times[-1])

    # Waveform zoom (0.5s segment)
    zoom_start = int(sr * 1.0)
    zoom_len = min(int(sr * 0.5), min_len - zoom_start)
    zoom_times = np.arange(zoom_len) / sr
    ax = axes[0, 2]
    ax.plot(zoom_times, real_y[zoom_start:zoom_start + zoom_len],
            linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(zoom_times, fake_y[zoom_start:zoom_start + zoom_len],
            linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('Waveform Zoom (0.5s)', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.legend(fontsize=8)

    # Row 2: Mel Spectrogram
    for ax, y, title in [(axes[1, 0], real_y, 'Real - Mel Spectrogram'),
                           (axes[1, 1], fake_y, 'Fake - Mel Spectrogram')]:
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel',
                                  ax=ax, hop_length=256, cmap='magma')
        ax.set_title(title, fontsize=11)

    # Mel spectrogram difference
    ax = axes[1, 2]
    real_mel = librosa.feature.melspectrogram(y=real_y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
    fake_mel = librosa.feature.melspectrogram(y=fake_y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
    diff_db = librosa.power_to_db(real_mel, ref=np.max) - librosa.power_to_db(fake_mel, ref=np.max)
    img = librosa.display.specshow(diff_db, sr=sr, x_axis='time', y_axis='mel',
                                    ax=ax, hop_length=256, cmap='RdBu_r')
    ax.set_title('Mel Spectrogram Difference (Real - Fake)', fontsize=11)
    plt.colorbar(img, ax=ax, format='%+2.0f dB')

    # Row 3: MFCC and F0
    for ax, y, title in [(axes[2, 0], real_y, 'Real - MFCC'),
                           (axes[2, 1], fake_y, 'Fake - MFCC')]:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=2048, hop_length=256)
        librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=ax, hop_length=256, cmap='coolwarm')
        ax.set_title(title, fontsize=11)

    # F0 comparison
    ax = axes[2, 2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f0_real, _, _ = librosa.pyin(real_y, fmin=50, fmax=500, sr=sr)
        f0_fake, _, _ = librosa.pyin(fake_y, fmin=50, fmax=500, sr=sr)
    f0_times_real = librosa.times_like(f0_real, sr=sr)
    f0_times_fake = librosa.times_like(f0_fake, sr=sr)
    ax.plot(f0_times_real, f0_real, linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(f0_times_fake, f0_fake, linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('F0 (Pitch) Contour', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.legend(fontsize=8)

    # Row 4: Spectral features
    ax = axes[3, 0]
    real_cent = librosa.feature.spectral_centroid(y=real_y, sr=sr, n_fft=2048, hop_length=256)[0]
    fake_cent = librosa.feature.spectral_centroid(y=fake_y, sr=sr, n_fft=2048, hop_length=256)[0]
    cent_times = librosa.times_like(real_cent, sr=sr, hop_length=256)
    ax.plot(cent_times, real_cent / 1000, linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(cent_times[:len(fake_cent)], fake_cent / 1000, linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('Spectral Centroid', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('kHz')
    ax.legend(fontsize=8)

    # RMS Energy distribution
    ax = axes[3, 1]
    real_rms = librosa.feature.rms(y=real_y, hop_length=256)[0]
    fake_rms = librosa.feature.rms(y=fake_y, hop_length=256)[0]
    ax.hist(real_rms, bins=50, alpha=0.6, label='Real', density=True, color='steelblue')
    ax.hist(fake_rms, bins=50, alpha=0.6, label='Fake', density=True, color='coral')
    ax.set_title('RMS Energy Distribution', fontsize=11)
    ax.set_xlabel('RMS')
    ax.legend(fontsize=8)

    # Spectral flatness
    ax = axes[3, 2]
    real_flat = librosa.feature.spectral_flatness(y=real_y, n_fft=2048, hop_length=256)[0]
    fake_flat = librosa.feature.spectral_flatness(y=fake_y, n_fft=2048, hop_length=256)[0]
    flat_times = librosa.times_like(real_flat, sr=sr, hop_length=256)
    ax.plot(flat_times, real_flat, linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(flat_times[:len(fake_flat)], fake_flat, linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('Spectral Flatness (Wiener Entropy)', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'analysis.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Analysis saved to: {out_path}')
    return out_path


def main():
    parser = argparse.ArgumentParser(description='Analyze real vs AI-generated speech')
    parser.add_argument('--real', help='Real human speech audio file')
    parser.add_argument('--fake', help='AI-generated speech audio file')
    parser.add_argument('--output', default='analysis_output', help='Output directory')
    args = parser.parse_args()

    if args.real and args.fake:
        analyze_pair(args.real, args.fake, args.output)
    else:
        parser.print_help()
        print('\nProvide both --real and --fake for audio pair analysis.')


if __name__ == '__main__':
    main()
