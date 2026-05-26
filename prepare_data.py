#!/usr/bin/env python3
"""
Prepare training data for the AI fake voice detector.

Supports several modes:
  1. Download the FoR (Fake or Real) dataset
  2. Generate TTS samples using Google TTS for testing
  3. Organize existing audio files into real/ and fake/ structure

Dataset options:
  - FoR-2seconds: ~800MB, suitable for quick experiments
  - ASVspoof 2019 LA: Standard benchmark (manual download required)
  - WaveFake: State-of-the-art vocoder samples

Usage:
    # Download FoR dataset
    python prepare_data.py --mode download --dataset for --output data/

    # Generate TTS test samples
    python prepare_data.py --mode generate --output data/

    # Organize existing files
    python prepare_data.py --mode organize --real real_speech/ --fake tts_output/ --output data/
"""

import argparse
import os
import sys


def download_for_dataset(output_dir):
    """Download the FoR (Fake or Real) dataset."""
    import subprocess
    import zipfile
    from urllib.request import urlretrieve

    os.makedirs(output_dir, exist_ok=True)

    print("""
    The FoR dataset is available at:
      https://github.com/ReMLabNITK/FoR

    To download manually:
      1. Visit https://github.com/ReMLabNITK/FoR/releases
      2. Download 'for-2seconds.zip' (~800MB) for a quick start

    Or use the direct link:
    """)

    url = 'https://github.com/ReMLabNITK/FoR/releases/download/v1.0/for-2seconds.zip'
    zip_path = os.path.join(output_dir, 'for-2seconds.zip')

    print(f'Attempting download from {url}...')
    try:
        urlretrieve(url, zip_path)
        print('Download complete. Extracting...')
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(output_dir)
        os.remove(zip_path)

        # The FoR dataset has for-2seconds/training/real, for-2seconds/training/fake
        # Create symlinks or move them to data/real and data/fake
        src_dir = os.path.join(output_dir, 'for-2seconds', 'training')
        if os.path.isdir(src_dir):
            for label in ['real', 'fake']:
                src = os.path.join(src_dir, label)
                dst = os.path.join(output_dir, label)
                if os.path.isdir(src) and not os.path.exists(dst):
                    os.symlink(os.path.relpath(src, output_dir), dst)
            print(f'Data organized. Real/Fake samples in {output_dir}/')
        else:
            print(f'Extracted to {output_dir}/for-2seconds/')
            print('Please organize as data/real/ and data/fake/ manually.')
    except Exception as e:
        print(f'Automatic download failed: {e}')
        print('\nPlease download manually from the URL above and extract to:')
        print(f'  {output_dir}/')
        print('\nExpected structure:')
        print(f'  {output_dir}/')
        print(f'  ├── real/    (genuine human speech)')
        print(f'  └── fake/    (AI-generated speech)')


def generate_tts_samples(output_dir):
    """Generate TTS audio samples as 'fake' speech for testing.

    Uses gTTS (Google Text-to-Speech) to generate samples.
    Requires: pip install gtts
    """
    try:
        from gtts import gTTS
    except ImportError:
        print('gTTS not installed. Run: pip install gtts')
        print('\nAlternative: Use edge-tts (free, unlimited):')
        print('  pip install edge-tts')
        print('  edge-tts --text "Hello world" --write-media output.mp3')
        sys.exit(1)

    fake_dir = os.path.join(output_dir, 'fake')
    os.makedirs(fake_dir, exist_ok=True)

    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Speech synthesis technology has advanced rapidly in recent years.",
        "Artificial intelligence can now generate realistic human voices.",
        "The weather forecast predicts rain for the next three days.",
        "Hello, this is a test of the text to speech system.",
        "Machine learning models can learn to imitate any voice.",
        "Please listen carefully as the following options have changed.",
        "Scientists have discovered a new method for voice cloning.",
        "The conference on artificial intelligence will be held next month.",
        "Voice assistants have become an integral part of our daily lives.",
        "The security implications of deepfake audio are concerning.",
        "Researchers are developing better detection methods for synthetic speech.",
        "I'm calling to remind you about your appointment tomorrow morning.",
        "The library will be closed for renovation during the holidays.",
        "Thank you for using our automated voice response system.",
        "Deep neural networks have revolutionized the field of speech processing.",
        "Natural language processing combines linguistics and machine learning.",
        "The authenticity of audio recordings can now be verified using signal analysis.",
        "Modern text to speech systems produce remarkably natural sounding voices.",
        "Cybersecurity experts warn about the rise of voice phishing attacks.",
    ]

    print(f'Generating {len(texts)} TTS samples in {fake_dir}/...')
    for i, text in enumerate(texts):
        out_path = os.path.join(fake_dir, f'tts_{i:03d}.mp3')
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            tts.save(out_path)
            print(f'  [{i+1:2d}/{len(texts)}] {out_path}')
        except Exception as e:
            print(f'  [{i+1:2d}/{len(texts)}] Failed: {e}')

    print(f'\nGenerated {len(texts)} fake speech samples.')
    print(f'Now add real human speech samples to: {output_dir}/real/')
    print(f'\nYou can record your own voice or use any clean speech recordings.')


def organize_data(real_src, fake_src, output_dir):
    """Organize existing audio files into the expected structure."""
    os.makedirs(os.path.join(output_dir, 'real'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'fake'), exist_ok=True)

    # Copy or symlink real files
    real_count = 0
    for root, _, files in os.walk(real_src):
        for f in files:
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a')):
                src = os.path.join(root, f)
                dst = os.path.join(output_dir, 'real', f)
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(src), dst)
                real_count += 1

    # Copy or symlink fake files
    fake_count = 0
    for root, _, files in os.walk(fake_src):
        for f in files:
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a')):
                src = os.path.join(root, f)
                dst = os.path.join(output_dir, 'fake', f)
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(src), dst)
                fake_count += 1

    print(f'Organized {real_count} real + {fake_count} fake samples in {output_dir}/')


def main():
    parser = argparse.ArgumentParser(description='Prepare data for AI fake voice detector')
    parser.add_argument('--mode', required=True, choices=['download', 'generate', 'organize'],
                        help='Operation mode')
    parser.add_argument('--dataset', default='for', choices=['for', 'asvspoof'],
                        help='Dataset to download (for download mode)')
    parser.add_argument('--real', help='Source directory of real speech (for organize mode)')
    parser.add_argument('--fake', help='Source directory of fake speech (for organize mode)')
    parser.add_argument('--output', default='data', help='Output directory')

    args = parser.parse_args()

    if args.mode == 'download':
        if args.dataset == 'for':
            download_for_dataset(args.output)
        else:
            print('ASVspoof requires manual download from https://datashare.ed.ac.uk/handle/10283/3336')
            print('Please download and organize manually.')
    elif args.mode == 'generate':
        generate_tts_samples(args.output)
    elif args.mode == 'organize':
        if not args.real or not args.fake:
            parser.error('--real and --fake are required for organize mode')
        organize_data(args.real, args.fake, args.output)


if __name__ == '__main__':
    main()
