#!/usr/bin/env python3
"""Train an AI fake voice detector.

Usage:
    python train.py --data-dir dataset/train --method svm --output model.pkl
    python train.py --data-dir dataset/train --test-dir dataset/test --method all --output models/model.pkl

The data directory must contain:
    data/
    ├── real/    (genuine human speech .wav files)
    └── fake/    (AI-generated speech .wav files)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detector import AIVoiceDetector


def main():
    parser = argparse.ArgumentParser(description='Train AI fake voice detector')
    parser.add_argument('--data-dir', required=True,
                        help='Training directory with real/ and fake/ subdirectories')
    parser.add_argument('--test-dir', default=None,
                        help='Optional test directory with real/ and fake/ subdirectories')
    parser.add_argument('--method', default='svm', choices=['svm', 'rf', 'lr', 'all'],
                        help='Classifier method (default: svm)')
    parser.add_argument('--output', default='model.pkl',
                        help='Output model path (default: model.pkl)')
    parser.add_argument('--cv', type=int, default=5,
                        help='Cross-validation folds (default: 5)')
    args = parser.parse_args()

    methods = ['svm', 'rf', 'lr'] if args.method == 'all' else [args.method]

    best_model = {'method': None, 'accuracy': 0, 'path': None}

    for method in methods:
        print(f'\n{"#"*60}')
        print(f'#  Training with {method.upper()}')
        print(f'{"#"*60}')

        detector = AIVoiceDetector(method=method)
        detector.train(args.data_dir, cv_folds=args.cv)

        if args.method == 'all':
            out_path = args.output.replace('.pkl', f'_{method}.pkl')
        else:
            out_path = args.output

        detector.save(out_path)
        print(f'Model saved to: {out_path}')

        # Evaluate on test set if provided
        if args.test_dir and os.path.isdir(args.test_dir):
            print(f'\n--- Test set evaluation ({method.upper()}) ---')
            metrics = detector.evaluate(args.test_dir)

            if metrics['accuracy'] > best_model['accuracy']:
                best_model = {'method': method, 'accuracy': metrics['accuracy'], 'path': out_path}

    if best_model['method']:
        print(f'\n{"="*60}')
        print(f'Best model: {best_model["method"].upper()} (test accuracy: {best_model["accuracy"]:.4f})')
        print(f'Model path: {best_model["path"]}')


if __name__ == '__main__':
    main()
