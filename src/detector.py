"""
High-level API for AI fake voice detection.
"""

import os
import numpy as np
from .features import extract_features_from_file, features_to_array
from .classifier import create_classifier, train_classifier, save_model, load_model


class AIVoiceDetector:
    """AI fake voice detector using signal processing features + classical ML.

    Usage:
        detector = AIVoiceDetector(method='svm')
        detector.train('data/')           # data/real/ and data/fake/
        detector.save('model.pkl')
        result = detector.predict('test.wav')
        print(result['label'], result['confidence'])
    """

    def __init__(self, method='svm'):
        self.method = method
        self.clf = None
        self.scaler = None
        self.feature_names = None

    def train(self, data_dir, cv_folds=5, verbose=True):
        """Train from a directory with 'real/' and 'fake/' subdirectories.

        Args:
            data_dir: Path containing real/ and fake/ subdirectories with .wav files.
            cv_folds: Cross-validation folds.
            verbose: Print progress.
        """
        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')

        if not os.path.isdir(real_dir) or not os.path.isdir(fake_dir):
            raise FileNotFoundError(
                f"Expected '{real_dir}' and '{fake_dir}' directories.\n"
                "Organize your data as:\n"
                f"  {data_dir}/\n"
                f"  ├── real/    (genuine human speech)\n"
                f"  └── fake/    (AI-generated speech)"
            )

        real_files = find_audio_files(real_dir)
        fake_files = find_audio_files(fake_dir)

        if not real_files:
            raise ValueError(f"No audio files found in {real_dir}")
        if not fake_files:
            raise ValueError(f"No audio files found in {fake_dir}")

        if verbose:
            print(f'Loading {len(real_files)} real + {len(fake_files)} fake audio files...')

        # Extract features
        features = []
        labels = []

        for label, file_list in [(0, real_files), (1, fake_files)]:
            for i, fpath in enumerate(file_list):
                feats = extract_features_from_file(fpath)
                if feats is not None:
                    features.append(feats)
                    labels.append(label)
                if verbose and (i + 1) % 50 == 0:
                    print(f'  Processed {i + 1}/{len(file_list)} {"real" if label == 0 else "fake"} files...')

        if not features:
            raise RuntimeError('No valid features extracted. Check your audio files.')

        if verbose:
            print(f'Extracted features from {len(features)} files.')

        X, self.feature_names = features_to_array(features)
        y = np.array(labels)

        if verbose:
            n_real = int(np.sum(y == 0))
            n_fake = int(np.sum(y == 1))
            print(f'Feature matrix: {X.shape}, classes: real={n_real}, fake={n_fake}')

        self.clf, self.scaler = train_classifier(
            X, y, method=self.method, cv_folds=cv_folds, verbose=verbose
        )

        return self

    def predict(self, audio_path):
        """Classify a single audio file.

        Returns:
            dict with keys: label ('Real'/'Fake'), confidence (0-1), and raw features.
        """
        if self.clf is None:
            raise RuntimeError('Model not trained or loaded. Call train() or load() first.')

        feats = extract_features_from_file(audio_path)
        if feats is None:
            return {'label': 'Error', 'confidence': 0.0, 'error': 'Could not extract features'}

        X, _ = features_to_array([feats], self.feature_names)
        X_scaled = self.scaler.transform(X)

        proba = self.clf.predict_proba(X_scaled)[0]
        pred = int(self.clf.predict(X_scaled)[0])

        label = 'Fake' if pred == 1 else 'Real'
        confidence = float(proba[pred])

        return {
            'label': label,
            'confidence': round(confidence, 4),
            'real_probability': round(float(proba[0]), 4),
            'fake_probability': round(float(proba[1]), 4),
            'features': feats,
        }

    def predict_batch(self, audio_paths, verbose=True):
        """Classify multiple audio files. Returns a list of result dicts."""
        results = []
        for path in audio_paths:
            result = self.predict(path)
            result['file'] = path
            results.append(result)
            if verbose:
                print(f'  {os.path.basename(path):40s} -> {result["label"]:5s} '
                      f'(confidence: {result["confidence"]:.4f})')
        return results

    def evaluate(self, data_dir, verbose=True):
        """Evaluate on a held-out test set.

        Returns a dict with accuracy, precision, recall, f1, roc_auc, confusion matrix.
        """
        from .classifier import evaluate_classifier
        import numpy as np

        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')

        real_files = find_audio_files(real_dir)
        fake_files = find_audio_files(fake_dir)

        features = []
        labels = []

        for label, file_list in [(0, real_files), (1, fake_files)]:
            for fpath in file_list:
                feats = extract_features_from_file(fpath)
                if feats is not None:
                    features.append(feats)
                    labels.append(label)

        X, _ = features_to_array(features, self.feature_names)
        y = np.array(labels)

        return evaluate_classifier(self.clf, self.scaler, X, y, verbose=verbose)

    def save(self, path):
        """Save the trained model to disk."""
        if self.clf is None:
            raise RuntimeError('No trained model to save.')
        save_model(self.clf, self.scaler, self.feature_names, path)

    def load(self, path):
        """Load a trained model from disk."""
        self.clf, self.scaler, self.feature_names = load_model(path)
        return self


def find_audio_files(directory):
    """Recursively find audio files in a directory."""
    exts = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
    files = []
    for root, _, fnames in os.walk(directory):
        for fname in sorted(fnames):
            if os.path.splitext(fname)[1].lower() in exts:
                files.append(os.path.join(root, fname))
    return files
