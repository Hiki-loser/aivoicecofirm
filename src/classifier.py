"""
Classical ML classifiers for AI fake voice detection.

Provides SVM (RBF kernel), Random Forest, and Logistic Regression classifiers
with cross-validation, feature scaling, and model persistence.
"""

import os
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib


CLASSIFIERS = {
    'svm': lambda: SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
    'rf': lambda: RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    'lr': lambda: LogisticRegression(
        C=1.0, max_iter=2000, random_state=42
    ),
}


def create_classifier(method='svm'):
    """Create a classifier instance by name ('svm', 'rf', or 'lr')."""
    if method not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier '{method}'. Choose from {list(CLASSIFIERS.keys())}.")
    return CLASSIFIERS[method]()


def train_classifier(X, y, method='svm', cv_folds=5, verbose=True):
    """Train a classifier with feature scaling and cross-validation.

    Args:
        X: Feature matrix (n_samples, n_features).
        y: Labels (0 = real, 1 = fake).
        method: Classifier name ('svm', 'rf', 'lr').
        cv_folds: Number of cross-validation folds.
        verbose: Print progress.

    Returns:
        (classifier, scaler, cv_results_dict)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = create_classifier(method)

    # Cross-validation
    cv = StratifiedKFold(n_splits=min(cv_folds, min(np.bincount(y))), shuffle=True, random_state=42)
    cv_results = cross_validate(
        clf, X_scaled, y, cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
        return_train_score=True, n_jobs=-1
    )

    if verbose:
        print(f'\n{"="*50}')
        print(f'  Cross-validation results ({method.upper()}, {cv_folds}-fold)')
        print(f'{"="*50}')
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            scores = cv_results[f'test_{metric}']
            print(f'  {metric:>12s}: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})')

    # Train on full data
    clf.fit(X_scaled, y)

    return clf, scaler


def evaluate_classifier(clf, scaler, X, y, verbose=True):
    """Evaluate a trained classifier on a held-out test set."""
    X_scaled = scaler.transform(X)
    y_pred = clf.predict(X_scaled)
    y_proba = clf.predict_proba(X_scaled)[:, 1]

    if verbose:
        print(f'\n{"="*50}')
        print('  Test set evaluation')
        print(f'{"="*50}')
        print(classification_report(y, y_pred, target_names=['Real', 'Fake']))
        print('  Confusion Matrix:')
        print(confusion_matrix(y, y_pred))
        print(f'  ROC AUC: {roc_auc_score(y, y_proba):.4f}')

    return {
        'accuracy': float(np.mean(y_pred == y)),
        'roc_auc': float(roc_auc_score(y, y_proba)),
        'predictions': y_pred,
        'probabilities': y_proba,
    }


def save_model(clf, scaler, feature_names, path):
    """Persist classifier, scaler, and metadata to disk."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    joblib.dump({
        'classifier': clf,
        'scaler': scaler,
        'feature_names': feature_names,
    }, path)


def load_model(path):
    """Load a persisted model. Returns (classifier, scaler, feature_names)."""
    data = joblib.load(path)
    return data['classifier'], data['scaler'], data['feature_names']
