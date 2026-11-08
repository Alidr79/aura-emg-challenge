"""Model zoo on the notched feature matrix (exp014/exp016): diverse learners for the ensemble.

All take the same 446 features as the covariance LightGBM: session z-scored hand-crafted
features plus the global and re-centred multi-band tangent features, after the mains notch.
"""
from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _pca_std(k):
    return [StandardScaler(), PCA(k, whiten=True, random_state=0)]


def _et(max_features="sqrt", leaf=3, class_weight="balanced", n_jobs=2, **kw):
    return lambda: ExtraTreesClassifier(1000, max_features=max_features, min_samples_leaf=leaf, class_weight=class_weight,
                                        n_jobs=n_jobs, random_state=0, **kw)


MODELS = {
    # ExtraTrees: random split thresholds -> less fitting of session-specific detail than boosting
    "ET sqrt leaf3": _et("sqrt", 3),
    "ET sqrt leaf1": _et("sqrt", 1),
    "ET sqrt leaf10": _et("sqrt", 10),
    "ET 0.1 leaf3": _et(0.1, 3),
    "ET log2 leaf3": _et("log2", 3),
    "ET sqrt leaf3 bal-sub": _et("sqrt", 3, class_weight="balanced_subsample", bootstrap=True, max_samples=0.5),
    # RBF SVM on whitened PCA components
    "SVM C1 pca64": lambda: make_pipeline(*_pca_std(64), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    "SVM C0.5 pca64": lambda: make_pipeline(*_pca_std(64), SVC(C=0.5, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    "SVM C3 pca64": lambda: make_pipeline(*_pca_std(64), SVC(C=3.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    "SVM C1 pca32": lambda: make_pipeline(*_pca_std(32), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    "SVM C1 pca128": lambda: make_pipeline(*_pca_std(128), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    # kNN: instance memory -> finds similar windows (often of the same person when one is in training)
    "kNN k75 pca32": lambda: make_pipeline(*_pca_std(32), KNeighborsClassifier(75, weights="distance")),
    "kNN k150 pca32": lambda: make_pipeline(*_pca_std(32), KNeighborsClassifier(150, weights="distance")),
    "kNN k75 pca16": lambda: make_pipeline(*_pca_std(16), KNeighborsClassifier(75, weights="distance")),
    "kNN k150 pca16": lambda: make_pipeline(*_pca_std(16), KNeighborsClassifier(150, weights="distance")),
    "kNN k300 pca16": lambda: make_pipeline(*_pca_std(16), KNeighborsClassifier(300, weights="distance")),
    # small MLP
    "MLP 256 a1e-2": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, max_iter=200, early_stopping=True, random_state=0)),
    "MLP 256 a1e-1": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-1, max_iter=200, early_stopping=True, random_state=0)),
    "MLP 512-128 a1e-1": lambda: make_pipeline(StandardScaler(), MLPClassifier((512, 128), alpha=1e-1, max_iter=200, early_stopping=True, random_state=0)),
    "MLP 256 a1 ": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1.0, max_iter=300, early_stopping=True, random_state=0)),
}
