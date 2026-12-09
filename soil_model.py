import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from config import SOIL_FEATURES, SOIL_LABEL, SEED

class ARCMVSVM(BaseEstimator, ClassifierMixin):
    """
    Three-view ARC-MVSVM implementation:
      View 1: normalized original 12 attributes.
      View 2: Gaussian-perturbed normalized attributes (SD=0.02).
      View 3: pairwise nonlinear tanh interactions, preserving 12 inputs.
    Three independent RBF-SVMs are fused using validation accuracy and
    inter-view prediction consistency (eta=0.5, tau=0.1).
    """
    def __init__(self, C=10.0, gamma="scale", noise_sd=0.02,
                 eta=0.5, tau=0.1, random_state=SEED):
        self.C=C; self.gamma=gamma; self.noise_sd=noise_sd
        self.eta=eta; self.tau=tau; self.random_state=random_state

    def _views(self, X, training=False):
        X = np.asarray(X, dtype=float)
        view1 = X.copy()
        if training:
            rng = np.random.default_rng(self.random_state)
            noise = rng.normal(0, self.noise_sd, size=X.shape)
        else:
            # Fixed deterministic perturbation for reproducible inference.
            rng = np.random.default_rng(self.random_state)
            noise = rng.normal(0, self.noise_sd, size=X.shape)
        view2 = X + noise
        # Pair each feature with its cyclic neighbour, then apply tanh.
        view3 = np.tanh(X + np.roll(X, shift=1, axis=1) +
                        0.1 * X * np.roll(X, shift=1, axis=1))
        return [view1, view2, view3]

    def fit(self, X, y):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=int)
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=0.20, random_state=self.random_state,
            stratify=y
        )
        # Fit preprocessing on training subset only.
        self.imputer_ = SimpleImputer(strategy="median")
        X_fit = self.imputer_.fit_transform(X_fit)
        X_val = self.imputer_.transform(X_val)
        self.scaler_ = RobustScaler(quantile_range=(25, 75))
        X_fit = self.scaler_.fit_transform(X_fit)
        X_val = self.scaler_.transform(X_val)
        fit_views = self._views(X_fit, training=True)
        val_views = self._views(X_val, training=False)
        self.models_ = []
        val_predictions = []
        val_accuracies = []
        for a, b in zip(fit_views, val_views):
            model = SVC(C=self.C, kernel="rbf", gamma=self.gamma,
                        probability=True, random_state=self.random_state)
            model.fit(a, y_fit)
            pred = model.predict(b)
            self.models_.append(model)
            val_predictions.append(pred)
            val_accuracies.append(accuracy_score(y_val, pred))
        preds = np.column_stack(val_predictions)
        consistency = []
        for v in range(3):
            consistency.append(np.mean([
                preds[:, v] == preds[:, r] for r in range(3) if r != v
            ]))
        self.validation_accuracy_ = np.asarray(val_accuracies)
        self.consistency_ = np.asarray(consistency)
        reliability = self.eta*self.validation_accuracy_ + (1-self.eta)*self.consistency_
        logits = (reliability - reliability.max()) / self.tau
        weights = np.exp(logits); self.weights_ = weights / weights.sum()

        # Refit each view classifier on the complete supplied training split.
        X_all = self.imputer_.transform(X)
        X_all = self.scaler_.transform(X_all)
        all_views = self._views(X_all, training=True)
        self.models_ = []
        for view in all_views:
            model = SVC(C=self.C, kernel="rbf", gamma=self.gamma,
                        probability=True, random_state=self.random_state)
            model.fit(view, y)
            self.models_.append(model)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        X = self.imputer_.transform(X)
        X = self.scaler_.transform(X)
        probs = []
        for model, view in zip(self.models_, self._views(X)):
            p = model.predict_proba(view)
            # Align columns to [0,1].
            aligned = np.zeros((len(X), 2))
            for j, cls in enumerate(model.classes_):
                aligned[:, int(cls)] = p[:, j]
            probs.append(aligned)
        return np.average(np.stack(probs), axis=0, weights=self.weights_)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

def load_soil(path):
    df = pd.read_csv(path)
    required = SOIL_FEATURES + [SOIL_LABEL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in soil CSV: {missing}")
    X = df[SOIL_FEATURES].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[SOIL_LABEL], errors="coerce")
    if y.isna().any() or not set(y.unique()).issubset({0,1}):
        raise ValueError("Fertility_Label must contain only binary values 0 and 1.")
    return df, X, y.astype(int)
