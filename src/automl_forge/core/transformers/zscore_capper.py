"""z-score outlier capping: values are clipped to mean ± k·std learned on the training data."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class ZScoreCapper(BaseEstimator, TransformerMixin):
    """Caps, never removes (ADR-017). Constant columns are left alone."""

    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        X = np.asarray(X, dtype="float64")
        mean, std = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        live = std > 0
        self.lower_ = np.where(live, mean - self.threshold * std, -np.inf)
        self.upper_ = np.where(live, mean + self.threshold * std, np.inf)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):  # type: ignore[no-untyped-def]
        check_is_fitted(self, "lower_")
        return np.clip(np.asarray(X, dtype="float64"), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):  # type: ignore[no-untyped-def]
        return np.asarray(input_features, dtype=object)
