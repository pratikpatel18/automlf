"""IQR outlier capping: clip to [Q1 - k*IQR, Q3 + k*IQR] with bounds learned on training data."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class Winsorizer(BaseEstimator, TransformerMixin):
    """Caps, never removes (ADR-017). Columns with IQR = 0 are left alone (e.g. 0/1 flags)."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        X = np.asarray(X, dtype="float64")
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        live = iqr > 0
        self.lower_ = np.where(live, q1 - self.factor * iqr, -np.inf)
        self.upper_ = np.where(live, q3 + self.factor * iqr, np.inf)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):  # type: ignore[no-untyped-def]
        check_is_fitted(self, "lower_")
        return np.clip(np.asarray(X, dtype="float64"), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):  # type: ignore[no-untyped-def]
        return np.asarray(input_features, dtype=object)
