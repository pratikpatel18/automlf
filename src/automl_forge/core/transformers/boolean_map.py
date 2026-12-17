"""Boolean-like columns (yes/no, true/false, 0/1, y/n, t/f) -> 0.0 / 1.0. Anything else -> NaN."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

_TRUE = {"true", "yes", "y", "t", "1", "1.0"}
_FALSE = {"false", "no", "n", "f", "0", "0.0"}


def _to_float(v: object) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower()
    return 1.0 if s in _TRUE else 0.0 if s in _FALSE else np.nan


class BooleanMapper(BaseEstimator, TransformerMixin):
    """Stateless. Unknown values become missing, so a later imputer handles them."""

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):  # type: ignore[no-untyped-def]
        frame = pd.DataFrame(X)
        return frame.apply(lambda c: c.map(_to_float)).to_numpy(dtype="float64")

    def get_feature_names_out(self, input_features=None):  # type: ignore[no-untyped-def]
        return np.asarray(input_features, dtype=object)
