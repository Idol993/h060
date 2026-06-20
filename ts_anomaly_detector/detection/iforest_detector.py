import pandas as pd
import numpy as np
from .detector_base import DetectorBase

try:
    from pyod.models.iforest import IForest
except ImportError:
    IForest = None


class IForestDetector(DetectorBase):
    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 100,
        max_samples: str = "auto",
        random_state: int = 42,
    ):
        super().__init__(contamination=contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self._model = None

    def fit(self, data: pd.Series) -> "IForestDetector":
        if IForest is None:
            raise ImportError("pyod is not installed. Please install pyod to use IForestDetector.")

        values = self._validate_input(data)

        self._model = IForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.random_state,
        )
        self._model.fit(values)
        self._fitted = True
        return self

    def predict(self, data: pd.Series) -> np.ndarray:
        if not self._fitted or self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        values = self._validate_input(data)
        return self._model.predict(values).astype(int)

    def decision_function(self, data: pd.Series) -> np.ndarray:
        if not self._fitted or self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        values = self._validate_input(data)
        raw_scores = self._model.decision_function(values)

        min_score = np.min(raw_scores)
        max_score = np.max(raw_scores)
        if max_score - min_score > 0:
            normalized = (raw_scores - min_score) / (max_score - min_score)
        else:
            normalized = np.zeros_like(raw_scores)

        return normalized

    def fit_predict(self, data: pd.Series):
        self.fit(data)
        scores = self.decision_function(data)
        labels = self.predict(data)
        return labels, scores
