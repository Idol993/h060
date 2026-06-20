from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Tuple


class DetectorBase(ABC):
    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self._fitted = False

    @abstractmethod
    def fit(self, data: pd.Series) -> "DetectorBase":
        pass

    @abstractmethod
    def predict(self, data: pd.Series) -> np.ndarray:
        pass

    @abstractmethod
    def decision_function(self, data: pd.Series) -> np.ndarray:
        pass

    def fit_predict(self, data: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        self.fit(data)
        scores = self.decision_function(data)
        labels = self.predict(data)
        return labels, scores

    def _validate_input(self, data: pd.Series) -> np.ndarray:
        if isinstance(data, pd.Series):
            values = data.values
        elif isinstance(data, np.ndarray):
            values = data
        else:
            values = np.array(data)

        if values.ndim == 1:
            values = values.reshape(-1, 1)

        return values.astype(float)

    def _compute_threshold(self, scores: np.ndarray) -> float:
        if self.contamination <= 0 or self.contamination >= 1:
            raise ValueError("contamination must be between 0 and 1")

        threshold_idx = int(len(scores) * (1 - self.contamination))
        sorted_scores = np.sort(scores)
        if threshold_idx >= len(sorted_scores):
            threshold_idx = len(sorted_scores) - 1
        return sorted_scores[threshold_idx]

    @property
    def is_fitted(self) -> bool:
        return self._fitted
