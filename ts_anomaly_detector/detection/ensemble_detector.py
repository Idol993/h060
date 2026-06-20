import pandas as pd
import numpy as np
from typing import List, Optional
from .detector_base import DetectorBase


class EnsembleDetector(DetectorBase):
    def __init__(
        self,
        detectors: Optional[List[DetectorBase]] = None,
        contamination: float = 0.05,
        voting: str = "hard",
        threshold: float = None,
    ):
        super().__init__(contamination=contamination)
        self.detectors = detectors or []
        self.voting = voting
        self.threshold = threshold

    def add_detector(self, detector: DetectorBase) -> "EnsembleDetector":
        self.detectors.append(detector)
        return self

    def fit(self, data: pd.Series) -> "EnsembleDetector":
        if not self.detectors:
            raise ValueError("No detectors added to ensemble")

        for detector in self.detectors:
            detector.fit(data)

        self._fitted = True
        return self

    def predict(self, data: pd.Series) -> np.ndarray:
        if not self.detectors:
            raise ValueError("No detectors added to ensemble")

        all_predictions = []
        for detector in self.detectors:
            preds = detector.predict(data)
            all_predictions.append(preds)

        all_preds = np.array(all_predictions)

        if self.voting == "hard":
            votes = np.sum(all_preds, axis=0)
            threshold = self.threshold or len(self.detectors)
            return (votes >= threshold).astype(int)
        elif self.voting == "soft":
            scores = self.decision_function(data)
            threshold = self._compute_threshold(scores)
            return (scores > threshold).astype(int)
        else:
            votes = np.sum(all_preds, axis=0)
            threshold = self.threshold or len(self.detectors)
            return (votes >= threshold).astype(int)

    def decision_function(self, data: pd.Series) -> np.ndarray:
        if not self.detectors:
            raise ValueError("No detectors added to ensemble")

        all_scores = []
        for detector in self.detectors:
            scores = detector.decision_function(data)
            all_scores.append(scores)

        all_scores_arr = np.array(all_scores)
        avg_scores = np.mean(all_scores_arr, axis=0)

        min_score = np.min(avg_scores)
        max_score = np.max(avg_scores)
        if max_score - min_score > 0:
            normalized = (avg_scores - min_score) / (max_score - min_score)
        else:
            normalized = np.zeros_like(avg_scores)

        return normalized

    def fit_predict(self, data: pd.Series):
        all_labels = []
        all_scores = []

        for detector in self.detectors:
            labels, scores = detector.fit_predict(data)
            all_labels.append(labels)
            all_scores.append(scores)

        all_labels_arr = np.array(all_labels)
        all_scores_arr = np.array(all_scores)

        avg_scores = np.mean(all_scores_arr, axis=0)
        min_score = np.min(avg_scores)
        max_score = np.max(avg_scores)
        if max_score - min_score > 0:
            scores = (avg_scores - min_score) / (max_score - min_score)
        else:
            scores = np.zeros_like(avg_scores)

        if self.voting == "hard":
            votes = np.sum(all_labels_arr, axis=0)
            threshold = self.threshold or len(self.detectors)
            labels = (votes >= threshold).astype(int)
        else:
            threshold_score = self._compute_threshold(scores)
            labels = (scores > threshold_score).astype(int)

        self._fitted = True
        return labels, scores
