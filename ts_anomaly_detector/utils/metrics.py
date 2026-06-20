import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional


class EvaluationMetrics:
    @staticmethod
    def precision_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 10) -> float:
        if len(y_true) != len(y_scores):
            raise ValueError("y_true and y_scores must have the same length")

        if k <= 0 or k > len(y_true):
            k = len(y_true)

        top_k_indices = np.argsort(y_scores)[-k:][::-1]
        relevant = np.sum(y_true[top_k_indices] == 1)
        return relevant / k if k > 0 else 0.0

    @staticmethod
    def recall_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 10) -> float:
        if len(y_true) != len(y_scores):
            raise ValueError("y_true and y_scores must have the same length")

        total_anomalies = np.sum(y_true == 1)
        if total_anomalies == 0:
            return 0.0

        if k <= 0 or k > len(y_true):
            k = len(y_true)

        top_k_indices = np.argsort(y_scores)[-k:][::-1]
        relevant = np.sum(y_true[top_k_indices] == 1)
        return relevant / total_anomalies

    @staticmethod
    def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length")

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def compute_all_metrics(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        y_pred: Optional[np.ndarray] = None,
        k_list: List[int] = None,
    ) -> Dict[str, float]:
        if k_list is None:
            k_list = [5, 10, 20]

        metrics = {}

        for k in k_list:
            metrics[f"precision@{k}"] = EvaluationMetrics.precision_at_k(y_true, y_scores, k)
            metrics[f"recall@{k}"] = EvaluationMetrics.recall_at_k(y_true, y_scores, k)

        if y_pred is not None:
            metrics["f1_score"] = EvaluationMetrics.f1_score(y_true, y_pred)

        return metrics

    @staticmethod
    def anomaly_summary(
        df: pd.DataFrame,
        anomaly_mask: pd.DataFrame,
        anomaly_scores: pd.DataFrame,
    ) -> List[Dict]:
        results = []
        for col in df.columns:
            if col not in anomaly_mask.columns:
                continue

            mask = anomaly_mask[col].values
            scores = anomaly_scores[col].values if col in anomaly_scores.columns else np.zeros(len(mask))

            anomaly_count = np.sum(mask)
            if anomaly_count == 0:
                continue

            anomaly_indices = np.where(mask)[0]
            segments = []
            if len(anomaly_indices) > 0:
                start_idx = anomaly_indices[0]
                prev_idx = anomaly_indices[0]

                for idx in anomaly_indices[1:]:
                    if idx - prev_idx > 1:
                        segments.append((start_idx, prev_idx))
                        start_idx = idx
                    prev_idx = idx
                segments.append((start_idx, prev_idx))

            for start, end in segments:
                results.append({
                    "metric": col,
                    "start_time": df.index[start],
                    "end_time": df.index[end],
                    "duration": (df.index[end] - df.index[start]).total_seconds(),
                    "max_score": float(np.max(scores[start:end + 1])),
                    "mean_score": float(np.mean(scores[start:end + 1])),
                    "anomaly_count": int(end - start + 1),
                })

        results.sort(key=lambda x: x["max_score"], reverse=True)
        return results
