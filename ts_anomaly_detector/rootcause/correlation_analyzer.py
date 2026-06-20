import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional


class CorrelationAnalyzer:
    def __init__(
        self,
        method: str = "pearson",
        max_lag: int = 10,
        min_lag: int = 0,
    ):
        self.method = method
        self.max_lag = max_lag
        self.min_lag = min_lag

    def compute_correlation(
        self,
        series1: pd.Series,
        series2: pd.Series,
        lag: int = 0,
    ) -> float:
        if len(series1) != len(series2):
            raise ValueError("Series must have the same length")

        if lag == 0:
            s1 = series1.values
            s2 = series2.values
        elif lag > 0:
            s1 = series1.values[:-lag]
            s2 = series2.values[lag:]
        else:
            lag = abs(lag)
            s1 = series1.values[lag:]
            s2 = series2.values[:-lag]

        if len(s1) < 3:
            return 0.0

        if self.method == "pearson":
            return self._pearson_corr(s1, s2)
        elif self.method == "spearman":
            return self._spearman_corr(s1, s2)
        else:
            return self._pearson_corr(s1, s2)

    def compute_lag_correlation(
        self,
        series1: pd.Series,
        series2: pd.Series,
    ) -> Tuple[int, float]:
        best_lag = 0
        best_corr = 0.0

        for lag in range(self.min_lag, self.max_lag + 1):
            try:
                corr = self.compute_correlation(series1, series2, lag=lag)
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_lag = lag
            except Exception:
                continue

        for lag in range(-self.max_lag, -self.min_lag + 1):
            try:
                corr = self.compute_correlation(series1, series2, lag=lag)
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_lag = lag
            except Exception:
                continue

        return best_lag, best_corr

    def compute_all_correlations(
        self,
        df: pd.DataFrame,
    ) -> Dict[str, Dict[str, Dict]]:
        results = {}
        columns = df.columns.tolist()

        for i, col1 in enumerate(columns):
            results[col1] = {}
            for j, col2 in enumerate(columns):
                if i == j:
                    continue
                best_lag, best_corr = self.compute_lag_correlation(df[col1], df[col2])
                results[col1][col2] = {
                    "lag": best_lag,
                    "correlation": best_corr,
                    "abs_correlation": abs(best_corr),
                }

        return results

    @staticmethod
    def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        if len(x) < 2:
            return 0.0

        x_mean = np.mean(x)
        y_mean = np.mean(y)
        x_std = np.std(x, ddof=1)
        y_std = np.std(y, ddof=1)

        if x_std == 0 or y_std == 0:
            return 0.0

        covariance = np.mean((x - x_mean) * (y - y_mean))
        corr = covariance / (x_std * y_std)

        return max(-1.0, min(1.0, corr))

    @staticmethod
    def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        x_rank = pd.Series(x).rank().values
        y_rank = pd.Series(y).rank().values

        return CorrelationAnalyzer._pearson_corr(x_rank, y_rank)
