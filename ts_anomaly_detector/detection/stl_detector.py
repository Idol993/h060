import pandas as pd
import numpy as np
from scipy import stats
from .detector_base import DetectorBase

try:
    from statsmodels.tsa.seasonal import STL
except ImportError:
    STL = None


class STLDetector(DetectorBase):
    def __init__(
        self,
        contamination: float = 0.05,
        period: int = None,
        seasonal: int = 7,
        robust: bool = True,
        grubbs_alpha: float = 0.05,
    ):
        super().__init__(contamination=contamination)
        self.period = period
        self.seasonal = seasonal
        self.robust = robust
        self.grubbs_alpha = grubbs_alpha
        self._residual_mean = None
        self._residual_std = None

    def fit(self, data: pd.Series) -> "STLDetector":
        if STL is None:
            raise ImportError("statsmodels is not installed. Please install statsmodels to use STLDetector.")

        values = self._validate_input(data).flatten()

        period = self.period or self._estimate_period(data)

        if len(values) < 2 * period:
            period = max(2, len(values) // 4)

        stl = STL(
            values,
            period=period,
            seasonal=self.seasonal,
            robust=self.robust,
        )
        result = stl.fit()
        residuals = result.resid

        self._residual_mean = np.mean(residuals)
        self._residual_std = np.std(residuals, ddof=1)
        if self._residual_std == 0:
            self._residual_std = 1e-10

        self._fitted = True
        self._stl_result = result
        return self

    def predict(self, data: pd.Series) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        scores = self.decision_function(data)
        threshold = self._compute_threshold(scores)
        return (scores > threshold).astype(int)

    def decision_function(self, data: pd.Series) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        values = self._validate_input(data).flatten()

        z_scores = np.abs((values - np.mean(values)) / (np.std(values, ddof=1) or 1e-10))

        return z_scores

    def fit_predict(self, data: pd.Series):
        values = self._validate_input(data).flatten()

        period = self.period or self._estimate_period(data)

        if STL is not None and len(values) >= 2 * max(period, 2):
            try:
                stl = STL(
                    values,
                    period=period,
                    seasonal=self.seasonal,
                    robust=self.robust,
                )
                result = stl.fit()
                residuals = result.resid
            except Exception:
                residuals = values - np.mean(values)
        else:
            residuals = values - np.mean(values)

        self._residual_mean = np.mean(residuals)
        self._residual_std = np.std(residuals, ddof=1) or 1e-10

        scores = np.abs(residuals - self._residual_mean) / self._residual_std

        scores = self._grubbs_test_scores(residuals)

        min_score = np.min(scores)
        max_score = np.max(scores)
        if max_score - min_score > 0:
            scores = (scores - min_score) / (max_score - min_score)
        else:
            scores = np.zeros_like(scores)

        threshold = self._compute_threshold(scores)
        labels = (scores > threshold).astype(int)

        self._fitted = True
        return labels, scores

    def _grubbs_test_scores(self, residuals: np.ndarray) -> np.ndarray:
        n = len(residuals)
        if n < 3:
            return np.abs(residuals - np.mean(residuals)) / (np.std(residuals, ddof=1) or 1e-10)

        mean = np.mean(residuals)
        std = np.std(residuals, ddof=1) or 1e-10

        z_scores = np.abs(residuals - mean) / std
        return z_scores

    def _estimate_period(self, data: pd.Series) -> int:
        if isinstance(data, pd.Series) and isinstance(data.index, pd.DatetimeIndex):
            freq = pd.infer_freq(data.index)
            if freq:
                try:
                    freq_delta = pd.tseries.frequencies.to_offset(freq)
                    day_freq = pd.Timedelta(days=1)
                    period = int(day_freq / pd.Timedelta(freq_delta))
                    if period >= 2:
                        return period
                except Exception:
                    pass

        return 24 * 60 if len(data) > 24 * 60 else max(2, len(data) // 4)
