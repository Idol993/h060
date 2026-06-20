import pandas as pd
import numpy as np
from typing import Optional, Union
from ..utils.time_utils import TimeUtils


class Preprocessor:
    def __init__(
        self,
        freq: str = "1min",
        interpolate_method: str = "linear",
        outlier_method: str = "3sigma",
        outlier_sigma: float = 3.0,
    ):
        self.freq = freq
        self.interpolate_method = interpolate_method
        self.outlier_method = outlier_method
        self.outlier_sigma = outlier_sigma

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame index must be DatetimeIndex")

        df = df.copy()

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        df = self._resample(df)
        df = self._interpolate_missing(df)
        df = self._handle_outliers(df)

        return df

    def _resample(self, df: pd.DataFrame) -> pd.DataFrame:
        return TimeUtils.resample(df, freq=self.freq, method="mean")

    def _interpolate_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.interpolate(method=self.interpolate_method, limit_direction="both")

        for col in df.columns:
            if df[col].isna().all():
                df[col] = df[col].fillna(0)

        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.outlier_method == "3sigma":
            return self._three_sigma_clip(df)
        elif self.outlier_method == "none":
            return df
        else:
            return self._three_sigma_clip(df)

    def _three_sigma_clip(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()

        for col in result.columns:
            series = result[col]
            if series.isna().all():
                continue

            mean = series.mean()
            std = series.std()

            if std == 0 or np.isnan(std):
                continue

            lower = mean - self.outlier_sigma * std
            upper = mean + self.outlier_sigma * std

            result[col] = series.clip(lower=lower, upper=upper)

        return result

    def summary(self, df: pd.DataFrame) -> dict:
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "start_time": str(df.index.min()) if len(df) > 0 else None,
            "end_time": str(df.index.max()) if len(df) > 0 else None,
            "frequency": pd.infer_freq(df.index) if len(df) > 1 else None,
            "missing_values": df.isna().sum().to_dict(),
            "column_names": list(df.columns),
        }
