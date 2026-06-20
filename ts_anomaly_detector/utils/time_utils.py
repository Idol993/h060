import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import Union, Optional


class TimeUtils:
    @staticmethod
    def parse_timestamp(ts: Union[str, int, float, datetime], fmt: Optional[str] = None) -> datetime:
        if isinstance(ts, datetime):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            return ts

        if isinstance(ts, (int, float)):
            if ts > 1e12:
                ts = ts / 1000.0
            return datetime.fromtimestamp(ts, tz=timezone.utc)

        if isinstance(ts, str):
            if fmt:
                dt = datetime.strptime(ts, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt

            try:
                ts_num = float(ts)
                return TimeUtils.parse_timestamp(ts_num)
            except (ValueError, TypeError):
                pass

            for try_fmt in [
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%dT%H:%M:%S%z",
                "%Y-%m-%d %H:%M:%S%z",
                "%Y/%m/%d %H:%M:%S",
                "%Y-%m-%d",
                "%Y/%m/%d",
            ]:
                try:
                    dt = datetime.strptime(ts, try_fmt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt
                except ValueError:
                    continue

            try:
                dt = pd.to_datetime(ts)
                if dt.tzinfo is None:
                    dt = dt.tz_localize("UTC")
                return dt.to_pydatetime()
            except Exception:
                pass

            raise ValueError(f"Cannot parse timestamp: {ts}")

    @staticmethod
    def resample(df: pd.DataFrame, freq: str = "1min", method: str = "mean") -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame index must be DatetimeIndex")

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        resampled = df[numeric_cols].resample(freq)

        if method == "mean":
            result = resampled.mean()
        elif method == "sum":
            result = resampled.sum()
        elif method == "max":
            result = resampled.max()
        elif method == "min":
            result = resampled.min()
        elif method == "ffill":
            result = resampled.ffill()
        else:
            result = resampled.mean()

        result = result.interpolate(method="linear", limit_direction="both")
        return result

    @staticmethod
    def convert_timezone(df: pd.DataFrame, tz: str = "Asia/Shanghai") -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame index must be DatetimeIndex")

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        return df.tz_convert(tz)

    @staticmethod
    def detect_time_column(df: pd.DataFrame) -> Optional[str]:
        for col in df.columns:
            if col.lower() in ["timestamp", "time", "datetime", "date", "ts"]:
                return col

            if df[col].dtype == "object":
                sample = df[col].dropna().head(5)
                if len(sample) == 0:
                    continue
                try:
                    pd.to_datetime(sample)
                    return col
                except Exception:
                    continue

            if np.issubdtype(df[col].dtype, np.number):
                sample = df[col].dropna().head(5)
                if len(sample) == 0:
                    continue
                sample_vals = sample.values
                if all(v > 1e9 and v < 2e10 for v in sample_vals):
                    return col
                if all(v > 1e12 and v < 2e13 for v in sample_vals):
                    return col

        return None

    @staticmethod
    def format_timestamp(ts: Union[datetime, pd.Timestamp], fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts.tzinfo is not None:
            ts = ts.astimezone()
        return ts.strftime(fmt)
