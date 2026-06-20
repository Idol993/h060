import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List
from ..utils.time_utils import TimeUtils


class CSVLoader:
    def __init__(
        self,
        time_column: Optional[str] = None,
        time_format: Optional[str] = None,
        value_columns: Optional[List[str]] = None,
    ):
        self.time_column = time_column
        self.time_format = time_format
        self.value_columns = value_columns

    def load(self, file_path: Union[str, Path]) -> pd.DataFrame:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError("CSV file is empty")

        time_col = self.time_column or TimeUtils.detect_time_column(df)
        if time_col is None:
            raise ValueError("Could not detect time column. Please specify time_column.")

        if time_col not in df.columns:
            raise ValueError(f"Time column '{time_col}' not found in CSV")

        parsed_times = []
        for val in df[time_col]:
            try:
                parsed_times.append(TimeUtils.parse_timestamp(val, fmt=self.time_format))
            except ValueError:
                parsed_times.append(pd.NaT)

        df[time_col] = pd.to_datetime(parsed_times, utc=True)
        df = df.dropna(subset=[time_col])
        df = df.set_index(time_col)
        df = df.sort_index()

        if self.value_columns:
            missing = [col for col in self.value_columns if col not in df.columns]
            if missing:
                raise ValueError(f"Value columns not found: {missing}")
            df = df[self.value_columns]

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns found in CSV")

        df = df[numeric_cols]

        return df
