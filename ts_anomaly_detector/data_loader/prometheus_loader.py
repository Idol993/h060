import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Union
from datetime import datetime, timedelta
import requests
from ..utils.time_utils import TimeUtils


class PrometheusLoader:
    def __init__(
        self,
        base_url: str = "http://localhost:9090",
        timeout: int = 30,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _query_range(
        self,
        query: str,
        start: Union[datetime, str, int],
        end: Union[datetime, str, int],
        step: str = "1m",
    ) -> List[Dict]:
        start_ts = TimeUtils.parse_timestamp(start).timestamp()
        end_ts = TimeUtils.parse_timestamp(end).timestamp()

        url = f"{self.base_url}/api/v1/query_range"
        params = {
            "query": query,
            "start": start_ts,
            "end": end_ts,
            "step": step,
        }

        try:
            response = requests.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            raise RuntimeError(f"Prometheus query failed: {e}")

        if data.get("status") != "success":
            raise RuntimeError(f"Prometheus returned error: {data.get('error', 'unknown error')}")

        return data.get("data", {}).get("result", [])

    def load(
        self,
        queries: Dict[str, str],
        start: Union[datetime, str, int],
        end: Union[datetime, str, int],
        step: str = "1m",
    ) -> pd.DataFrame:
        if not queries:
            raise ValueError("No queries provided")

        all_series = {}

        for metric_name, query in queries.items():
            results = self._query_range(query, start, end, step)

            if not results:
                all_series[metric_name] = pd.Series(dtype=float)
                continue

            if len(results) == 1:
                values = results[0]["values"]
            else:
                values = []
                for r in results:
                    values.extend(r["values"])
                values.sort(key=lambda x: x[0])

            if not values:
                all_series[metric_name] = pd.Series(dtype=float)
                continue

            timestamps = [datetime.fromtimestamp(v[0], tz=__import__("datetime").timezone.utc) for v in values]
            values_list = [float(v[1]) for v in values]

            series = pd.Series(values_list, index=pd.DatetimeIndex(timestamps, tz="UTC"))
            series = series[~series.index.duplicated(keep="last")]
            series = series.sort_index()

            all_series[metric_name] = series

        df = pd.DataFrame(all_series)
        df = df.sort_index()

        return df

    @staticmethod
    def step_to_seconds(step: str) -> int:
        step = step.lower()
        if step.endswith("s"):
            return int(step[:-1])
        elif step.endswith("m"):
            return int(step[:-1]) * 60
        elif step.endswith("h"):
            return int(step[:-1]) * 3600
        elif step.endswith("d"):
            return int(step[:-1]) * 86400
        else:
            return int(step)
