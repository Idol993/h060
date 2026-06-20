import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import timedelta
from .dependency_graph import DependencyGraph
from .correlation_analyzer import CorrelationAnalyzer


class RootCauseLocator:
    def __init__(
        self,
        df: pd.DataFrame,
        anomaly_mask: pd.DataFrame,
        anomaly_scores: pd.DataFrame,
        correlation_method: str = "pearson",
        max_lag: int = 10,
        correlation_threshold: float = 0.7,
        expand_window_minutes: int = 30,
        top_k: int = 5,
    ):
        self.df = df
        self.anomaly_mask = anomaly_mask
        self.anomaly_scores = anomaly_scores
        self.correlation_method = correlation_method
        self.max_lag = max_lag
        self.correlation_threshold = correlation_threshold
        self.expand_window_minutes = expand_window_minutes
        self.top_k = top_k

    def locate(self, anomaly_segments: List[Dict]) -> List[Dict]:
        results = []

        for segment in anomaly_segments:
            metric = segment["metric"]
            start_time = segment["start_time"]
            end_time = segment["end_time"]

            root_causes = self._locate_single_segment(metric, start_time, end_time)
            segment_result = {
                **segment,
                "root_causes": root_causes,
            }
            results.append(segment_result)

        return results

    def _locate_single_segment(
        self,
        target_metric: str,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp,
    ) -> List[Dict]:
        expanded_start = start_time - timedelta(minutes=self.expand_window_minutes)
        expanded_end = end_time + timedelta(minutes=self.expand_window_minutes)

        mask = (self.df.index >= expanded_start) & (self.df.index <= expanded_end)
        window_df = self.df[mask]

        if len(window_df) < 10:
            return [{"metric": target_metric, "score": 1.0, "evidence": "Insufficient data for correlation analysis"}]

        dep_graph = DependencyGraph(
            correlation_threshold=self.correlation_threshold,
        )
        dep_graph.build_from_dataframe(
            window_df,
            max_lag=self.max_lag,
            method=self.correlation_method,
        )

        if target_metric not in dep_graph.graph.nodes():
            return [{"metric": target_metric, "score": 1.0, "evidence": "No correlated metrics found"}]

        anomaly_score_map = {}
        for col in self.anomaly_scores.columns:
            if col in window_df.index:
                pass
            col_scores = self.anomaly_scores[col].reindex(window_df.index).fillna(0)
            anomaly_score_map[col] = float(col_scores.max()) if len(col_scores) > 0 else 0.0

        pagerank = dep_graph.compute_pagerank(
            personalization=anomaly_score_map if anomaly_score_map else None
        )

        upstream_nodes = self._get_all_upstream(dep_graph, target_metric)

        root_candidates = []
        for node in upstream_nodes:
            if node == target_metric:
                continue

            first_anomaly_time = self._find_first_anomaly_time(node, expanded_start, end_time)
            target_first_time = self._find_first_anomaly_time(target_metric, expanded_start, end_time)

            score = pagerank.get(node, 0.0)

            if first_anomaly_time is not None and target_first_time is not None:
                time_diff = (target_first_time - first_anomaly_time).total_seconds()
                if time_diff > 0:
                    score += min(time_diff / 3600.0, 1.0) * 0.3

            corr = self._get_correlation(dep_graph, node, target_metric)
            score += abs(corr) * 0.2

            evidence = []
            if first_anomaly_time is not None:
                evidence.append(f"First anomaly at {first_anomaly_time}")
            if abs(corr) > 0:
                evidence.append(f"Correlation with {target_metric}: {corr:.3f}")
            evidence.append(f"PageRank score: {pagerank.get(node, 0.0):.4f}")

            root_candidates.append({
                "metric": node,
                "score": float(score),
                "evidence": "; ".join(evidence),
                "first_anomaly_time": first_anomaly_time,
                "correlation": corr,
                "pagerank": pagerank.get(node, 0.0),
            })

        root_candidates.sort(key=lambda x: x["score"], reverse=True)

        if not root_candidates:
            first_anomaly = self._find_first_anomaly_time(target_metric, expanded_start, end_time)
            root_candidates = [{
                "metric": target_metric,
                "score": 1.0,
                "evidence": f"No upstream correlated metrics. First anomaly at {first_anomaly}",
                "first_anomaly_time": first_anomaly,
                "correlation": 1.0,
                "pagerank": 1.0,
            }]

        return root_candidates[: self.top_k]

    def _get_all_upstream(self, dep_graph: DependencyGraph, node: str) -> List[str]:
        visited = set()
        stack = [node]

        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)

            upstream = dep_graph.get_upstream_nodes(current)
            for u in upstream:
                if u not in visited:
                    stack.append(u)

        return list(visited)

    def _find_first_anomaly_time(
        self,
        metric: str,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp,
    ) -> Optional[pd.Timestamp]:
        if metric not in self.anomaly_mask.columns:
            return None

        mask = self.anomaly_mask[metric]
        window_mask = mask.loc[start_time:end_time]

        anomaly_indices = window_mask[window_mask == 1].index
        if len(anomaly_indices) == 0:
            return None

        return anomaly_indices[0]

    def _get_correlation(self, dep_graph: DependencyGraph, node1: str, node2: str) -> float:
        graph = dep_graph.graph

        if graph.has_edge(node1, node2):
            return graph[node1][node2].get("correlation", 0.0)
        if graph.has_edge(node2, node1):
            return graph[node2][node1].get("correlation", 0.0)

        return 0.0
