import networkx as nx
import pandas as pd
from typing import Dict, List, Optional, Tuple


class DependencyGraph:
    def __init__(
        self,
        correlation_threshold: float = 0.7,
        use_abs_correlation: bool = True,
    ):
        self.correlation_threshold = correlation_threshold
        self.use_abs_correlation = use_abs_correlation
        self.graph = nx.DiGraph()

    def build_from_correlations(
        self,
        correlations: Dict[str, Dict[str, Dict]],
    ) -> nx.DiGraph:
        self.graph = nx.DiGraph()

        for metric_a, targets in correlations.items():
            if metric_a not in self.graph.nodes:
                self.graph.add_node(metric_a)

            for metric_b, info in targets.items():
                if metric_b not in self.graph.nodes:
                    self.graph.add_node(metric_b)

                corr = info.get("correlation", 0.0)
                lag = info.get("lag", 0)
                abs_corr = abs(corr)

                if abs_corr < self.correlation_threshold:
                    continue

                if lag > 0:
                    source = metric_a
                    target = metric_b
                    weight = abs_corr
                elif lag < 0:
                    source = metric_b
                    target = metric_a
                    weight = abs_corr
                else:
                    if corr > 0:
                        source = metric_a
                        target = metric_b
                        weight = abs_corr * 0.5
                    else:
                        source = metric_b
                        target = metric_a
                        weight = abs_corr * 0.5

                if self.graph.has_edge(source, target):
                    existing_weight = self.graph[source][target].get("weight", 0)
                    if weight > existing_weight:
                        self.graph[source][target]["weight"] = weight
                        self.graph[source][target]["lag"] = abs(lag)
                        self.graph[source][target]["correlation"] = corr
                else:
                    self.graph.add_edge(
                        source,
                        target,
                        weight=weight,
                        lag=abs(lag),
                        correlation=corr,
                    )

        return self.graph

    def build_from_dataframe(
        self,
        df: pd.DataFrame,
        max_lag: int = 10,
        method: str = "pearson",
    ) -> nx.DiGraph:
        from .correlation_analyzer import CorrelationAnalyzer

        analyzer = CorrelationAnalyzer(method=method, max_lag=max_lag)
        correlations = analyzer.compute_all_correlations(df)
        return self.build_from_correlations(correlations)

    def get_upstream_nodes(self, node: str) -> List[str]:
        if not self.graph.has_node(node):
            return []

        upstream = []
        for u, v in self.graph.edges():
            if v == node:
                upstream.append(u)

        return upstream

    def get_downstream_nodes(self, node: str) -> List[str]:
        if not self.graph.has_node(node):
            return []

        downstream = []
        for u, v in self.graph.edges():
            if u == node:
                downstream.append(v)

        return downstream

    def find_root_candidates(self) -> List[str]:
        roots = []
        for node in self.graph.nodes():
            in_degree = self.graph.in_degree(node)
            if in_degree == 0:
                roots.append(node)

        if not roots:
            roots = list(self.graph.nodes())

        return roots

    def compute_pagerank(
        self,
        personalization: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        if len(self.graph.nodes()) == 0:
            return {}

        try:
            pagerank = nx.pagerank(
                self.graph,
                alpha=0.85,
                personalization=personalization,
                weight="weight",
            )
        except Exception:
            pagerank = {node: 1.0 / len(self.graph.nodes()) for node in self.graph.nodes()}

        return pagerank

    def to_dict(self) -> Dict:
        return {
            "nodes": list(self.graph.nodes()),
            "edges": [
                {
                    "source": u,
                    "target": v,
                    "weight": d.get("weight", 0),
                    "lag": d.get("lag", 0),
                    "correlation": d.get("correlation", 0),
                }
                for u, v, d in self.graph.edges(data=True)
            ],
        }
