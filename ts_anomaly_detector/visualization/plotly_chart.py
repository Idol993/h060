import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from plotly.subplots import make_subplots
import plotly.graph_objects as go


class PlotlyChart:
    def __init__(
        self,
        title: str = "Time Series Anomaly Detection",
        height: int = 600,
        width: int = None,
    ):
        self.title = title
        self.height = height
        self.width = width

    def create_time_series_chart(
        self,
        df: pd.DataFrame,
        anomaly_mask: Optional[pd.DataFrame] = None,
        anomaly_scores: Optional[pd.DataFrame] = None,
        metrics: Optional[List[str]] = None,
        show_anomalies: bool = True,
    ) -> go.Figure:
        if metrics is None:
            metrics = list(df.columns)

        num_metrics = len(metrics)
        fig = make_subplots(
            rows=num_metrics,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=metrics,
        )

        colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ]

        for i, metric in enumerate(metrics):
            if metric not in df.columns:
                continue

            row = i + 1
            color_idx = i % len(colors)

            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[metric],
                    mode="lines",
                    name=metric,
                    line=dict(color=colors[color_idx], width=1.5),
                    showlegend=False,
                    hovertemplate=f"{metric}: %{{y:.4f}}<br>Time: %{{x}}<extra></extra>",
                ),
                row=row,
                col=1,
            )

            if show_anomalies and anomaly_mask is not None and metric in anomaly_mask.columns:
                mask = anomaly_mask[metric].astype(bool)
                if mask.any():
                    anomaly_x = df.index[mask]
                    anomaly_y = df[metric][mask]
                    scores = anomaly_scores[metric][mask] if anomaly_scores is not None and metric in anomaly_scores.columns else None

                    text = None
                    if scores is not None:
                        text = [f"Score: {s:.4f}" for s in scores]

                    fig.add_trace(
                        go.Scatter(
                            x=anomaly_x,
                            y=anomaly_y,
                            mode="markers",
                            name=f"{metric} Anomaly",
                            marker=dict(
                                color="#ff0000",
                                size=8,
                                symbol="x",
                                line=dict(color="#ff0000", width=2),
                            ),
                            text=text,
                            showlegend=False,
                            hovertemplate=(
                                f"<b>Anomaly</b><br>"
                                f"{metric}: %{{y:.4f}}<br>"
                                f"Time: %{{x}}<br>"
                                f"%{{text}}<extra></extra>"
                            ),
                        ),
                        row=row,
                        col=1,
                    )

        fig.update_layout(
            title=dict(text=self.title, x=0.5, xanchor="center"),
            height=self.height * num_metrics / 2 if num_metrics > 2 else self.height,
            width=self.width,
            hovermode="x unified",
            template="plotly_white",
            margin=dict(l=60, r=20, t=80, b=40),
        )

        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="#f0f0f0")
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f0f0f0")

        return fig

    def create_multi_metric_chart(
        self,
        df: pd.DataFrame,
        anomaly_mask: Optional[pd.DataFrame] = None,
        metrics: Optional[List[str]] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        if metrics is None:
            metrics = list(df.columns)

        fig = go.Figure()

        colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ]

        for i, metric in enumerate(metrics):
            if metric not in df.columns:
                continue

            color_idx = i % len(colors)

            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[metric],
                    mode="lines",
                    name=metric,
                    line=dict(color=colors[color_idx], width=1.5),
                    hovertemplate=f"{metric}: %{{y:.4f}}<br>Time: %{{x}}<extra></extra>",
                )
            )

        if anomaly_mask is not None:
            for metric in metrics:
                if metric not in anomaly_mask.columns:
                    continue

                mask = anomaly_mask[metric].astype(bool)
                if mask.any():
                    fig.add_trace(
                        go.Scatter(
                            x=df.index[mask],
                            y=df[metric][mask],
                            mode="markers",
                            name=f"{metric} Anomaly",
                            marker=dict(
                                color="#ff0000",
                                size=8,
                                symbol="x",
                            ),
                            showlegend=True,
                        )
                    )

        fig.update_layout(
            title=dict(text=title or self.title, x=0.5, xanchor="center"),
            height=self.height,
            width=self.width,
            hovermode="x unified",
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=60, r=20, t=80, b=40),
        )

        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="#f0f0f0")
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f0f0f0")

        return fig

    def create_root_cause_chart(
        self,
        root_causes: List[Dict],
        title: str = "Top Root Causes",
    ) -> go.Figure:
        if not root_causes:
            fig = go.Figure()
            fig.update_layout(title=title)
            return fig

        metrics = [rc["metric"] for rc in root_causes]
        scores = [rc["score"] for rc in root_causes]

        colors = []
        for i in range(len(metrics)):
            if i < 3:
                colors.append("#ffd700")
            else:
                colors.append("#808080")

        fig = go.Figure(
            data=[
                go.Bar(
                    x=scores,
                    y=metrics,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{s:.4f}" for s in scores],
                    textposition="auto",
                )
            ]
        )

        fig.update_layout(
            title=dict(text=title, x=0.5, xanchor="center"),
            height=400,
            template="plotly_white",
            xaxis_title="Root Cause Score",
            yaxis_title="Metric",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=120, r=20, t=60, b=40),
        )

        return fig

    def fig_to_html(self, fig: go.Figure, include_plotlyjs: bool = True) -> str:
        return fig.to_html(
            include_plotlyjs=include_plotlyjs,
            full_html=False,
            config={"responsive": True},
        )

    def fig_to_json(self, fig: go.Figure) -> str:
        return fig.to_json()
