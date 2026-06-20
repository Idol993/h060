import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from .plotly_chart import PlotlyChart


class HTMLReporter:
    def __init__(
        self,
        template_dir: Optional[str] = None,
        template_name: str = "report.html",
        output_dir: str = ".",
    ):
        if template_dir is None:
            template_dir = str(Path(__file__).parent.parent / "templates")

        self.env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=select_autoescape(["html", "xml"]),
        )
        self.template_name = template_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        df: pd.DataFrame,
        anomaly_mask: pd.DataFrame,
        anomaly_scores: pd.DataFrame,
        anomaly_segments: List[Dict],
        root_cause_results: Optional[List[Dict]] = None,
        title: str = "Time Series Anomaly Detection Report",
        output_filename: Optional[str] = None,
    ) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if output_filename is None:
            output_filename = f"anomaly_report_{timestamp}.html"

        output_path = self.output_dir / output_filename

        chart_generator = PlotlyChart(title=title)

        metrics = list(df.columns)
        time_series_chart = chart_generator.create_time_series_chart(
            df, anomaly_mask, anomaly_scores, metrics
        )
        time_series_html = chart_generator.fig_to_html(time_series_chart, include_plotlyjs="cdn")

        multi_metric_chart = chart_generator.create_multi_metric_chart(
            df, anomaly_mask, metrics, title="All Metrics Overview"
        )
        multi_metric_html = chart_generator.fig_to_html(multi_metric_chart, include_plotlyjs=False)

        root_cause_chart_html = ""
        if root_cause_results and len(root_cause_results) > 0:
            all_root_causes = []
            for result in root_cause_results:
                rcs = result.get("root_causes", [])
                all_root_causes.extend(rcs)

            if all_root_causes:
                unique_rcs = {}
                for rc in all_root_causes:
                    metric = rc["metric"]
                    if metric not in unique_rcs or rc["score"] > unique_rcs[metric]["score"]:
                        unique_rcs[metric] = rc

                top_rcs = sorted(unique_rcs.values(), key=lambda x: x["score"], reverse=True)[:5]
                rc_chart = chart_generator.create_root_cause_chart(top_rcs)
                root_cause_chart_html = chart_generator.fig_to_html(rc_chart, include_plotlyjs=False)

        anomaly_count = int(anomaly_mask.sum().sum())
        total_points = int(len(df) * len(df.columns))
        anomaly_rate = (anomaly_count / total_points * 100) if total_points > 0 else 0

        template = self.env.get_template(self.template_name)
        html_content = template.render(
            title=title,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            metrics=metrics,
            num_metrics=len(metrics),
            num_data_points=len(df),
            time_range_start=str(df.index.min()) if len(df) > 0 else "",
            time_range_end=str(df.index.max()) if len(df) > 0 else "",
            total_anomalies=anomaly_count,
            anomaly_rate=f"{anomaly_rate:.2f}%",
            time_series_chart=time_series_html,
            multi_metric_chart=multi_metric_html,
            root_cause_chart=root_cause_chart_html,
            anomaly_segments=self._format_segments(anomaly_segments),
            root_cause_results=self._format_root_causes(root_cause_results),
            has_root_cause=root_cause_results is not None and len(root_cause_results) > 0,
        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return str(output_path)

    def generate_json_results(
        self,
        df: pd.DataFrame,
        anomaly_mask: pd.DataFrame,
        anomaly_scores: pd.DataFrame,
        anomaly_segments: List[Dict],
        root_cause_results: Optional[List[Dict]] = None,
        output_filename: Optional[str] = None,
    ) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if output_filename is None:
            output_filename = f"anomaly_results_{timestamp}.json"

        output_path = self.output_dir / output_filename

        results = {
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "num_metrics": len(df.columns),
                "num_data_points": len(df),
                "time_range": {
                    "start": str(df.index.min()) if len(df) > 0 else None,
                    "end": str(df.index.max()) if len(df) > 0 else None,
                },
                "total_anomalies": int(anomaly_mask.sum().sum()),
                "metrics": list(df.columns),
            },
            "anomaly_segments": [
                {
                    **seg,
                    "start_time": str(seg["start_time"]),
                    "end_time": str(seg["end_time"]),
                }
                for seg in anomaly_segments
            ],
            "anomaly_mask": {
                col: anomaly_mask[col].tolist() for col in anomaly_mask.columns
            },
            "anomaly_scores": {
                col: anomaly_scores[col].tolist() for col in anomaly_scores.columns
            },
        }

        if root_cause_results is not None:
            results["root_cause_results"] = [
                {
                    **rc,
                    "start_time": str(rc["start_time"]),
                    "end_time": str(rc["end_time"]),
                    "root_causes": [
                        {
                            **r,
                            "first_anomaly_time": str(r.get("first_anomaly_time")) if r.get("first_anomaly_time") else None,
                        }
                        for r in rc.get("root_causes", [])
                    ],
                }
                for rc in root_cause_results
            ]

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

        return str(output_path)

    def _format_segments(self, segments: List[Dict]) -> List[Dict]:
        formatted = []
        for i, seg in enumerate(segments):
            max_score_val = float(seg["max_score"])
            mean_score_val = float(seg["mean_score"])
            formatted.append({
                "id": i + 1,
                "metric": seg["metric"],
                "start_time": str(seg["start_time"]),
                "end_time": str(seg["end_time"]),
                "duration": f"{seg['duration']:.0f}s",
                "max_score": max_score_val,
                "max_score_str": f"{max_score_val:.4f}",
                "mean_score": mean_score_val,
                "mean_score_str": f"{mean_score_val:.4f}",
                "anomaly_count": seg["anomaly_count"],
                "high_score": max_score_val > 0.8,
            })
        return formatted

    def _format_root_causes(self, results: Optional[List[Dict]]) -> List[Dict]:
        if results is None:
            return []

        formatted = []
        for i, result in enumerate(results):
            rcs = result.get("root_causes", [])
            formatted_rcs = []
            for j, rc in enumerate(rcs):
                formatted_rcs.append({
                    "rank": j + 1,
                    "metric": rc["metric"],
                    "score": f"{rc['score']:.4f}",
                    "evidence": rc.get("evidence", ""),
                    "is_top3": j < 3,
                })

            formatted.append({
                "id": i + 1,
                "metric": result["metric"],
                "start_time": str(result["start_time"]),
                "end_time": str(result["end_time"]),
                "max_score": float(result["max_score"]),
                "max_score_str": f"{result['max_score']:.4f}",
                "high_score": float(result["max_score"]) > 0.8,
                "root_causes": formatted_rcs,
            })
        return formatted
