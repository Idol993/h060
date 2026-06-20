import click
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.text import Text

from .data_loader.csv_loader import CSVLoader
from .data_loader.prometheus_loader import PrometheusLoader
from .data_loader.preprocessor import Preprocessor
from .detection.iforest_detector import IForestDetector
from .detection.stl_detector import STLDetector
from .detection.ensemble_detector import EnsembleDetector
from .rootcause.rootcause_locator import RootCauseLocator
from .utils.metrics import EvaluationMetrics
from .visualization.html_reporter import HTMLReporter

console = Console()


def _load_data(
    csv_file: Optional[str],
    prometheus_url: Optional[str],
    prometheus_queries: Optional[str],
    start: Optional[str],
    end: Optional[str],
    step: str,
    freq: str,
    time_column: Optional[str],
    time_format: Optional[str],
    progress: Progress,
) -> pd.DataFrame:
    task = progress.add_task("[cyan]Loading data...", total=100)

    if csv_file:
        loader = CSVLoader(time_column=time_column, time_format=time_format)
        df = loader.load(csv_file)
    elif prometheus_url and prometheus_queries:
        queries = _parse_queries(prometheus_queries)
        loader = PrometheusLoader(base_url=prometheus_url)
        df = loader.load(
            queries=queries,
            start=start or "1h ago",
            end=end or "now",
            step=step,
        )
    else:
        raise click.UsageError("Please provide either --csv-file or --prometheus-url and --prometheus-queries")

    progress.update(task, advance=50)

    preprocessor = Preprocessor(freq=freq)
    df = preprocessor.process(df)

    progress.update(task, advance=50, description="[green]Data loaded")

    return df


def _parse_queries(queries_str: str) -> dict:
    queries = {}
    if "=" in queries_str:
        for item in queries_str.split(","):
            if "=" in item:
                name, query = item.split("=", 1)
                queries[name.strip()] = query.strip()
    else:
        for i, q in enumerate(queries_str.split(",")):
            queries[f"metric_{i}"] = q.strip()
    return queries


def _run_detection(
    df: pd.DataFrame,
    method: str,
    contamination: float,
    progress: Progress,
) -> tuple:
    task = progress.add_task("[cyan]Detecting anomalies...", total=len(df.columns))

    all_labels = {}
    all_scores = {}

    for col in df.columns:
        series = df[col]

        if method == "iforest":
            detector = IForestDetector(contamination=contamination)
        elif method == "stl":
            detector = STLDetector(contamination=contamination)
        elif method == "ensemble":
            detector = EnsembleDetector(contamination=contamination, voting="hard")
            detector.add_detector(IForestDetector(contamination=contamination))
            detector.add_detector(STLDetector(contamination=contamination))
        else:
            raise click.UsageError(f"Unknown detection method: {method}")

        labels, scores = detector.fit_predict(series)
        all_labels[col] = labels
        all_scores[col] = scores

        progress.advance(task)

    progress.update(task, description="[green]Detection complete")

    anomaly_mask = pd.DataFrame(all_labels, index=df.index)
    anomaly_scores = pd.DataFrame(all_scores, index=df.index)

    return anomaly_mask, anomaly_scores


def _run_rootcause(
    df: pd.DataFrame,
    anomaly_mask: pd.DataFrame,
    anomaly_scores: pd.DataFrame,
    segments: list,
    progress: Progress,
    correlation_method: str = "pearson",
    max_lag: int = 10,
    correlation_threshold: float = 0.7,
    expand_window: int = 30,
    top_k: int = 5,
) -> list:
    task = progress.add_task("[cyan]Analyzing root causes...", total=len(segments))

    locator = RootCauseLocator(
        df=df,
        anomaly_mask=anomaly_mask,
        anomaly_scores=anomaly_scores,
        correlation_method=correlation_method,
        max_lag=max_lag,
        correlation_threshold=correlation_threshold,
        expand_window_minutes=expand_window,
        top_k=top_k,
    )

    results = []
    for seg in segments:
        result = locator._locate_single_segment(
            target_metric=seg["metric"],
            start_time=seg["start_time"],
            end_time=seg["end_time"],
        )
        seg_result = {
            **seg,
            "root_causes": result,
        }
        results.append(seg_result)
        progress.advance(task)

    progress.update(task, description="[green]Root cause analysis complete")

    return results


def _print_summary(df: pd.DataFrame, segments: list, total_anomalies: int):
    console.print()
    console.print(Panel.fit(
        Text.from_markup(
            f"[bold cyan]Metrics:[/] {len(df.columns)}\n"
            f"[bold cyan]Data Points:[/] {len(df)}\n"
            f"[bold cyan]Time Range:[/] {df.index.min()} ~ {df.index.max()}\n"
            f"[bold cyan]Total Anomalies:[/] [red]{total_anomalies}[/]\n"
            f"[bold cyan]Anomaly Rate:[/] [red]{total_anomalies / (len(df) * len(df.columns)) * 100:.2f}%[/]"
        ),
        title="[bold]Detection Summary",
        border_style="cyan",
    ))


def _print_segments_table(segments: list, root_cause_results: list = None):
    table = Table(title="Anomaly Segments", show_lines=True, border_style="cyan")
    table.add_column("#", style="white", width=4)
    table.add_column("Metric", style="#00d2ff", no_wrap=True)
    table.add_column("Start Time", style="white")
    table.add_column("End Time", style="white")
    table.add_column("Duration", justify="right", style="white")
    table.add_column("Points", justify="right", style="white")
    table.add_column("Max Score", justify="right")
    table.add_column("Mean Score", justify="right")

    if root_cause_results:
        table.add_column("Top Root Cause", style="#ffd700")

    for i, seg in enumerate(segments):
        max_score_str = f"{seg['max_score']:.4f}"
        mean_score_str = f"{seg['mean_score']:.4f}"

        if seg["max_score"] > 0.8:
            max_score_str = f"[red]{max_score_str}[/]"
            mean_score_str = f"[red]{mean_score_str}[/]"

        duration_str = f"{seg['duration']:.0f}s"

        row = [
            str(i + 1),
            seg["metric"],
            str(seg["start_time"]),
            str(seg["end_time"]),
            duration_str,
            str(seg["anomaly_count"]),
            max_score_str,
            mean_score_str,
        ]

        if root_cause_results and i < len(root_cause_results):
            rc = root_cause_results[i]["root_causes"]
            if rc:
                top_rc = rc[0]["metric"]
                row.append(top_rc)
            else:
                row.append("-")

        table.add_row(*row)

    console.print()
    console.print(table)


def _print_rootcause_table(root_cause_results: list, top_k: int = 5):
    for i, result in enumerate(root_cause_results):
        console.print()
        console.print(Panel(
            Text.from_markup(
                f"[bold #00d2ff]{result['metric']}[/] "
                f"([cyan]{result['start_time']}[/] ~ [cyan]{result['end_time']}[/])"
            ),
            title=f"[bold]Root Cause Analysis - Segment #{i + 1}",
            border_style="gold1",
        ))

        table = Table(show_header=True, show_lines=False, border_style="gold1")
        table.add_column("Rank", style="white", width=6)
        table.add_column("Metric", style="#00d2ff", no_wrap=True)
        table.add_column("Score", justify="right", style="white")
        table.add_column("Evidence", style="dim")

        for j, rc in enumerate(result.get("root_causes", [])[:top_k]):
            rank = j + 1
            rank_str = str(rank)

            if rank <= 3:
                rank_str = f"[#ffd700]{rank}[/]"
            else:
                rank_str = f"[#808080]{rank}[/]"

            table.add_row(
                rank_str,
                rc["metric"],
                f"{rc['score']:.4f}",
                rc.get("evidence", ""),
            )

        console.print(table)


@click.group()
@click.version_option(version="0.1.0", prog_name="ts-anomaly")
def cli():
    """Time Series Anomaly Detection and Root Cause Analysis Tool"""
    pass


@cli.command()
@click.option("--csv-file", type=click.Path(exists=True), help="CSV file path")
@click.option("--prometheus-url", type=str, help="Prometheus base URL")
@click.option("--prometheus-queries", type=str, help="Prometheus queries (name1=query1,name2=query2)")
@click.option("--start", type=str, help="Start time (e.g. '1h ago', '2024-01-01 10:00:00')")
@click.option("--end", type=str, help="End time (e.g. 'now', '2024-01-01 11:00:00')")
@click.option("--step", type=str, default="1m", help="Prometheus query step (default: 1m)")
@click.option("--freq", type=str, default="1min", help="Resampling frequency (default: 1min)")
@click.option("--time-column", type=str, help="Time column name in CSV")
@click.option("--time-format", type=str, help="Time format string for CSV")
@click.option("--method", type=click.Choice(["iforest", "stl", "ensemble"]), default="ensemble", help="Detection method (default: ensemble)")
@click.option("--contamination", type=float, default=0.05, help="Expected anomaly ratio (default: 0.05)")
@click.option("--output-dir", type=click.Path(), default=".", help="Output directory")
@click.option("--no-html", is_flag=True, help="Skip HTML report generation")
@click.option("--no-json", is_flag=True, help="Skip JSON results export")
def detect(
    csv_file,
    prometheus_url,
    prometheus_queries,
    start,
    end,
    step,
    freq,
    time_column,
    time_format,
    method,
    contamination,
    output_dir,
    no_html,
    no_json,
):
    """Detect anomalies in time series data"""
    console.print(Panel("[bold cyan]Time Series Anomaly Detection[/]", border_style="cyan"))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        try:
            df = _load_data(
                csv_file=csv_file,
                prometheus_url=prometheus_url,
                prometheus_queries=prometheus_queries,
                start=start,
                end=end,
                step=step,
                freq=freq,
                time_column=time_column,
                time_format=time_format,
                progress=progress,
            )

            anomaly_mask, anomaly_scores = _run_detection(
                df=df,
                method=method,
                contamination=contamination,
                progress=progress,
            )

            segments = EvaluationMetrics.anomaly_summary(df, anomaly_mask, anomaly_scores)

        except Exception as e:
            console.print(f"[red]Error:[/] {e}")
            raise click.Abort()

    total_anomalies = int(anomaly_mask.sum().sum())

    _print_summary(df, segments, total_anomalies)
    _print_segments_table(segments)

    if not no_html or not no_json:
        try:
            reporter = HTMLReporter(output_dir=output_dir)

            if not no_html:
                html_path = reporter.generate_report(
                    df=df,
                    anomaly_mask=anomaly_mask,
                    anomaly_scores=anomaly_scores,
                    anomaly_segments=segments,
                    root_cause_results=None,
                    title="Time Series Anomaly Detection Report",
                )
                console.print()
                console.print(f"[green]HTML report saved to:[/] {html_path}")

            if not no_json:
                json_path = reporter.generate_json_results(
                    df=df,
                    anomaly_mask=anomaly_mask,
                    anomaly_scores=anomaly_scores,
                    anomaly_segments=segments,
                    root_cause_results=None,
                )
                console.print(f"[green]JSON results saved to:[/] {json_path}")

        except Exception as e:
            console.print(f"[yellow]Warning:[/] Failed to generate report: {e}")

    console.print()
    console.print(f"[green]Detection completed. Found {len(segments)} anomaly segments.[/]")


@cli.command()
@click.option("--csv-file", type=click.Path(exists=True), help="CSV file path")
@click.option("--prometheus-url", type=str, help="Prometheus base URL")
@click.option("--prometheus-queries", type=str, help="Prometheus queries (name1=query1,name2=query2)")
@click.option("--start", type=str, help="Start time")
@click.option("--end", type=str, help="End time")
@click.option("--step", type=str, default="1m", help="Prometheus query step")
@click.option("--freq", type=str, default="1min", help="Resampling frequency")
@click.option("--time-column", type=str, help="Time column name in CSV")
@click.option("--time-format", type=str, help="Time format string for CSV")
@click.option("--method", type=click.Choice(["iforest", "stl", "ensemble"]), default="ensemble", help="Detection method")
@click.option("--contamination", type=float, default=0.05, help="Expected anomaly ratio")
@click.option("--correlation-method", type=click.Choice(["pearson", "spearman"]), default="pearson", help="Correlation method")
@click.option("--max-lag", type=int, default=10, help="Max lag for correlation analysis")
@click.option("--correlation-threshold", type=float, default=0.7, help="Correlation threshold for dependency graph")
@click.option("--expand-window", type=int, default=30, help="Window expansion in minutes for root cause analysis")
@click.option("--top-k", type=int, default=5, help="Number of top root causes to show")
@click.option("--output-dir", type=click.Path(), default=".", help="Output directory")
@click.option("--no-html", is_flag=True, help="Skip HTML report generation")
@click.option("--no-json", is_flag=True, help="Skip JSON results export")
def rootcause(
    csv_file,
    prometheus_url,
    prometheus_queries,
    start,
    end,
    step,
    freq,
    time_column,
    time_format,
    method,
    contamination,
    correlation_method,
    max_lag,
    correlation_threshold,
    expand_window,
    top_k,
    output_dir,
    no_html,
    no_json,
):
    """Detect anomalies and perform root cause analysis"""
    console.print(Panel("[bold cyan]Time Series Anomaly Detection & Root Cause Analysis[/]", border_style="cyan"))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        try:
            df = _load_data(
                csv_file=csv_file,
                prometheus_url=prometheus_url,
                prometheus_queries=prometheus_queries,
                start=start,
                end=end,
                step=step,
                freq=freq,
                time_column=time_column,
                time_format=time_format,
                progress=progress,
            )

            anomaly_mask, anomaly_scores = _run_detection(
                df=df,
                method=method,
                contamination=contamination,
                progress=progress,
            )

            segments = EvaluationMetrics.anomaly_summary(df, anomaly_mask, anomaly_scores)

            if not segments:
                console.print("[yellow]No anomalies detected. Skipping root cause analysis.[/]")
                root_cause_results = []
            else:
                root_cause_results = _run_rootcause(
                    df=df,
                    anomaly_mask=anomaly_mask,
                    anomaly_scores=anomaly_scores,
                    segments=segments,
                    progress=progress,
                    correlation_method=correlation_method,
                    max_lag=max_lag,
                    correlation_threshold=correlation_threshold,
                    expand_window=expand_window,
                    top_k=top_k,
                )

        except Exception as e:
            console.print(f"[red]Error:[/] {e}")
            raise click.Abort()

    total_anomalies = int(anomaly_mask.sum().sum())

    _print_summary(df, segments, total_anomalies)
    _print_segments_table(segments, root_cause_results if root_cause_results else None)

    if root_cause_results:
        _print_rootcause_table(root_cause_results, top_k=top_k)

    if not no_html or not no_json:
        try:
            reporter = HTMLReporter(output_dir=output_dir)

            if not no_html:
                html_path = reporter.generate_report(
                    df=df,
                    anomaly_mask=anomaly_mask,
                    anomaly_scores=anomaly_scores,
                    anomaly_segments=segments,
                    root_cause_results=root_cause_results,
                    title="Time Series Anomaly Detection & Root Cause Analysis Report",
                )
                console.print()
                console.print(f"[green]HTML report saved to:[/] {html_path}")

            if not no_json:
                json_path = reporter.generate_json_results(
                    df=df,
                    anomaly_mask=anomaly_mask,
                    anomaly_scores=anomaly_scores,
                    anomaly_segments=segments,
                    root_cause_results=root_cause_results,
                )
                console.print(f"[green]JSON results saved to:[/] {json_path}")

        except Exception as e:
            console.print(f"[yellow]Warning:[/] Failed to generate report: {e}")

    console.print()
    console.print(f"[green]Analysis completed. Found {len(segments)} anomaly segments.[/]")


@cli.command()
@click.option("--csv-file", type=click.Path(exists=True), required=True, help="CSV file path")
@click.option("--time-column", type=str, help="Time column name in CSV")
@click.option("--time-format", type=str, help="Time format string for CSV")
@click.option("--freq", type=str, default="1min", help="Resampling frequency")
@click.option("--output-dir", type=click.Path(), default=".", help="Output directory")
def visualize(csv_file, time_column, time_format, freq, output_dir):
    """Generate visualization from CSV data (without anomaly detection)"""
    console.print(Panel("[bold cyan]Time Series Visualization[/]", border_style="cyan"))

    try:
        loader = CSVLoader(time_column=time_column, time_format=time_format)
        df = loader.load(csv_file)

        preprocessor = Preprocessor(freq=freq)
        df = preprocessor.process(df)

        console.print(f"[cyan]Loaded {len(df.columns)} metrics with {len(df)} data points[/]")
        console.print(f"[cyan]Time range:[/] {df.index.min()} ~ {df.index.max()}")

        empty_mask = pd.DataFrame(0, index=df.index, columns=df.columns)
        empty_scores = pd.DataFrame(0.0, index=df.index, columns=df.columns)
        empty_segments = []

        reporter = HTMLReporter(output_dir=output_dir)
        html_path = reporter.generate_report(
            df=df,
            anomaly_mask=empty_mask,
            anomaly_scores=empty_scores,
            anomaly_segments=empty_segments,
            root_cause_results=None,
            title="Time Series Visualization",
        )

        console.print()
        console.print(f"[green]Visualization saved to:[/] {html_path}")

    except Exception as e:
        console.print(f"[red]Error:[/] {e}")
        raise click.Abort()


def main():
    cli()


if __name__ == "__main__":
    main()
