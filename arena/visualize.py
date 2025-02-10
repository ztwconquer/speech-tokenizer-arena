"""Visualization utilities for tokenizer comparison results."""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List

matplotlib.use("Agg")


def plot_metric_comparison(
    results: Dict[str, pd.DataFrame],
    metric: str,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
):
    """Bar chart comparing a single metric across tokenizers."""
    names = []
    means = []
    stds = []
    for name, df in results.items():
        if metric in df.columns:
            names.append(name)
            means.append(df[metric].mean())
            stds.append(df[metric].std())

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=plt.cm.Set2(x / len(x)))
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel(metric.upper())
    ax.set_title(title or f"{metric.upper()} Comparison")
    ax.grid(axis="y", alpha=0.3)

    # add value labels
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{mean:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig


def plot_radar_chart(
    results: Dict[str, pd.DataFrame],
    metrics: List[str] = None,
    output_path: Optional[str] = None,
):
    """Radar/spider chart for multi-dimensional comparison."""
    if metrics is None:
        metrics = ["pesq", "stoi", "snr", "semantic_sim", "speaker_sim"]

    # filter to metrics that exist
    available_metrics = []
    for m in metrics:
        if all(m in df.columns for df in results.values()):
            available_metrics.append(m)

    if len(available_metrics) < 3:
        print("Not enough metrics for radar chart")
        return None

    n_metrics = len(available_metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for name, df in results.items():
        values = [df[m].mean() for m in available_metrics]
        # normalize to 0-1 range for each metric
        values_norm = []
        for i, m in enumerate(available_metrics):
            all_vals = [r[m].mean() for r in results.values()]
            min_v, max_v = min(all_vals), max(all_vals)
            if max_v - min_v > 1e-8:
                values_norm.append((values[i] - min_v) / (max_v - min_v))
            else:
                values_norm.append(0.5)
        values_norm += values_norm[:1]
        ax.plot(angles, values_norm, "o-", linewidth=2, label=name)
        ax.fill(angles, values_norm, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available_metrics)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.set_title("Tokenizer Comparison (normalized)")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig


def generate_report(
    results: Dict[str, pd.DataFrame],
    output_dir: str = "./results",
):
    """Generate full HTML comparison report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # generate individual plots
    for metric in ["pesq", "stoi", "mcd", "snr", "semantic_sim", "speaker_sim"]:
        has_metric = all(metric in df.columns for df in results.values())
        if has_metric:
            plot_metric_comparison(
                results, metric,
                output_path=str(output_dir / f"{metric}_comparison.png")
            )

    plot_radar_chart(results, output_path=str(output_dir / "radar_comparison.png"))

    # summary table
    rows = []
    for name, df in results.items():
        row = {"Tokenizer": name}
        for m in ["pesq", "stoi", "mcd", "snr", "semantic_sim", "speaker_sim", "latency_s"]:
            if m in df.columns:
                row[m] = f"{df[m].mean():.3f}"
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    html = summary_df.to_html(index=False, classes="table")

    # simple HTML report
    html_content = f"""<!DOCTYPE html>
<html><head><title>Speech Tokenizer Arena Results</title>
<style>
body {{ font-family: sans-serif; max-width: 900px; margin: 0 auto; padding: 20px; }}
.table {{ border-collapse: collapse; width: 100%; }}
.table th, .table td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
.table th {{ background: #f5f5f5; }}
img {{ max-width: 100%; margin: 10px 0; }}
</style></head>
<body>
<h1>Speech Tokenizer Arena — Comparison Report</h1>
<h2>Summary</h2>
{html}
<h2>Radar Chart</h2>
<img src="radar_comparison.png" />
<h2>Detailed Metrics</h2>
"""
    for metric in ["pesq", "stoi", "mcd", "snr", "semantic_sim", "speaker_sim"]:
        img_path = f"{metric}_comparison.png"
        if (output_dir / img_path).exists():
            html_content += f"<h3>{metric.upper()}</h3><img src='{img_path}' />\n"

    html_content += "</body></html>"

    report_path = output_dir / "report.html"
    with open(report_path, "w") as f:
        f.write(html_content)
    print(f"Report saved to {report_path}")
