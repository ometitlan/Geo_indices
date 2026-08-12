"""Create per-class scatter and Bland-Altman diagnostics for E2 predictions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_RUN_DIR = "outputs/e2/runs/e2_split_attention_6class_region801010_seed42_50ep"

COLORS = {
    "pure_positive": "#1D4ED8",
    "partial_positive": "#F59E0B",
    "low_or_absent": "#9CA3AF",
}

LABELS = {
    "pure_positive": "target clase >= 0.80",
    "partial_positive": "0.05 <= target < 0.80",
    "low_or_absent": "target < 0.05",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Genera dispersion real-vs-predicha y Bland-Altman por clase, "
            "con lineas de tendencia y resumen por puros/parciales/ausentes."
        )
    )
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--splits",
        default="validation,test",
        help="Lista separada por comas. Ejemplo: validation,test",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--pure-threshold", type=float, default=0.80)
    parser.add_argument("--partial-threshold", type=float, default=0.05)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def pearson(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(actual) < 2:
        return None
    if float(np.std(actual)) < 1e-12 or float(np.std(predicted)) < 1e-12:
        return None
    return float(np.corrcoef(actual, predicted)[0, 1])


def trend(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    if len(actual) < 2 or float(np.std(actual)) < 1e-12:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(actual, predicted, deg=1)
    return float(slope), float(intercept)


def bland_altman(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    diff = predicted - actual
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    return {
        "bias": bias,
        "sd": sd,
        "loa_lower": bias - 1.96 * sd,
        "loa_upper": bias + 1.96 * sd,
    }


def categories(
    actual: np.ndarray,
    pure_threshold: float,
    partial_threshold: float,
) -> Dict[str, np.ndarray]:
    return {
        "pure_positive": actual >= pure_threshold,
        "partial_positive": (actual >= partial_threshold) & (actual < pure_threshold),
        "low_or_absent": actual < partial_threshold,
    }


def class_metrics(
    class_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    pure_threshold: float,
    partial_threshold: float,
) -> Dict:
    error = predicted - actual
    corr = pearson(actual, predicted)
    slope, intercept = trend(actual, predicted)
    ba = bland_altman(actual, predicted)
    row = {
        "class": class_name,
        "n": int(len(actual)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "pearson": corr,
        "r2": None if corr is None else float(corr * corr),
        "trend_slope": slope,
        "trend_intercept": intercept,
        **ba,
        "target_mean": float(np.mean(actual)),
        "prediction_mean": float(np.mean(predicted)),
        "target_p95": float(np.quantile(actual, 0.95)),
        "prediction_p95": float(np.quantile(predicted, 0.95)),
        "groups": {},
    }
    for name, mask in categories(actual, pure_threshold, partial_threshold).items():
        if not np.any(mask):
            row["groups"][name] = {
                "n": 0,
                "mae": None,
                "rmse": None,
                "bias": None,
                "target_mean": None,
                "prediction_mean": None,
            }
            continue
        group_error = error[mask]
        row["groups"][name] = {
            "n": int(np.sum(mask)),
            "mae": float(np.mean(np.abs(group_error))),
            "rmse": float(np.sqrt(np.mean(group_error**2))),
            "bias": float(np.mean(group_error)),
            "target_mean": float(np.mean(actual[mask])),
            "prediction_mean": float(np.mean(predicted[mask])),
        }
    return row


def format_float(value: float | None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def scatter_axis(
    axis,
    actual: np.ndarray,
    predicted: np.ndarray,
    class_name: str,
    metrics: Dict,
    pure_threshold: float,
    partial_threshold: float,
    show_legend: bool = False,
) -> None:
    masks = categories(actual, pure_threshold, partial_threshold)
    for name in ("low_or_absent", "partial_positive", "pure_positive"):
        mask = masks[name]
        if np.any(mask):
            axis.scatter(
                actual[mask],
                predicted[mask],
                s=14 if name != "pure_positive" else 22,
                alpha=0.42 if name == "low_or_absent" else 0.70,
                color=COLORS[name],
                edgecolors="none",
                label=LABELS[name],
            )
    axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="identidad")
    slope = metrics["trend_slope"]
    intercept = metrics["trend_intercept"]
    if np.isfinite(slope) and np.isfinite(intercept):
        x = np.asarray([0.0, 1.0])
        y = intercept + slope * x
        axis.plot(x, y, color="#DC2626", linewidth=1.6, label="tendencia")
    pure_group = metrics["groups"]["pure_positive"]
    text = (
        f"MAE={metrics['mae']:.3f}  bias={metrics['bias']:+.3f}\n"
        f"r={format_float(metrics['pearson'])}  R2={format_float(metrics['r2'])}\n"
        f"y={format_float(slope)}x{intercept:+.3f}\n"
        f"puros n={pure_group['n']} pred={format_float(pure_group['prediction_mean'])}"
    )
    axis.text(
        0.03,
        0.97,
        text,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.82, "edgecolor": "#D1D5DB"},
    )
    axis.set_title(class_name)
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(-0.03, 1.03)
    axis.grid(alpha=0.23)
    if show_legend:
        axis.legend(loc="lower right", fontsize=8, frameon=True)


def bland_axis(
    axis,
    actual: np.ndarray,
    predicted: np.ndarray,
    class_name: str,
    metrics: Dict,
    pure_threshold: float,
    partial_threshold: float,
    show_legend: bool = False,
) -> None:
    mean_pair = 0.5 * (actual + predicted)
    diff = predicted - actual
    masks = categories(actual, pure_threshold, partial_threshold)
    for name in ("low_or_absent", "partial_positive", "pure_positive"):
        mask = masks[name]
        if np.any(mask):
            axis.scatter(
                mean_pair[mask],
                diff[mask],
                s=14 if name != "pure_positive" else 22,
                alpha=0.42 if name == "low_or_absent" else 0.70,
                color=COLORS[name],
                edgecolors="none",
                label=LABELS[name],
            )
    bias = metrics["bias"]
    lower = metrics["loa_lower"]
    upper = metrics["loa_upper"]
    axis.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    axis.axhline(bias, color="#DC2626", linewidth=1.4, label="sesgo medio")
    axis.axhline(lower, color="#7C3AED", linestyle="--", linewidth=1.2, label="limites 95%")
    axis.axhline(upper, color="#7C3AED", linestyle="--", linewidth=1.2)
    text = (
        f"bias={bias:+.3f}\n"
        f"LoA=[{lower:+.3f}, {upper:+.3f}]\n"
        f"SD={metrics['sd']:.3f}"
    )
    axis.text(
        0.03,
        0.97,
        text,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.82, "edgecolor": "#D1D5DB"},
    )
    axis.set_title(class_name)
    axis.set_xlim(-0.03, 1.03)
    y_limit = max(0.35, float(np.nanmax(np.abs([diff.min(), diff.max(), lower, upper]))) + 0.04)
    axis.set_ylim(-y_limit, y_limit)
    axis.grid(alpha=0.23)
    if show_legend:
        axis.legend(loc="lower right", fontsize=8, frameon=True)


def plot_grid(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    metrics: Sequence[Dict],
    split: str,
    output_dir: Path,
    pure_threshold: float,
    partial_threshold: float,
) -> None:
    columns = 3 if len(class_names) <= 6 else 4
    rows = int(np.ceil(len(class_names) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.3 * columns, 4.7 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis in axes.flat[len(class_names) :]:
        axis.axis("off")
    for index, (axis, class_name, row) in enumerate(zip(axes.flat, class_names, metrics)):
        scatter_axis(
            axis,
            targets[:, index],
            predictions[:, index],
            class_name,
            row,
            pure_threshold,
            partial_threshold,
            show_legend=index == 0,
        )
    fig.suptitle(
        f"{split}: fraccion real vs predicha por clase\n"
        "Azul: chips puros de esa clase; naranja: parciales; gris: ausentes/bajos.",
        fontsize=13,
    )
    fig.supxlabel("Fraccion real NLCD")
    fig.supylabel("Fraccion predicha")
    fig.tight_layout()
    fig.savefig(output_dir / f"{split}_scatter_trend_by_class.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.3 * columns, 4.7 * rows),
        squeeze=False,
    )
    for axis in axes.flat[len(class_names) :]:
        axis.axis("off")
    for index, (axis, class_name, row) in enumerate(zip(axes.flat, class_names, metrics)):
        bland_axis(
            axis,
            targets[:, index],
            predictions[:, index],
            class_name,
            row,
            pure_threshold,
            partial_threshold,
            show_legend=index == 0,
        )
    fig.suptitle(
        f"{split}: Bland-Altman por clase\n"
        "Eje x: promedio real/predicho. Eje y: predicho - real.",
        fontsize=13,
    )
    fig.supxlabel("Promedio (real + predicho) / 2")
    fig.supylabel("Diferencia predicho - real")
    fig.tight_layout()
    fig.savefig(output_dir / f"{split}_bland_altman_by_class.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_individual(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    metrics: Sequence[Dict],
    split: str,
    output_dir: Path,
    pure_threshold: float,
    partial_threshold: float,
) -> None:
    class_dir = output_dir / split
    class_dir.mkdir(parents=True, exist_ok=True)
    for index, (class_name, row) in enumerate(zip(class_names, metrics)):
        safe_name = class_name.replace("/", "_")
        fig, axis = plt.subplots(figsize=(6.5, 5.8))
        scatter_axis(
            axis,
            targets[:, index],
            predictions[:, index],
            class_name,
            row,
            pure_threshold,
            partial_threshold,
            show_legend=True,
        )
        axis.set_xlabel("Fraccion real NLCD")
        axis.set_ylabel("Fraccion predicha")
        fig.tight_layout()
        fig.savefig(class_dir / f"{safe_name}_scatter_trend.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(6.5, 5.8))
        bland_axis(
            axis,
            targets[:, index],
            predictions[:, index],
            class_name,
            row,
            pure_threshold,
            partial_threshold,
            show_legend=True,
        )
        axis.set_xlabel("Promedio (real + predicho) / 2")
        axis.set_ylabel("Diferencia predicho - real")
        fig.tight_layout()
        fig.savefig(class_dir / f"{safe_name}_bland_altman.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_group_bars(
    class_names: Sequence[str],
    metrics: Sequence[Dict],
    split: str,
    output_dir: Path,
) -> None:
    x = np.arange(len(class_names))
    width = 0.26
    group_names = ["pure_positive", "partial_positive", "low_or_absent"]
    labels = ["puros clase", "parciales", "ausente/bajo"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.2), sharex=True)
    for offset, group_name, label in zip([-width, 0.0, width], group_names, labels):
        values = [
            row["groups"][group_name]["mae"] or 0.0
            for row in metrics
        ]
        axes[0].bar(x + offset, values, width, label=label, color=COLORS[group_name])
        bias_values = [
            row["groups"][group_name]["bias"] or 0.0
            for row in metrics
        ]
        axes[1].bar(x + offset, bias_values, width, label=label, color=COLORS[group_name])
    axes[0].set_ylabel("MAE")
    axes[0].set_title(f"{split}: error por clase y tipo de chip")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_ylabel("Sesgo predicho - real")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_xticks(x, class_names, rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / f"{split}_class_group_error_bars.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def write_tables(split: str, metrics: Sequence[Dict], output_dir: Path) -> None:
    summary_path = output_dir / f"{split}_class_diagnostics.json"
    summary_path.write_text(
        json.dumps(list(metrics), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    csv_path = output_dir / f"{split}_class_group_metrics.csv"
    rows = []
    for row in metrics:
        for group_name, group in row["groups"].items():
            rows.append(
                {
                    "split": split,
                    "class": row["class"],
                    "group": group_name,
                    **group,
                }
            )
    fieldnames = [
        "split",
        "class",
        "group",
        "n",
        "mae",
        "rmse",
        "bias",
        "target_mean",
        "prediction_mean",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_split(
    run_dir: Path,
    split: str,
    output_dir: Path,
    pure_threshold: float,
    partial_threshold: float,
) -> List[Dict]:
    prediction_path = run_dir / "predictions" / f"{split}.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(prediction_path)
    payload = np.load(prediction_path, allow_pickle=False)
    targets = payload["targets"].astype(np.float64)
    predictions = payload["predictions"].astype(np.float64)
    class_names = [str(name) for name in payload["class_names"]]

    metrics = [
        class_metrics(
            class_name,
            targets[:, index],
            predictions[:, index],
            pure_threshold,
            partial_threshold,
        )
        for index, class_name in enumerate(class_names)
    ]

    plot_grid(
        targets,
        predictions,
        class_names,
        metrics,
        split,
        output_dir,
        pure_threshold,
        partial_threshold,
    )
    plot_individual(
        targets,
        predictions,
        class_names,
        metrics,
        split,
        output_dir,
        pure_threshold,
        partial_threshold,
    )
    plot_group_bars(class_names, metrics, split, output_dir)
    write_tables(split, metrics, output_dir)
    return metrics


def main() -> None:
    args = parse_args()
    run_dir = resolve_path(args.run_dir)
    if args.output_dir is None:
        output_dir = run_dir / "figures" / "class_diagnostics"
    else:
        output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    if not splits:
        raise ValueError("No hay splits para procesar")

    all_metrics = {}
    for split in splits:
        print(f"Procesando {split}...")
        all_metrics[split] = process_split(
            run_dir,
            split,
            output_dir,
            args.pure_threshold,
            args.partial_threshold,
        )
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# Diagnosticos por clase",
                "",
                "Categorias por clase:",
                f"- pure_positive: target de la clase >= {args.pure_threshold}",
                f"- partial_positive: {args.partial_threshold} <= target de la clase < {args.pure_threshold}",
                f"- low_or_absent: target de la clase < {args.partial_threshold}",
                "",
                "Scatter:",
                "- Diagonal negra: prediccion perfecta.",
                "- Linea roja: tendencia lineal y = intercept + slope * target.",
                "",
                "Bland-Altman:",
                "- Eje y: predicho - real.",
                "- Linea roja: sesgo medio.",
                "- Lineas moradas: bias +/- 1.96 * SD.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Figuras y tablas guardadas en: {output_dir}")


if __name__ == "__main__":
    main()
