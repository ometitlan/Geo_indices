"""Compare the six-class baseline with an eight-class barren split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.e2_reports import compute_proportion_metrics, create_split_figures


COLLAPSED_CLASSES = [
    "tree",
    "low_vegetation",
    "crop",
    "barren",
    "water",
    "urban",
]
SUBTYPE_CLASSES = ["barren_natural", "barren_saline", "barren_mining"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Colapsa barren_natural/saline/mining y compara OOF contra el "
            "baseline de seis clases."
        )
    )
    parser.add_argument(
        "--baseline",
        default="outputs/e2/cross_validation/e2_6class_token_groupkfold_v1",
    )
    parser.add_argument(
        "--candidate",
        default=(
            "outputs/e2/cross_validation/"
            "e2_8class_barren3_token_groupkfold_matched_v1"
        ),
    )
    parser.add_argument("--pure-threshold", type=float, default=0.98)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def collapse_barren(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim == 2:
        return np.column_stack(
            [
                values[:, 0],
                values[:, 1],
                values[:, 2],
                values[:, 3:6].sum(axis=1),
                values[:, 6],
                values[:, 7],
            ]
        )
    if values.ndim == 3:
        return np.stack(
            [
                values[:, :, 0],
                values[:, :, 1],
                values[:, :, 2],
                values[:, :, 3:6].sum(axis=2),
                values[:, :, 6],
                values[:, :, 7],
            ],
            axis=2,
        )
    raise ValueError(f"Shape no soportado para colapsar barren: {values.shape}")


def align_candidate(baseline: Dict[str, np.ndarray], candidate: Dict[str, np.ndarray]):
    candidate_rows = {
        sample_id: index
        for index, sample_id in enumerate(candidate["sample_ids"].tolist())
    }
    baseline_ids = baseline["sample_ids"].tolist()
    if set(baseline_ids) != set(candidate_rows):
        raise ValueError("Baseline y candidato no contienen los mismos sample_id")
    order = np.asarray([candidate_rows[sample_id] for sample_id in baseline_ids])
    sample_count = len(candidate["sample_ids"])
    return {
        key: value[order] if value.ndim > 0 and value.shape[0] == sample_count else value
        for key, value in candidate.items()
    }


def pure_class_behavior(
    targets: np.ndarray,
    predictions: np.ndarray,
    token_predictions: np.ndarray,
    class_names: Sequence[str],
    threshold: float,
) -> Dict:
    hard_classes = np.argmax(token_predictions, axis=2)
    rows = {}
    for class_index, class_name in enumerate(class_names):
        mask = targets[:, class_index] >= threshold
        if not np.any(mask):
            rows[class_name] = {"chips": 0}
            continue
        token_agreement = np.mean(hard_classes[mask] == class_index, axis=1)
        predicted_fraction = predictions[mask, class_index]
        rows[class_name] = {
            "chips": int(np.sum(mask)),
            "mean_predicted_fraction": float(np.mean(predicted_fraction)),
            "mae": float(
                np.mean(np.abs(predicted_fraction - targets[mask, class_index]))
            ),
            "mean_token_agreement": float(np.mean(token_agreement)),
            "bag_failure_rate_lt_0.8": float(np.mean(predicted_fraction < 0.8)),
            "token_failure_rate_lt_0.8": float(np.mean(token_agreement < 0.8)),
        }
    return rows


def per_class_lookup(metrics: Dict) -> Dict[str, Dict]:
    return {row["class"]: row for row in metrics["per_class"]}


def load_fold_regions(experiment_root: Path) -> list[list[str]]:
    payload = json.loads(
        (experiment_root / "folds.json").read_text(encoding="utf-8")
    )
    return [sorted(row["regions"]) for row in payload["folds"]]


def write_report(result: Dict, output_dir: Path) -> None:
    baseline_metrics = result["baseline_metrics"]
    candidate_metrics = result["candidate_collapsed_metrics"]
    baseline_rows = per_class_lookup(baseline_metrics)
    candidate_rows = per_class_lookup(candidate_metrics)
    baseline_pure = result["baseline_pure_behavior"]["barren"]
    candidate_pure = result["candidate_collapsed_pure_behavior"]["barren"]
    subtype_pure = result["candidate_subtype_pure_behavior"]
    lines = [
        "# Barren dividido en tres subclases",
        "",
        "## Comparacion controlada",
        "",
        "El candidato usa exactamente los mismos cinco folds geograficos, chips",
        "OOF y targets del baseline. Para comparar de forma justa se sumaron:",
        "",
        "```text",
        "barren = barren_natural + barren_saline + barren_mining",
        "```",
        "",
        "![Metricas](figures/metric_comparison.png)",
        "",
        "| Metrica | Baseline | Dividido y colapsado |",
        "|---|---:|---:|",
        f"| MAE global | {baseline_metrics['overall']['mae']:.5f} | "
        f"{candidate_metrics['overall']['mae']:.5f} |",
        f"| Pearson macro | {baseline_metrics['overall']['macro_pearson']:.5f} | "
        f"{candidate_metrics['overall']['macro_pearson']:.5f} |",
        f"| MAE barren | {baseline_rows['barren']['mae']:.5f} | "
        f"{candidate_rows['barren']['mae']:.5f} |",
        f"| Pearson barren | {baseline_rows['barren']['pearson']:.5f} | "
        f"{candidate_rows['barren']['pearson']:.5f} |",
        f"| Sesgo barren | {baseline_rows['barren']['bias']:+.5f} | "
        f"{candidate_rows['barren']['bias']:+.5f} |",
        "",
        "![Dispersion barren](figures/barren_scatter_comparison.png)",
        "",
        "## Chips barren casi puros",
        "",
        "![Barren puro](figures/pure_barren_comparison.png)",
        "",
        "| Metrica | Baseline | Dividido y colapsado |",
        "|---|---:|---:|",
        f"| Chips | {baseline_pure['chips']} | {candidate_pure['chips']} |",
        f"| Fraccion correcta predicha | "
        f"{baseline_pure['mean_predicted_fraction']:.4f} | "
        f"{candidate_pure['mean_predicted_fraction']:.4f} |",
        f"| Acuerdo token | {baseline_pure['mean_token_agreement']:.4f} | "
        f"{candidate_pure['mean_token_agreement']:.4f} |",
        f"| Fallo bag < 0.8 | {baseline_pure['bag_failure_rate_lt_0.8']:.2%} | "
        f"{candidate_pure['bag_failure_rate_lt_0.8']:.2%} |",
        f"| Fallo tokens < 0.8 | "
        f"{baseline_pure['token_failure_rate_lt_0.8']:.2%} | "
        f"{candidate_pure['token_failure_rate_lt_0.8']:.2%} |",
        "",
        "## Subtipos",
        "",
        "![Subtipos](figures/barren_subtype_pure_behavior.png)",
        "",
        "| Subtipo | Chips | Fraccion predicha | Acuerdo token | Fallo token |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in SUBTYPE_CLASSES:
        row = subtype_pure[name]
        lines.append(
            f"| {name} | {row['chips']} | "
            f"{row['mean_predicted_fraction']:.4f} | "
            f"{row['mean_token_agreement']:.4f} | "
            f"{row['token_failure_rate_lt_0.8']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "No adoptar la cabeza plana de ocho clases. La pequena reduccion de MAE",
            "global no compensa la menor correlacion de barren ni el deterioro en",
            "chips barren puros. El siguiente experimento debe conservar las seis",
            "clases y agregar supervision auxiliar token-level en chips puros.",
            "",
            "Los datos completos estan en `comparison.json`.",
        ]
    )
    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def plot_metric_comparison(baseline: Dict, candidate: Dict, path: Path) -> None:
    baseline_rows = per_class_lookup(baseline)
    candidate_rows = per_class_lookup(candidate)
    x = np.arange(len(COLLAPSED_CLASSES))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(
        x - width / 2,
        [baseline_rows[name]["mae"] for name in COLLAPSED_CLASSES],
        width,
        label="Baseline 6 clases",
        color="#8D99AE",
    )
    axes[0].bar(
        x + width / 2,
        [candidate_rows[name]["mae"] for name in COLLAPSED_CLASSES],
        width,
        label="Barren dividido y colapsado",
        color="#2A9D8F",
    )
    axes[0].set_title("MAE por clase (menor es mejor)")
    axes[0].set_ylabel("MAE")

    axes[1].bar(
        x - width / 2,
        [baseline_rows[name]["pearson"] for name in COLLAPSED_CLASSES],
        width,
        label="Baseline 6 clases",
        color="#8D99AE",
    )
    axes[1].bar(
        x + width / 2,
        [candidate_rows[name]["pearson"] for name in COLLAPSED_CLASSES],
        width,
        label="Barren dividido y colapsado",
        color="#2A9D8F",
    )
    axes[1].set_title("Pearson por clase (mayor es mejor)")
    axes[1].set_ylabel("Pearson")
    axes[1].set_ylim(0, 1)

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(COLLAPSED_CLASSES, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    figure.suptitle("Comparacion OOF con los mismos folds geograficos")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_barren_scatter(
    targets: np.ndarray,
    baseline_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    baseline_metrics: Dict,
    candidate_metrics: Dict,
    path: Path,
) -> None:
    baseline_row = per_class_lookup(baseline_metrics)["barren"]
    candidate_row = per_class_lookup(candidate_metrics)["barren"]
    actual = targets[:, 3]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    panels = [
        ("Baseline 6 clases", baseline_predictions[:, 3], baseline_row),
        ("Barren dividido y colapsado", candidate_predictions[:, 3], candidate_row),
    ]
    for axis, (title, predicted, row) in zip(axes, panels):
        axis.hexbin(
            actual,
            predicted,
            gridsize=42,
            extent=(0, 1, 0, 1),
            mincnt=1,
            cmap="viridis",
            bins="log",
        )
        axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
        axis.set_title(
            f"{title}\nMAE={row['mae']:.3f} | r={row['pearson']:.3f} | "
            f"sesgo={row['bias']:+.3f}"
        )
        axis.set_xlabel("Fraccion barren real")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Fraccion barren predicha")
    figure.suptitle("Barren total: comparacion muestra por muestra")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_pure_barren_comparison(
    baseline: Dict,
    candidate: Dict,
    path: Path,
) -> None:
    labels = [
        "Fraccion barren\npredicha",
        "Acuerdo token\nbarren",
        "Fallo bag\n< 0.8",
        "Fallo tokens\n< 0.8",
    ]
    keys = [
        "mean_predicted_fraction",
        "mean_token_agreement",
        "bag_failure_rate_lt_0.8",
        "token_failure_rate_lt_0.8",
    ]
    x = np.arange(len(labels))
    width = 0.36
    baseline_values = [baseline[key] for key in keys]
    candidate_values = [candidate[key] for key in keys]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(
        x - width / 2,
        baseline_values,
        width,
        label="Baseline 6 clases",
        color="#8D99AE",
    )
    axis.bar(
        x + width / 2,
        candidate_values,
        width,
        label="Barren dividido y colapsado",
        color="#2A9D8F",
    )
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Proporcion")
    axis.set_title(
        f"Chips barren casi puros (n={baseline['chips']}, pureza >= 0.98)"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_subtype_behavior(subtypes: Dict, path: Path) -> None:
    x = np.arange(len(SUBTYPE_CLASSES))
    width = 0.25
    predicted = [subtypes[name]["mean_predicted_fraction"] for name in SUBTYPE_CLASSES]
    agreement = [subtypes[name]["mean_token_agreement"] for name in SUBTYPE_CLASSES]
    failure = [subtypes[name]["token_failure_rate_lt_0.8"] for name in SUBTYPE_CLASSES]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(x - width, predicted, width, label="Fraccion correcta predicha")
    axis.bar(x, agreement, width, label="Acuerdo token")
    axis.bar(x + width, failure, width, label="Fallo token < 0.8")
    axis.set_xticks(x)
    axis.set_xticklabels(SUBTYPE_CLASSES, rotation=20, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Proporcion")
    axis.set_title("Comportamiento en chips casi puros por subtipo")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    baseline_root = resolve_path(args.baseline)
    candidate_root = resolve_path(args.candidate)
    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else candidate_root / "comparison_6class"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    with np.load(baseline_root / "predictions" / "oof.npz") as payload:
        baseline = {key: payload[key] for key in payload.files}
    with np.load(candidate_root / "predictions" / "oof.npz") as payload:
        candidate_raw = {key: payload[key] for key in payload.files}
    candidate = align_candidate(baseline, candidate_raw)
    same_folds = load_fold_regions(baseline_root) == load_fold_regions(candidate_root)
    if not same_folds:
        raise ValueError("La comparacion requiere exactamente los mismos folds")

    if baseline["class_names"].tolist() != COLLAPSED_CLASSES:
        raise ValueError(f"Clases baseline inesperadas: {baseline['class_names']}")
    expected_candidate = COLLAPSED_CLASSES[:3] + SUBTYPE_CLASSES + COLLAPSED_CLASSES[4:]
    if candidate["class_names"].tolist() != expected_candidate:
        raise ValueError(f"Clases candidato inesperadas: {candidate['class_names']}")

    collapsed_targets = collapse_barren(candidate["targets"])
    collapsed_predictions = collapse_barren(candidate["predictions"])
    collapsed_tokens = collapse_barren(
        candidate["token_predictions"].astype(np.float32)
    )
    if not np.allclose(collapsed_targets, baseline["targets"], atol=1e-6):
        difference = float(np.max(np.abs(collapsed_targets - baseline["targets"])))
        raise ValueError(f"Los targets colapsados no coinciden; max diff={difference}")

    baseline_metrics = compute_proportion_metrics(
        baseline["targets"],
        baseline["predictions"],
        COLLAPSED_CLASSES,
        baseline["regions"],
    )
    candidate_metrics = compute_proportion_metrics(
        collapsed_targets,
        collapsed_predictions,
        COLLAPSED_CLASSES,
        baseline["regions"],
    )
    baseline_pure = pure_class_behavior(
        baseline["targets"],
        baseline["predictions"],
        baseline["token_predictions"].astype(np.float32),
        COLLAPSED_CLASSES,
        args.pure_threshold,
    )
    candidate_pure = pure_class_behavior(
        collapsed_targets,
        collapsed_predictions,
        collapsed_tokens,
        COLLAPSED_CLASSES,
        args.pure_threshold,
    )
    subtype_pure = pure_class_behavior(
        candidate["targets"],
        candidate["predictions"],
        candidate["token_predictions"].astype(np.float32),
        candidate["class_names"].tolist(),
        args.pure_threshold,
    )
    subtype_pure = {name: subtype_pure[name] for name in SUBTYPE_CLASSES}

    baseline_rows = per_class_lookup(baseline_metrics)
    candidate_rows = per_class_lookup(candidate_metrics)
    result = {
        "baseline": str(baseline_root),
        "candidate": str(candidate_root),
        "same_sample_ids": True,
        "same_collapsed_targets": True,
        "same_folds": same_folds,
        "pure_threshold": args.pure_threshold,
        "baseline_metrics": baseline_metrics,
        "candidate_collapsed_metrics": candidate_metrics,
        "delta_candidate_minus_baseline": {
            "overall_mae": (
                candidate_metrics["overall"]["mae"]
                - baseline_metrics["overall"]["mae"]
            ),
            "overall_rmse": (
                candidate_metrics["overall"]["rmse"]
                - baseline_metrics["overall"]["rmse"]
            ),
            "dominant_accuracy": (
                candidate_metrics["overall"]["dominant_accuracy"]
                - baseline_metrics["overall"]["dominant_accuracy"]
            ),
            "macro_pearson": (
                candidate_metrics["overall"]["macro_pearson"]
                - baseline_metrics["overall"]["macro_pearson"]
            ),
            "barren_mae": (
                candidate_rows["barren"]["mae"] - baseline_rows["barren"]["mae"]
            ),
            "barren_pearson": (
                candidate_rows["barren"]["pearson"]
                - baseline_rows["barren"]["pearson"]
            ),
        },
        "baseline_pure_behavior": baseline_pure,
        "candidate_collapsed_pure_behavior": candidate_pure,
        "candidate_subtype_pure_behavior": subtype_pure,
    }
    (output_dir / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    create_split_figures(
        collapsed_targets,
        collapsed_predictions,
        COLLAPSED_CLASSES,
        candidate_metrics,
        "Collapsed OOF",
        figures_dir,
    )
    plot_metric_comparison(
        baseline_metrics,
        candidate_metrics,
        figures_dir / "metric_comparison.png",
    )
    plot_barren_scatter(
        collapsed_targets,
        baseline["predictions"],
        collapsed_predictions,
        baseline_metrics,
        candidate_metrics,
        figures_dir / "barren_scatter_comparison.png",
    )
    plot_pure_barren_comparison(
        baseline_pure["barren"],
        candidate_pure["barren"],
        figures_dir / "pure_barren_comparison.png",
    )
    plot_subtype_behavior(
        subtype_pure,
        figures_dir / "barren_subtype_pure_behavior.png",
    )
    write_report(result, output_dir)

    print(f"Comparacion: {output_dir / 'comparison.json'}")
    print(
        "Barren MAE: "
        f"{baseline_rows['barren']['mae']:.4f} -> "
        f"{candidate_rows['barren']['mae']:.4f}"
    )
    print(
        "Barren Pearson: "
        f"{baseline_rows['barren']['pearson']:.4f} -> "
        f"{candidate_rows['barren']['pearson']:.4f}"
    )


if __name__ == "__main__":
    main()
