"""Compare token-only and token-plus-global-context OOF predictions."""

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

from src.evaluation.e2_reports import compute_proportion_metrics


DEFAULT_CLASSES = [
    "tree",
    "low_vegetation",
    "crop",
    "barren",
    "water",
    "urban",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compara predicciones OOF token-only contra una cabeza que usa "
            "contexto global DINOv3."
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
            "e2_6class_token_globalprior_groupkfold_v1"
        ),
    )
    parser.add_argument("--pure-threshold", type=float, default=0.98)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--candidate-label",
        default=None,
        help="Etiqueta corta para graficas y tablas del candidato.",
    )
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def align_candidate(
    baseline: Dict[str, np.ndarray],
    candidate: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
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


def load_fold_regions(experiment_root: Path) -> list[list[str]]:
    payload = json.loads(
        (experiment_root / "folds.json").read_text(encoding="utf-8")
    )
    return [sorted(row["regions"]) for row in payload["folds"]]


def load_fold_summaries(experiment_root: Path) -> list[Dict]:
    rows = []
    for fold_dir in sorted((experiment_root / "folds").glob("fold_*")):
        path = fold_dir / "metrics" / "summary.json"
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def pure_class_behavior(
    targets: np.ndarray,
    predictions: np.ndarray,
    token_predictions: np.ndarray,
    class_names: Sequence[str],
    threshold: float,
) -> Dict[str, Dict]:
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
            "mean_token_agreement": float(np.mean(token_agreement)),
            "bag_failure_rate_lt_0.8": float(np.mean(predicted_fraction < 0.8)),
            "token_failure_rate_lt_0.8": float(np.mean(token_agreement < 0.8)),
        }
    return rows


def per_class_lookup(metrics: Dict) -> Dict[str, Dict]:
    return {row["class"]: row for row in metrics["per_class"]}


def plot_metric_comparison(
    baseline: Dict,
    candidate: Dict,
    class_names: Sequence[str],
    candidate_label: str,
    path: Path,
) -> None:
    baseline_rows = per_class_lookup(baseline)
    candidate_rows = per_class_lookup(candidate)
    x = np.arange(len(class_names))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    axes[0].bar(
        x - width / 2,
        [baseline_rows[name]["mae"] for name in class_names],
        width,
        label="Solo tokens",
        color="#7A8793",
    )
    axes[0].bar(
        x + width / 2,
        [candidate_rows[name]["mae"] for name in class_names],
        width,
        label=candidate_label,
        color="#2A9D8F",
    )
    axes[0].set_title("MAE por clase (menor es mejor)")
    axes[0].set_ylabel("Error absoluto medio")

    axes[1].bar(
        x - width / 2,
        [baseline_rows[name]["pearson"] for name in class_names],
        width,
        label="Solo tokens",
        color="#7A8793",
    )
    axes[1].bar(
        x + width / 2,
        [candidate_rows[name]["pearson"] for name in class_names],
        width,
        label=candidate_label,
        color="#2A9D8F",
    )
    axes[1].set_title("Pearson por clase (mayor es mejor)")
    axes[1].set_ylabel("Correlacion")
    axes[1].set_ylim(0, 1)

    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(class_names, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    figure.suptitle("Mismos chips OOF y mismos folds geograficos")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_pure_class_comparison(
    baseline: Dict[str, Dict],
    candidate: Dict[str, Dict],
    class_names: Sequence[str],
    threshold: float,
    candidate_label: str,
    path: Path,
) -> None:
    x = np.arange(len(class_names))
    width = 0.36
    panels = [
        ("mean_predicted_fraction", "Fraccion correcta predicha", True),
        ("mean_token_agreement", "Acuerdo de tokens", True),
        ("bag_failure_rate_lt_0.8", "Chips con prediccion < 0.8", False),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
    for axis, (key, title, higher_is_better) in zip(axes, panels):
        baseline_values = [baseline[name][key] for name in class_names]
        candidate_values = [candidate[name][key] for name in class_names]
        axis.bar(
            x - width / 2,
            baseline_values,
            width,
            label="Solo tokens",
            color="#7A8793",
        )
        axis.bar(
            x + width / 2,
            candidate_values,
            width,
            label=candidate_label,
            color="#2A9D8F",
        )
        axis.set_title(
            f"{title}\n"
            f"({'mayor' if higher_is_better else 'menor'} es mejor)"
        )
        axis.set_xticks(x)
        axis.set_xticklabels(class_names, rotation=35, ha="right")
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Proporcion")
    axes[-1].legend(loc="upper right")
    figure.suptitle(
        f"Comportamiento en chips casi puros (fraccion real >= {threshold:.2f})"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_barren_scatter(
    targets: np.ndarray,
    baseline_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    baseline_metrics: Dict,
    candidate_metrics: Dict,
    candidate_label: str,
    path: Path,
) -> None:
    barren_index = DEFAULT_CLASSES.index("barren")
    baseline_row = per_class_lookup(baseline_metrics)["barren"]
    candidate_row = per_class_lookup(candidate_metrics)["barren"]
    actual = targets[:, barren_index]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    panels = [
        ("Solo tokens", baseline_predictions[:, barren_index], baseline_row),
        (
            candidate_label,
            candidate_predictions[:, barren_index],
            candidate_row,
        ),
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
    figure.suptitle("Barren: comparacion muestra por muestra")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_fold_diagnostics(
    baseline_summaries: Sequence[Dict],
    candidate_summaries: Sequence[Dict],
    candidate_label: str,
    path: Path,
) -> None:
    folds = np.arange(1, len(baseline_summaries) + 1)
    baseline_mae = [row["validation"]["mae"] for row in baseline_summaries]
    candidate_mae = [row["validation"]["mae"] for row in candidate_summaries]
    scales = [row.get("global_scale", np.nan) for row in candidate_summaries]
    baseline_epochs = [row["best_epoch"] for row in baseline_summaries]
    candidate_epochs = [row["best_epoch"] for row in candidate_summaries]

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].plot(folds, baseline_mae, marker="o", label="Solo tokens")
    axes[0].plot(
        folds,
        candidate_mae,
        marker="o",
        label=candidate_label,
    )
    axes[0].set_title("MAE de validacion por fold")
    axes[0].set_xlabel("Fold geografico")
    axes[0].set_ylabel("MAE")
    axes[0].set_xticks(folds)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    width = 0.32
    axes[1].bar(
        folds - width / 2,
        baseline_epochs,
        width,
        label="Mejor epoca: solo tokens",
        color="#7A8793",
    )
    axes[1].bar(
        folds + width / 2,
        candidate_epochs,
        width,
        label=f"Mejor epoca: {candidate_label}",
        color="#2A9D8F",
    )
    axes[1].set_title("Seleccion temprana y escala global aprendida")
    axes[1].set_xlabel("Fold geografico")
    axes[1].set_ylabel("Mejor epoca")
    axes[1].set_xticks(folds)
    axes[1].grid(axis="y", alpha=0.25)
    scale_axis = axes[1].twinx()
    scale_axis.plot(
        folds,
        scales,
        color="#E76F51",
        marker="D",
        label="Escala global",
    )
    scale_axis.set_ylabel("Escala global aprendida")
    handles_a, labels_a = axes[1].get_legend_handles_labels()
    handles_b, labels_b = scale_axis.get_legend_handles_labels()
    axes[1].legend(handles_a + handles_b, labels_a + labels_b, fontsize=8)

    figure.suptitle("Sensibilidad geografica del contexto global")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_report(result: Dict, output_dir: Path) -> None:
    baseline = result["baseline_metrics"]
    candidate = result["candidate_metrics"]
    baseline_rows = per_class_lookup(baseline)
    candidate_rows = per_class_lookup(candidate)
    baseline_pure = result["baseline_pure_behavior"]
    candidate_pure = result["candidate_pure_behavior"]
    scales = result["candidate_global_scales"]
    candidate_label = result["candidate_label"]
    candidate_fusion = result.get("candidate_fusion", "global_context")
    candidate_blocks = result.get("candidate_global_feature_blocks") or [
        "pooler",
        "mean",
        "max",
        "std",
    ]
    candidate_blocks_text = ", ".join(candidate_blocks)
    if candidate_fusion == "prior":
        architecture_lines = [
            "```text",
            "logits_token = cabeza_local(token)",
            f"prior_global = cabeza_global([{candidate_blocks_text}])",
            "logits_final = logits_token + alpha * prior_global",
            "proporcion_chip = mean(softmax(logits_final), tokens)",
            "```",
            "",
            "El mismo prior se aplica a los 196 tokens.",
            f"Bloques globales usados: {candidate_blocks_text}.",
        ]
    elif candidate_fusion == "channel_gate":
        architecture_lines = [
            "```text",
            "h_t = hidden_local(token)",
            f"gate = tanh(cabeza_global([{candidate_blocks_text}]))",
            "h'_t = h_t * (1 + alpha * gate)",
            "proporcion_chip = mean(softmax(classifier(h'_t)), tokens)",
            "```",
            "",
            "El global no produce logits de clase directamente. Modula canales",
            "ocultos y cada token conserva su propia evidencia local.",
            f"Bloques globales usados: {candidate_blocks_text}.",
        ]
    else:
        architecture_lines = [
            "La arquitectura del candidato esta registrada en su `metadata.json`.",
        ]
    lines = [
        f"# Comparacion OOF: solo tokens vs {candidate_label}",
        "",
        "## Pregunta",
        "",
        "Se probo si un descriptor global del chip puede corregir las decisiones",
        "locales de la cabeza compartida de tokens sin reemplazar su estructura",
        "espacial.",
        "",
        "La comparacion es controlada: mismos chips OOF, mismos targets y mismos",
        "cinco folds geograficos.",
        "",
        "## Arquitectura candidata",
        "",
        *architecture_lines,
        "",
        "![Metricas](figures/metric_comparison.png)",
        "",
        f"| Metrica | Solo tokens | {candidate_label} | Delta |",
        "|---|---:|---:|---:|",
        f"| MAE global | {baseline['overall']['mae']:.5f} | "
        f"{candidate['overall']['mae']:.5f} | "
        f"{candidate['overall']['mae'] - baseline['overall']['mae']:+.5f} |",
        f"| RMSE global | {baseline['overall']['rmse']:.5f} | "
        f"{candidate['overall']['rmse']:.5f} | "
        f"{candidate['overall']['rmse'] - baseline['overall']['rmse']:+.5f} |",
        f"| Accuracy dominante | {baseline['overall']['dominant_accuracy']:.5f} | "
        f"{candidate['overall']['dominant_accuracy']:.5f} | "
        f"{candidate['overall']['dominant_accuracy'] - baseline['overall']['dominant_accuracy']:+.5f} |",
        f"| Pearson macro | {baseline['overall']['macro_pearson']:.5f} | "
        f"{candidate['overall']['macro_pearson']:.5f} | "
        f"{candidate['overall']['macro_pearson'] - baseline['overall']['macro_pearson']:+.5f} |",
        "",
        "## Resultado por clase",
        "",
        f"| Clase | MAE tokens | MAE {candidate_label} | Pearson tokens | Pearson {candidate_label} | Sesgo {candidate_label} |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in DEFAULT_CLASSES:
        baseline_row = baseline_rows[name]
        candidate_row = candidate_rows[name]
        lines.append(
            f"| {name} | {baseline_row['mae']:.5f} | "
            f"{candidate_row['mae']:.5f} | "
            f"{baseline_row['pearson']:.5f} | "
            f"{candidate_row['pearson']:.5f} | "
            f"{candidate_row['bias']:+.5f} |"
        )
    lines.extend(
        [
            "",
            "## El caso barren",
            "",
            "![Dispersion barren](figures/barren_scatter_comparison.png)",
            "",
            "Esta figura muestra si el contexto global corrige o comprime la",
            "fraccion de `barren`. La decision no debe basarse solo en MAE:",
            "Pearson y sesgo indican si las fracciones altas quedan subestimadas.",
            "",
            "## Chips casi puros",
            "",
            "![Chips puros](figures/pure_class_comparison.png)",
            "",
            f"| Clase | Chips | Fraccion tokens | Fraccion {candidate_label} | Acuerdo tokens | Acuerdo {candidate_label} | Fallo {candidate_label} < 0.8 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in DEFAULT_CLASSES:
        base_row = baseline_pure[name]
        cand_row = candidate_pure[name]
        lines.append(
            f"| {name} | {base_row['chips']} | "
            f"{base_row['mean_predicted_fraction']:.4f} | "
            f"{cand_row['mean_predicted_fraction']:.4f} | "
            f"{base_row['mean_token_agreement']:.4f} | "
            f"{cand_row['mean_token_agreement']:.4f} | "
            f"{cand_row['bag_failure_rate_lt_0.8']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Variacion por fold",
            "",
            "![Diagnostico por fold](figures/fold_diagnostics.png)",
            "",
            f"La escala global final fue {np.mean(scales):.4f} +/- "
            f"{np.std(scales):.4f}.",
            "",
            "## Criterio de lectura",
            "",
            "Un candidato solo debe considerarse mejor si reduce el error global",
            "sin deteriorar `tree`, `barren`, chips casi puros ni chips mixtos.",
            "Si MAE global mejora pero `barren` puro o Pearson de barren caen,",
            "la arquitectura probablemente esta usando un atajo composicional.",
            "",
            "Los valores completos estan en `comparison.json`.",
        ]
    )
    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    baseline_root = resolve_path(args.baseline)
    candidate_root = resolve_path(args.candidate)
    candidate_metadata_path = candidate_root / "metadata.json"
    candidate_metadata = (
        load_json(candidate_metadata_path)
        if candidate_metadata_path.exists()
        else {}
    )
    candidate_fusion = (
        candidate_metadata.get("model", {}).get("global_fusion")
        or "global_context"
    )
    candidate_blocks = (
        candidate_metadata.get("model", {}).get("global_feature_blocks")
        or ["pooler", "mean", "max", "std"]
    )
    if isinstance(candidate_blocks, str):
        candidate_blocks = [
            value.strip()
            for value in candidate_blocks.replace("+", ",").split(",")
            if value.strip()
        ]
    candidate_label = args.candidate_label or {
        "prior": "Tokens + prior global",
        "channel_gate": "Tokens + channel gate",
    }.get(candidate_fusion, "Tokens + contexto global")
    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else candidate_root / "comparison_token_only"
    )
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline = load_npz(baseline_root / "predictions" / "oof.npz")
    candidate = align_candidate(
        baseline,
        load_npz(candidate_root / "predictions" / "oof.npz"),
    )
    class_names = baseline["class_names"].tolist()
    if class_names != DEFAULT_CLASSES:
        raise ValueError(f"Clases baseline inesperadas: {class_names}")
    if candidate["class_names"].tolist() != class_names:
        raise ValueError("Baseline y candidato no tienen las mismas clases")
    if not np.allclose(candidate["targets"], baseline["targets"], atol=1e-7):
        raise ValueError("Baseline y candidato no tienen los mismos targets")
    if load_fold_regions(baseline_root) != load_fold_regions(candidate_root):
        raise ValueError("La comparacion requiere exactamente los mismos folds")

    baseline_metrics = compute_proportion_metrics(
        baseline["targets"],
        baseline["predictions"],
        class_names,
        baseline["regions"],
    )
    candidate_metrics = compute_proportion_metrics(
        candidate["targets"],
        candidate["predictions"],
        class_names,
        candidate["regions"],
    )
    baseline_pure = pure_class_behavior(
        baseline["targets"],
        baseline["predictions"],
        baseline["token_predictions"].astype(np.float32),
        class_names,
        args.pure_threshold,
    )
    candidate_pure = pure_class_behavior(
        candidate["targets"],
        candidate["predictions"],
        candidate["token_predictions"].astype(np.float32),
        class_names,
        args.pure_threshold,
    )
    baseline_summaries = load_fold_summaries(baseline_root)
    candidate_summaries = load_fold_summaries(candidate_root)
    global_scales = [
        float(row["global_scale"])
        for row in candidate_summaries
        if row.get("global_scale") is not None
    ]
    result = {
        "baseline": str(baseline_root),
        "candidate": str(candidate_root),
        "candidate_label": candidate_label,
        "candidate_fusion": candidate_fusion,
        "candidate_global_feature_blocks": candidate_blocks,
        "same_sample_ids": True,
        "same_targets": True,
        "same_folds": True,
        "pure_threshold": args.pure_threshold,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "baseline_pure_behavior": baseline_pure,
        "candidate_pure_behavior": candidate_pure,
        "baseline_best_epochs": [
            int(row["best_epoch"]) for row in baseline_summaries
        ],
        "candidate_best_epochs": [
            int(row["best_epoch"]) for row in candidate_summaries
        ],
        "candidate_global_scales": global_scales,
    }
    (output_dir / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    plot_metric_comparison(
        baseline_metrics,
        candidate_metrics,
        class_names,
        candidate_label,
        figures_dir / "metric_comparison.png",
    )
    plot_pure_class_comparison(
        baseline_pure,
        candidate_pure,
        class_names,
        args.pure_threshold,
        candidate_label,
        figures_dir / "pure_class_comparison.png",
    )
    plot_barren_scatter(
        baseline["targets"],
        baseline["predictions"],
        candidate["predictions"],
        baseline_metrics,
        candidate_metrics,
        candidate_label,
        figures_dir / "barren_scatter_comparison.png",
    )
    plot_fold_diagnostics(
        baseline_summaries,
        candidate_summaries,
        candidate_label,
        figures_dir / "fold_diagnostics.png",
    )
    write_report(result, output_dir)

    baseline_overall = baseline_metrics["overall"]
    candidate_overall = candidate_metrics["overall"]
    print(f"Comparacion: {output_dir}")
    print(
        f"MAE global: {baseline_overall['mae']:.5f} -> "
        f"{candidate_overall['mae']:.5f}"
    )
    print(
        f"Pearson macro: {baseline_overall['macro_pearson']:.5f} -> "
        f"{candidate_overall['macro_pearson']:.5f}"
    )


if __name__ == "__main__":
    main()
