"""Run geographic Group K-Fold validation for the E2 token classifier."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.e2_reports import (
    CLASS_COLORS,
    compute_proportion_metrics,
    compute_token_diagnostics,
    create_split_figures,
    save_metrics,
)
from src.models.e2_token_head import E2TokenProportionModel


DEFAULT_MANIFEST = "data/processed/e2/chips_e2_6class.jsonl"
DEFAULT_TOKEN_DIR = "data/processed/e2/features/e2_6class_dinov3_vits14_tokens"
DEFAULT_GLOBAL_FEATURE_DIR = (
    "data/processed/e2/features/e2_6class_dinov3_vitl14_enhanced"
)
DEFAULT_REFERENCE_SPLIT = "configs/e2/e2_6class_reference_split.json"
DEFAULT_OUTPUT_ROOT = "outputs/e2/cross_validation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rota regiones completas como validacion, conserva el test fuera "
            "del desarrollo y consolida predicciones out-of-fold."
        )
    )
    parser.add_argument(
        "--experiment-name",
        default="e2_6class_token_groupkfold_v1",
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    parser.add_argument(
        "--global-feature-dir",
        default=None,
        help="Activa contexto global con features DINOv3 enhanced.",
    )
    parser.add_argument(
        "--global-feature-blocks",
        default="pooler,mean,max,std",
        help=(
            "Bloques del cache enhanced usados por la rama global. Opciones: "
            "pooler, mean, max, std, all. Se pueden combinar con comas."
        ),
    )
    parser.add_argument("--reference-split", default=DEFAULT_REFERENCE_SPLIT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--global-fusion",
        choices=["prior", "channel_gate"],
        default="prior",
        help=(
            "'prior' suma un sesgo global de clase a todos los tokens; "
            "'channel_gate' modula canales ocultos locales con el descriptor global."
        ),
    )
    parser.add_argument("--global-hidden-dim", type=int, default=128)
    parser.add_argument("--global-max-scale", type=float, default=0.5)
    parser.add_argument("--global-initial-scale", type=float, default=0.1)
    parser.add_argument("--js-weight", type=float, default=0.7)
    parser.add_argument("--rmse-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--folds-from",
        default=None,
        help=(
            "Reutiliza la asignacion regional de otro folds.json para comparar "
            "experimentos con exactamente los mismos folds."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reutiliza folds completados y continua los faltantes.",
    )
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(path: Path) -> List[Dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Manifest vacio: {path}")
    return records


def summarize_regions(
    records: Sequence[Dict],
    development_regions: Sequence[str],
    pure_threshold: float = 0.98,
) -> Dict[str, Dict]:
    allowed = set(development_regions)
    grouped: Dict[str, List[np.ndarray]] = defaultdict(list)
    for record in records:
        if record["region"] in allowed:
            grouped[record["region"]].append(
                np.asarray(record["target"], dtype=np.float64)
            )

    summaries = {}
    for region in sorted(allowed):
        targets = np.stack(grouped[region])
        purity = targets.max(axis=1)
        dominant = targets.argmax(axis=1)
        pure = purity >= pure_threshold
        pure_counts = np.bincount(
            dominant[pure],
            minlength=targets.shape[1],
        ).astype(np.float64)
        dominant_counts = np.bincount(
            dominant,
            minlength=targets.shape[1],
        ).astype(np.float64)
        summaries[region] = {
            "chips": int(len(targets)),
            "target_sum": targets.sum(axis=0),
            "pure_counts": pure_counts,
            "dominant_counts": dominant_counts,
            "target_mean": targets.mean(axis=0),
            "pure_chips": int(np.sum(pure)),
        }
    return summaries


def build_balanced_folds(
    summaries: Dict[str, Dict],
    fold_count: int,
    seed: int,
) -> List[List[str]]:
    if fold_count < 2:
        raise ValueError("--folds debe ser al menos 2")
    if len(summaries) < fold_count:
        raise ValueError("Hay menos regiones que folds")

    regions = list(summaries)
    feature_rows = []
    for region in regions:
        summary = summaries[region]
        feature_rows.append(
            np.concatenate(
                [
                    summary["target_sum"],
                    1.5 * summary["pure_counts"],
                    0.5 * summary["dominant_counts"],
                    np.asarray([summary["chips"]], dtype=np.float64),
                ]
            )
        )
    features = np.stack(feature_rows)
    totals = np.maximum(features.sum(axis=0), 1.0)
    normalized = features / totals

    rng = np.random.default_rng(seed)
    rarity = 1.0 / np.maximum((features > 0).sum(axis=0), 1)
    priority = (features > 0) @ rarity
    priority += np.max(normalized, axis=1)
    priority += rng.uniform(0.0, 1e-6, size=len(regions))
    order = np.argsort(priority)[::-1]

    fold_features = np.zeros((fold_count, features.shape[1]), dtype=np.float64)
    fold_region_counts = np.zeros(fold_count, dtype=np.float64)
    fold_chip_counts = np.zeros(fold_count, dtype=np.float64)
    folds: List[List[str]] = [[] for _ in range(fold_count)]
    total_chips = float(sum(summary["chips"] for summary in summaries.values()))

    for region_index in order:
        region = regions[int(region_index)]
        contribution = normalized[int(region_index)]
        relevant = contribution / max(float(contribution.sum()), 1e-12)
        scores = []
        for fold_index in range(fold_count):
            current_share = fold_features[fold_index] / totals
            composition_load = float(np.dot(current_share, relevant))
            region_load = fold_region_counts[fold_index] / len(regions)
            chip_load = fold_chip_counts[fold_index] / total_chips
            scores.append(composition_load + 0.20 * region_load + 0.20 * chip_load)
        minimum = min(scores)
        candidates = [
            index
            for index, score in enumerate(scores)
            if abs(score - minimum) < 1e-12
        ]
        fold_index = int(rng.choice(candidates))
        folds[fold_index].append(region)
        fold_features[fold_index] += features[int(region_index)]
        fold_region_counts[fold_index] += 1
        fold_chip_counts[fold_index] += summaries[region]["chips"]

    return [sorted(fold) for fold in folds]


def fold_summary(
    regions: Sequence[str],
    summaries: Dict[str, Dict],
    class_names: Sequence[str],
) -> Dict:
    target_sum = sum(
        (summaries[region]["target_sum"] for region in regions),
        start=np.zeros(len(class_names), dtype=np.float64),
    )
    pure_counts = sum(
        (summaries[region]["pure_counts"] for region in regions),
        start=np.zeros(len(class_names), dtype=np.float64),
    )
    chips = sum(summaries[region]["chips"] for region in regions)
    return {
        "regions": list(regions),
        "region_count": len(regions),
        "chips": int(chips),
        "mean_target": {
            name: float(target_sum[index] / chips)
            for index, name in enumerate(class_names)
        },
        "pure_98_chips": {
            name: int(pure_counts[index])
            for index, name in enumerate(class_names)
        },
    }


def load_external_folds(
    path: Path,
    development_regions: Sequence[str],
) -> tuple[List[List[str]], Dict]:
    payload = load_json(path)
    folds = [sorted(row["regions"]) for row in payload["folds"]]
    flattened = [region for fold in folds for region in fold]
    counts = {region: flattened.count(region) for region in set(flattened)}
    duplicates = sorted(region for region, count in counts.items() if count > 1)
    expected = set(development_regions)
    actual = set(flattened)
    if duplicates:
        raise ValueError(f"Regiones duplicadas en folds externos: {duplicates}")
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            "Los folds externos no coinciden con las regiones de desarrollo. "
            f"Faltantes={missing}, inesperadas={unexpected}"
        )
    if len(folds) < 2 or any(not fold for fold in folds):
        raise ValueError("Los folds externos deben contener al menos dos folds no vacios")
    return folds, payload


def write_fold_configs(
    experiment_root: Path,
    folds: Sequence[Sequence[str]],
    test_regions: Sequence[str],
) -> List[Path]:
    config_dir = experiment_root / "fold_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, validation_regions in enumerate(folds, start=1):
        path = config_dir / f"fold_{index:02d}.json"
        payload = {
            "name": f"groupkfold_fold_{index:02d}",
            "status": "group_kfold_validation_test_excluded",
            "fold_index": index,
            "validation_regions": list(validation_regions),
            "test_regions": list(test_regions),
        }
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def run_fold(
    args: argparse.Namespace,
    experiment_root: Path,
    split_path: Path,
    fold_index: int,
    manifest_path: Path,
    token_dir: Path,
    global_feature_dir: Path | None,
) -> None:
    fold_name = f"fold_{fold_index:02d}"
    fold_run = experiment_root / "folds" / fold_name
    summary_path = fold_run / "metrics" / "summary.json"
    if args.resume and summary_path.exists():
        summary = load_json(summary_path)
        if summary.get("status") == "completed":
            print(f"[{fold_name}] ya completado; se reutiliza.")
            return
    if fold_run.exists():
        raise FileExistsError(
            f"Fold incompleto ya existe: {fold_run}. Limpielo o use otro experimento."
        )

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "e2" / "train_e2_token_head.py"),
        "--experiment-name",
        fold_name,
        "--manifest",
        str(manifest_path),
        "--token-dir",
        str(token_dir),
        "--split-config",
        str(split_path),
        "--runs-dir",
        str(experiment_root / "folds"),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--hidden-dim",
        str(args.hidden_dim),
        "--dropout",
        str(args.dropout),
        "--global-fusion",
        args.global_fusion,
        "--global-hidden-dim",
        str(args.global_hidden_dim),
        "--global-max-scale",
        str(args.global_max_scale),
        "--global-initial-scale",
        str(args.global_initial_scale),
        "--js-weight",
        str(args.js_weight),
        "--rmse-weight",
        str(args.rmse_weight),
        "--seed",
        str(args.seed + fold_index - 1),
        "--device",
        args.device,
        "--skip-test",
    ]
    if global_feature_dir is not None:
        command.extend(
            [
                "--global-feature-dir",
                str(global_feature_dir),
                "--global-feature-blocks",
                args.global_feature_blocks,
            ]
        )
    print(f"[{fold_name}] ejecutando entrenamiento...")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def collect_oof(
    experiment_root: Path,
    fold_count: int,
    records: Sequence[Dict],
) -> Dict:
    arrays: Dict[str, List[np.ndarray]] = defaultdict(list)
    fold_rows = []
    for fold_index in range(1, fold_count + 1):
        fold_name = f"fold_{fold_index:02d}"
        fold_root = experiment_root / "folds" / fold_name
        summary = load_json(fold_root / "metrics" / "summary.json")
        validation = load_json(fold_root / "metrics" / "validation.json")
        prediction_file = np.load(
            fold_root / "predictions" / "validation.npz",
            allow_pickle=False,
        )
        for name in (
            "indices",
            "sample_ids",
            "regions",
            "targets",
            "predictions",
            "token_predictions",
        ):
            arrays[name].append(prediction_file[name])
        fold_rows.append(
            {
                "fold": fold_index,
                "best_epoch": summary["best_epoch"],
                "global_scale": summary.get("global_scale"),
                "chips": validation["overall"]["n"],
                "bag_mae": validation["overall"]["mae"],
                "pure_bag_mae": validation["by_purity"]["pure_ge_0.8"]["mae"],
                "mixed_bag_mae": validation["by_purity"]["mixed_lt_0.8"]["mae"],
                "hard_token_occupancy_mae": validation["token_diagnostics"][
                    "hard_token_occupancy_mae"
                ],
                "pure_token_agreement": validation["token_diagnostics"][
                    "pure_token_agreement"
                ],
                "mixed_hard_token_occupancy_mae": validation[
                    "token_diagnostics"
                ]["mixed_hard_token_occupancy_mae"],
                "mixed_unique_argmax_classes": validation["token_diagnostics"][
                    "mixed_mean_unique_argmax_classes"
                ],
                "per_class_mae": {
                    row["class"]: row["mae"] for row in validation["per_class"]
                },
            }
        )

    combined = {name: np.concatenate(values) for name, values in arrays.items()}
    order = np.argsort(combined["indices"])
    combined = {name: value[order] for name, value in combined.items()}
    if len(np.unique(combined["indices"])) != len(combined["indices"]):
        raise ValueError("Hay chips repetidos entre folds OOF")

    development_regions = {
        record["region"] for record in records
    } - set(load_json(experiment_root / "metadata.json")["test_regions"])
    observed_regions = set(combined["regions"].astype(str))
    if observed_regions != development_regions:
        missing = sorted(development_regions - observed_regions)
        extra = sorted(observed_regions - development_regions)
        raise ValueError(f"Cobertura OOF incorrecta. Faltan={missing}, extra={extra}")

    class_names = [
        str(value)
        for value in np.load(
            experiment_root / "folds" / "fold_01" / "predictions" / "validation.npz"
        )["class_names"]
    ]
    metrics = compute_proportion_metrics(
        combined["targets"],
        combined["predictions"],
        class_names,
        combined["regions"].astype(str),
    )
    metrics["token_diagnostics"] = compute_token_diagnostics(
        combined["token_predictions"],
        combined["targets"],
    )
    metrics["folds"] = fold_rows
    metrics["fold_summary"] = summarize_fold_metrics(fold_rows)
    save_metrics(metrics, experiment_root / "metrics" / "oof.json")
    np.savez_compressed(
        experiment_root / "predictions" / "oof.npz",
        **combined,
        class_names=np.asarray(class_names),
    )
    return {
        "arrays": combined,
        "metrics": metrics,
        "fold_rows": fold_rows,
        "class_names": class_names,
    }


def summarize_fold_metrics(fold_rows: Sequence[Dict]) -> Dict:
    metric_names = [
        "bag_mae",
        "pure_bag_mae",
        "mixed_bag_mae",
        "hard_token_occupancy_mae",
        "pure_token_agreement",
        "mixed_hard_token_occupancy_mae",
        "mixed_unique_argmax_classes",
        "best_epoch",
    ]
    summary = {}
    for name in metric_names:
        values = np.asarray([row[name] for row in fold_rows], dtype=np.float64)
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary


def plot_fold_metrics(fold_rows: Sequence[Dict], path: Path) -> None:
    labels = [f"Fold {row['fold']}" for row in fold_rows]
    x = np.arange(len(labels))
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].bar(x, [row["bag_mae"] for row in fold_rows], color="#277DA1")
    axes[0, 0].set_title("MAE de composicion por fold")
    axes[0, 0].set_ylabel("MAE")

    width = 0.36
    axes[0, 1].bar(
        x - width / 2,
        [row["pure_bag_mae"] for row in fold_rows],
        width,
        label="chips >= 0.8",
        color="#43AA8B",
    )
    axes[0, 1].bar(
        x + width / 2,
        [row["mixed_bag_mae"] for row in fold_rows],
        width,
        label="chips < 0.8",
        color="#F94144",
    )
    axes[0, 1].set_title("Error agregado segun pureza")
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].legend()

    axes[1, 0].bar(
        x,
        [row["pure_token_agreement"] for row in fold_rows],
        color="#F8961E",
    )
    axes[1, 0].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].set_title("Acuerdo de tokens en chips con pureza >= 0.98")
    axes[1, 0].set_ylabel("Fraccion de tokens de la clase dominante")

    axes[1, 1].bar(
        x,
        [row["hard_token_occupancy_mae"] for row in fold_rows],
        color="#9B5DE5",
    )
    axes[1, 1].set_title("Error del histograma duro de tokens")
    axes[1, 1].set_ylabel("MAE contra mezcla real")

    for axis in axes.flat:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(
        "Robustez geografica del clasificador por token\n"
        "Cada barra corresponde a regiones nunca vistas por ese fold.",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_per_class_fold_mae(
    fold_rows: Sequence[Dict],
    class_names: Sequence[str],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(12, 6))
    positions = np.arange(len(class_names))
    values = [
        [row["per_class_mae"][class_name] for row in fold_rows]
        for class_name in class_names
    ]
    boxes = axis.boxplot(values, positions=positions, patch_artist=True)
    for index, patch in enumerate(boxes["boxes"]):
        patch.set_facecolor(CLASS_COLORS[index % len(CLASS_COLORS)])
        patch.set_alpha(0.75)
    for fold_index, row in enumerate(fold_rows):
        jitter = (fold_index - (len(fold_rows) - 1) / 2) * 0.035
        axis.scatter(
            positions + jitter,
            [row["per_class_mae"][name] for name in class_names],
            color="black",
            s=22,
            alpha=0.7,
        )
    axis.set_xticks(positions, class_names, rotation=25, ha="right")
    axis.set_ylabel("MAE de fraccion")
    axis.set_title(
        "Variacion geografica del error por clase\n"
        "Puntos: folds; caja: dispersion entre particiones."
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_pure_chip_behavior(
    targets: np.ndarray,
    predictions: np.ndarray,
    token_predictions: np.ndarray,
    class_names: Sequence[str],
    path: Path,
) -> Dict:
    purity = targets.max(axis=1)
    pure = purity >= 0.98
    pure_targets = targets[pure]
    pure_predictions = predictions[pure]
    pure_token_predictions = token_predictions[pure].astype(np.float64)
    true_class = pure_targets.argmax(axis=1)
    token_classes = pure_token_predictions.argmax(axis=-1)
    agreement = np.mean(token_classes == true_class[:, None], axis=1)
    predicted_true_fraction = pure_predictions[
        np.arange(len(pure_predictions)),
        true_class,
    ]
    predicted_impurity = 1.0 - pure_predictions.max(axis=1)

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    values = [
        predicted_true_fraction[true_class == index]
        for index in range(len(class_names))
    ]
    boxes = axes[0].boxplot(values, patch_artist=True)
    for index, patch in enumerate(boxes["boxes"]):
        patch.set_facecolor(CLASS_COLORS[index])
    axes[0].set_title("Fraccion blanda asignada a la clase real")
    axes[0].set_ylabel("Probabilidad agregada")
    axes[0].set_ylim(0, 1.02)

    agreement_values = [
        agreement[true_class == index]
        for index in range(len(class_names))
    ]
    boxes = axes[1].boxplot(agreement_values, patch_artist=True)
    for index, patch in enumerate(boxes["boxes"]):
        patch.set_facecolor(CLASS_COLORS[index])
    axes[1].set_title("Tokens argmax de la clase real")
    axes[1].set_ylabel("Fraccion de los 196 tokens")
    axes[1].set_ylim(0, 1.02)

    failure_rates = [
        float(np.mean(agreement[true_class == index] < 0.8))
        if np.any(true_class == index)
        else np.nan
        for index in range(len(class_names))
    ]
    axes[2].bar(
        np.arange(len(class_names)),
        failure_rates,
        color=CLASS_COLORS[: len(class_names)],
    )
    axes[2].set_title("Chips puros detectados como mezcla")
    axes[2].set_ylabel("Fraccion con menos de 80% de tokens correctos")
    axes[2].set_ylim(0, 1.02)

    for axis in axes:
        axis.set_xticks(
            np.arange(1, len(class_names) + 1)
            if axis is not axes[2]
            else np.arange(len(class_names)),
            class_names,
            rotation=28,
            ha="right",
        )
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(
        "Comportamiento out-of-fold en chips casi puros (target >= 0.98)\n"
        "Cada chip proviene de una region no vista durante su entrenamiento.",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    return {
        "pure_chip_count": int(np.sum(pure)),
        "mean_true_class_probability": float(np.mean(predicted_true_fraction)),
        "mean_predicted_impurity": float(np.mean(predicted_impurity)),
        "mean_token_agreement": float(np.mean(agreement)),
        "failure_rate_token_agreement_lt_0_8": float(np.mean(agreement < 0.8)),
        "per_class": {
            class_name: {
                "chips": int(np.sum(true_class == index)),
                "mean_true_class_probability": (
                    float(np.mean(predicted_true_fraction[true_class == index]))
                    if np.any(true_class == index)
                    else None
                ),
                "mean_token_agreement": (
                    float(np.mean(agreement[true_class == index]))
                    if np.any(true_class == index)
                    else None
                ),
                "failure_rate_token_agreement_lt_0_8": (
                    failure_rates[index]
                    if np.isfinite(failure_rates[index])
                    else None
                ),
            }
            for index, class_name in enumerate(class_names)
        },
    }


def format_mean_std(summary: Dict, name: str, digits: int = 4) -> str:
    row = summary[name]
    return f"{row['mean']:.{digits}f} +/- {row['std']:.{digits}f}"


def write_report(
    experiment_root: Path,
    metadata: Dict,
    result: Dict,
    pure_behavior: Dict,
) -> None:
    fold_rows = result["fold_rows"]
    metrics = result["metrics"]
    fold_summary_metrics = metrics["fold_summary"]
    global_scales = [
        row["global_scale"]
        for row in fold_rows
        if row.get("global_scale") is not None
    ]
    folds_source = metadata.get("folds_source")
    reproduction_fold_option = (
        f"  --folds-from {folds_source} `"
        if folds_source
        else f"  --folds {metadata['fold_count']} `"
    )
    global_feature_dir = metadata.get("global_feature_dir")
    global_fusion = metadata["model"].get("global_fusion", "prior")
    global_feature_blocks = (
        metadata["model"].get("global_feature_blocks")
        or ["pooler", "mean", "max", "std"]
    )
    global_feature_blocks_text = ", ".join(global_feature_blocks)
    if global_fusion == "prior":
        global_fusion_lines = [
            "- Cada bloque global seleccionado se normaliza por separado antes del prior.",
            f"- Escala global acotada a "
            f"{metadata['model']['global_max_scale']:.2f}, inicializada en "
            f"{metadata['model']['global_initial_scale']:.2f}.",
            "- El prior global suma el mismo sesgo de clase a todos los tokens;",
            "  no reemplaza las diferencias espaciales del clasificador local.",
        ]
    else:
        global_fusion_lines = [
            "- Cada bloque global seleccionado se normaliza por separado antes del gate.",
            f"- Escala global acotada a "
            f"{metadata['model']['global_max_scale']:.2f}, inicializada en "
            f"{metadata['model']['global_initial_scale']:.2f}.",
            "- El descriptor global modula canales ocultos locales antes del",
            "  clasificador final; no produce logits de clase directamente.",
        ]
    global_model_lines = (
        [
            f"- Descriptor global DINOv3: "
            f"{metadata['model']['global_feature_dim']} dimensiones.",
            f"- Componentes globales usados: {global_feature_blocks_text}.",
            f"- Dimension global efectiva: "
            f"{metadata['model'].get('global_selected_feature_dim', metadata['model']['global_feature_dim'])}.",
            f"- Fusion global: {global_fusion}.",
            *global_fusion_lines,
        ]
        if global_feature_dir
        else []
    )
    reproduction_global_option = (
        (
            f"  --global-feature-dir {global_feature_dir} `\n"
            f"  --global-fusion {global_fusion} `\n"
            f"  --global-feature-blocks {','.join(global_feature_blocks)} `"
        )
        if global_feature_dir
        else None
    )
    lines = [
        f"# {metadata['experiment_name']}",
        "",
        "## Que se hizo",
        "",
        "Este experimento aplica validacion cruzada geografica. Las regiones de",
        "desarrollo se separan en cinco grupos. Se entrenan cinco modelos nuevos",
        "desde cero; cada modelo valida en un grupo y entrena con los otros cuatro.",
        "Al final, cada chip tiene una prediccion out-of-fold generada por un modelo",
        "que nunca vio su region durante entrenamiento.",
        "",
        "El objetivo no es escoger el fold con menor error. El objetivo es medir",
        "cuanto cambia el resultado al cambiar la geografia no vista.",
        "",
        (
            f"Asignacion de folds reutilizada desde `{folds_source}` para una "
            "comparacion controlada."
            if folds_source
            else "La asignacion de folds se genero para este experimento."
        ),
        "",
        "## Modelo evaluado",
        "",
        f"- Imagen de entrada: {metadata['model']['image_size_pixels']} x "
        f"{metadata['model']['image_size_pixels']} pixeles.",
        f"- Entrada por chip: {metadata['model']['token_count']} tokens DINOv3 "
        f"contextualizados, organizados "
        f"{metadata['model']['token_grid'][0]} x "
        f"{metadata['model']['token_grid'][1]}.",
        f"- Cada token resume un parche de "
        f"{metadata['model']['patch_size_pixels']} x "
        f"{metadata['model']['patch_size_pixels']} pixeles.",
        f"- Dimension de cada token: {metadata['model']['token_dim']}.",
        f"- Cabeza compartida: LayerNorm -> Linear("
        f"{metadata['model']['token_dim']}, "
        f"{metadata['model']['hidden_dim']}) -> GELU -> Dropout -> Linear("
        f"{metadata['model']['hidden_dim']}, "
        f"{len(metadata['class_names'])}).",
        f"- Parametros entrenables: {metadata['model']['trainable_parameters']:,}.",
        f"- Prediccion local: softmax de {len(metadata['class_names'])} "
        "clases para cada token.",
        *global_model_lines,
        f"- Prediccion del chip: promedio de las "
        f"{metadata['model']['token_count']} distribuciones token-level.",
        f"- Perdida: {metadata['optimization']['js_weight']} Jensen-Shannon + "
        f"{metadata['optimization']['rmse_weight']} RMSE contra las "
        "proporciones NLCD.",
        "",
        "## Parametros de entrenamiento",
        "",
        "| Parametro | Valor |",
        "|---|---:|",
        f"| Epocas por fold | {metadata['epochs']} |",
        f"| Batch size | {metadata['batch_size']} |",
        f"| Learning rate | {metadata['optimization']['learning_rate']} |",
        f"| Weight decay | {metadata['optimization']['weight_decay']} |",
        f"| Hidden dimension | {metadata['model']['hidden_dim']} |",
        f"| Dropout | {metadata['model']['dropout']} |",
        f"| Jensen-Shannon weight | {metadata['optimization']['js_weight']} |",
        f"| RMSE weight | {metadata['optimization']['rmse_weight']} |",
        f"| Semilla inicial | {metadata['seed']} |",
        "| Early stopping | desactivado |",
        "",
        "## Diseno experimental",
        "",
        f"- Folds geograficos: {metadata['fold_count']}",
        f"- Regiones de desarrollo: {len(metadata['development_regions'])}",
        f"- Regiones de test excluidas: {len(metadata['test_regions'])}",
        f"- Epocas solicitadas por fold: {metadata['epochs']}",
        "- Cada region de desarrollo aparece una sola vez en validacion OOF.",
        "- El test exploratorio no participa en entrenamiento, seleccion ni reporte OOF.",
        "",
        "## Como leer las metricas",
        "",
        "- MAE: diferencia absoluta media entre fraccion real y predicha. Menor es mejor.",
        "- RMSE: penaliza con mas fuerza los errores grandes. Menor es mejor.",
        "- Pearson: mide si la prediccion sube y baja junto con la fraccion real. Cerca de 1 es mejor.",
        "- Sesgo: promedio de prediccion menos realidad. Positivo significa sobreestimacion.",
        "- Accuracy dominante: proporcion de chips donde coincide la clase con mayor fraccion.",
        "- Acuerdo token puro: en chips >= 0.98 puros, fraccion de tokens cuyo argmax es la clase real.",
        "",
        "## Robustez entre folds",
        "",
        "| Metrica | Media +/- desviacion | Min | Max |",
        "|---|---:|---:|---:|",
    ]
    labels = [
        ("bag_mae", "MAE agregado"),
        ("pure_bag_mae", "MAE agregado chips >= 0.8"),
        ("mixed_bag_mae", "MAE agregado chips < 0.8"),
        ("hard_token_occupancy_mae", "MAE histograma duro tokens"),
        ("pure_token_agreement", "Acuerdo token chips >= 0.98"),
    ]
    for key, label in labels:
        row = fold_summary_metrics[key]
        lines.append(
            f"| {label} | {format_mean_std(fold_summary_metrics, key)} | "
            f"{row['min']:.4f} | {row['max']:.4f} |"
        )

    lines.extend(
        [
            "",
            "![Metricas por fold](figures/cv_fold_metrics.png)",
            "",
            "La dispersion entre barras mide sensibilidad a la geografia. Una sola",
            "particion de validacion no muestra esta variabilidad.",
            "",
            "## Error por clase",
            "",
            "![Error por clase y fold](figures/cv_per_class_mae.png)",
            "",
            "Cada punto negro es un fold geografico. Las cajas anchas o los puntos",
            "separados indican clases cuya generalizacion depende mucho de la region.",
            "",
            "## Dispersion OOF por clase",
            "",
            "![Dispersion real vs predicha](figures/oof_scatter.png)",
            "",
            "Cada panel compara la fraccion real (eje X) con la predicha (eje Y).",
            "La diagonal punteada representa prediccion perfecta. La intensidad",
            "indica donde se concentran mas chips. Los puntos extremos cercanos a",
            "0 y 1 pueden producir Pearson alto aunque existan errores intermedios.",
            "",
            "## Tabla OOF por clase",
            "",
            "| Clase | MAE | RMSE | Pearson | Sesgo | Media real | Media predicha |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in metrics["per_class"]:
        pearson = "n/a" if row["pearson"] is None else f"{row['pearson']:.4f}"
        lines.append(
            f"| {row['class']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{pearson} | {row['bias']:+.4f} | {row['target_mean']:.4f} | "
            f"{row['prediction_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Calibracion OOF",
            "",
            "![Calibracion por clase](figures/oof_calibration.png)",
            "",
            "La calibracion agrupa chips con fracciones reales parecidas. Un punto",
            "por encima de la diagonal indica sobreestimacion; por debajo indica",
            "subestimacion. El tamano del punto representa cuantas muestras contiene.",
            "",
            "## Error segun pureza",
            "",
            "![Error segun pureza](figures/oof_pure_mixed.png)",
            "",
            "Esta comparacion separa chips dominados por una clase de aquellos con",
            "mezclas fuertes. Permite evitar que los muchos ejemplos puros oculten",
            "el desempeno en transiciones y mezclas.",
            "",
            "## Chips casi puros",
            "",
            f"- Chips OOF con pureza >= 0.98: {pure_behavior['pure_chip_count']}",
            f"- Probabilidad media asignada a la clase real: "
            f"{pure_behavior['mean_true_class_probability']:.4f}",
            f"- Impureza predicha media: {pure_behavior['mean_predicted_impurity']:.4f}",
            f"- Acuerdo token medio: {pure_behavior['mean_token_agreement']:.4f}",
            f"- Chips con menos de 80% de tokens de la clase real: "
            f"{pure_behavior['failure_rate_token_agreement_lt_0_8']:.4f}",
            "",
            "![Comportamiento en chips puros](figures/cv_pure_chip_behavior.png)",
            "",
            "La primera grafica mide la salida agregada; la segunda mira los 196",
            "tokens; la tercera cuenta directamente los chips puros que el modelo",
            "descompone como mezcla.",
            "",
            "## Variacion por region",
            "",
            "![Error por region](figures/oof_region_mae.png)",
            "",
            "Cada barra es una region validada fuera de su fold. Las regiones con",
            "mayor error orientan la siguiente expansion o auditoria del dataset.",
            "",
            "## Resultado OOF global",
            "",
            f"- Chips evaluados: {metrics['overall']['n']}",
            f"- MAE: {metrics['overall']['mae']:.4f}",
            f"- RMSE: {metrics['overall']['rmse']:.4f}",
            f"- Accuracy de clase dominante: "
            f"{metrics['overall']['dominant_accuracy']:.4f}",
            f"- Pearson macro: {metrics['overall']['macro_pearson']:.4f}",
            *(
                [
                    f"- Escala global final media: "
                    f"{np.mean(global_scales):.4f} +/- "
                    f"{np.std(global_scales):.4f}"
                ]
                if global_scales
                else []
            ),
            "",
            "## Resultados por fold",
            "",
            "| Fold | Chips | Mejor epoca | MAE | MAE puro | MAE mixto | Acuerdo token puro |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in fold_rows:
        lines.append(
            f"| {row['fold']} | {row['chips']} | {row['best_epoch']} | "
            f"{row['bag_mae']:.4f} | {row['pure_bag_mae']:.4f} | "
            f"{row['mixed_bag_mae']:.4f} | {row['pure_token_agreement']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretacion",
            "",
            "El Group K-Fold es el criterio recomendado para comparar proximos",
            "experimentos. No convierte los proxies token-level en ground truth:",
            "sirve para medir si el efecto de individualizacion se mantiene al",
            "cambiar completamente la geografia de validacion.",
            "",
            "Los artefactos completos de cada fold estan en `folds/fold_XX/`.",
            "",
            "## Reproduccion",
            "",
            "```powershell",
            "C:\\ProgramData\\Anaconda3\\envs\\pytorch\\python.exe "
            "scripts\\e2\\run_e2_token_groupkfold.py `",
            f"  --experiment-name {metadata['experiment_name']} `",
            reproduction_fold_option,
            *([reproduction_global_option] if reproduction_global_option else []),
            f"  --epochs {metadata['epochs']} `",
            f"  --batch-size {metadata['batch_size']} `",
            "  --device cuda `",
            "  --resume",
            "```",
        ]
    )
    (experiment_root / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    manifest_path = resolve_path(args.manifest)
    token_dir = resolve_path(args.token_dir)
    token_metadata = load_json(token_dir / "metadata.json")
    global_feature_dir = (
        resolve_path(args.global_feature_dir)
        if args.global_feature_dir
        else None
    )
    global_metadata = (
        load_json(global_feature_dir / "metadata.json")
        if global_feature_dir
        else None
    )
    reference_split_path = resolve_path(args.reference_split)
    output_root = resolve_path(args.output_root)
    experiment_root = output_root / args.experiment_name
    records = load_records(manifest_path)
    class_names = list(records[0]["target_names"])
    reference_split = load_json(reference_split_path)
    test_regions = sorted(reference_split["test_regions"])
    all_regions = sorted({record["region"] for record in records})
    development_regions = sorted(set(all_regions) - set(test_regions))
    summaries = summarize_regions(records, development_regions)

    if experiment_root.exists() and not args.resume:
        raise FileExistsError(
            f"El experimento ya existe: {experiment_root}. Use --resume o cambie el nombre."
        )
    experiment_root.mkdir(parents=True, exist_ok=True)
    for directory in ("folds", "figures", "metrics", "predictions"):
        (experiment_root / directory).mkdir(exist_ok=True)

    folds_path = experiment_root / "folds.json"
    folds_source = None
    if args.resume and folds_path.exists():
        folds_payload = load_json(folds_path)
        folds = [row["regions"] for row in folds_payload["folds"]]
        folds_source = folds_payload.get("source")
    else:
        if args.folds_from:
            external_path = resolve_path(args.folds_from)
            folds, _ = load_external_folds(external_path, development_regions)
            folds_source = str(external_path)
        else:
            folds = build_balanced_folds(summaries, args.folds, args.seed)
        folds_payload = {
            "fold_count": len(folds),
            "pure_threshold": 0.98,
            "source": folds_source,
            "folds": [
                {
                    "fold": index,
                    **fold_summary(regions, summaries, class_names),
                }
                for index, regions in enumerate(folds, start=1)
            ],
        }
        folds_path.write_text(
            json.dumps(folds_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    token_grid = list(token_metadata["token_grid"])
    token_dim = int(token_metadata["token_shape"][2])
    global_dim = (
        int(global_metadata["feature_shape"][1])
        if global_metadata
        else 0
    )
    model_config = {
        "token_dim": token_dim,
        "num_classes": len(class_names),
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "global_dim": global_dim,
        "global_hidden_dim": args.global_hidden_dim,
        "global_max_scale": args.global_max_scale,
        "global_initial_scale": args.global_initial_scale,
        "global_fusion": args.global_fusion,
        "global_feature_blocks": args.global_feature_blocks,
    }
    parameter_model = E2TokenProportionModel(**model_config)
    resolved_global_feature_blocks = list(parameter_model.global_feature_block_names)
    selected_global_dim = int(parameter_model.selected_global_dim)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in parameter_model.parameters()
        if parameter.requires_grad
    )
    del parameter_model
    metadata = {
        "experiment_name": args.experiment_name,
        "method": "balanced geographic Group K-Fold",
        "fold_count": len(folds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "model": {
            "image_size_pixels": int(token_metadata["image_size_pixels"]),
            "patch_size_pixels": int(token_metadata["patch_size_pixels"]),
            "token_grid": token_grid,
            "token_count": int(token_grid[0] * token_grid[1]),
            "token_dim": token_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "trainable_parameters": trainable_parameters,
            "classes": class_names,
            "aggregation": (
                (
                    "mean(softmax(shared_head(token) + bounded_global_prior), "
                    "dim=tokens)"
                    if args.global_fusion == "prior"
                    else (
                        "mean(softmax(classifier(channel_gate(shared_hidden(token)))), "
                        "dim=tokens)"
                    )
                )
                if global_feature_dir
                else "mean(softmax(shared_head(token)), dim=tokens)"
            ),
            "global_feature_dim": global_dim,
            "global_hidden_dim": args.global_hidden_dim,
            "global_max_scale": args.global_max_scale,
            "global_initial_scale": args.global_initial_scale,
            "global_fusion": args.global_fusion,
            "global_feature_blocks": resolved_global_feature_blocks,
            "global_selected_feature_dim": selected_global_dim,
        },
        "optimization": {
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "js_weight": args.js_weight,
            "rmse_weight": args.rmse_weight,
        },
        "manifest": str(manifest_path),
        "token_dir": str(token_dir),
        "global_feature_dir": (
            str(global_feature_dir) if global_feature_dir else None
        ),
        "reference_split": str(reference_split_path),
        "development_regions": development_regions,
        "test_regions": test_regions,
        "test_policy": "excluded from cross-validation",
        "class_names": class_names,
        "folds_source": folds_source,
    }
    (experiment_root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    split_paths = write_fold_configs(experiment_root, folds, test_regions)

    print(f"Experimento: {experiment_root}")
    for index, regions in enumerate(folds, start=1):
        summary = fold_summary(regions, summaries, class_names)
        print(
            f"fold_{index:02d}: regiones={summary['region_count']} "
            f"chips={summary['chips']} pure98={sum(summary['pure_98_chips'].values())}"
        )
    if args.prepare_only:
        print("Preparacion completada; no se ejecutaron entrenamientos.")
        return

    for fold_index, split_path in enumerate(split_paths, start=1):
        run_fold(
            args,
            experiment_root,
            split_path,
            fold_index,
            manifest_path,
            token_dir,
            global_feature_dir,
        )

    result = collect_oof(experiment_root, len(folds), records)
    create_split_figures(
        result["arrays"]["targets"],
        result["arrays"]["predictions"],
        result["class_names"],
        result["metrics"],
        "OOF",
        experiment_root / "figures",
    )
    plot_fold_metrics(
        result["fold_rows"],
        experiment_root / "figures" / "cv_fold_metrics.png",
    )
    plot_per_class_fold_mae(
        result["fold_rows"],
        result["class_names"],
        experiment_root / "figures" / "cv_per_class_mae.png",
    )
    pure_behavior = plot_pure_chip_behavior(
        result["arrays"]["targets"],
        result["arrays"]["predictions"],
        result["arrays"]["token_predictions"],
        result["class_names"],
        experiment_root / "figures" / "cv_pure_chip_behavior.png",
    )
    save_metrics(
        pure_behavior,
        experiment_root / "metrics" / "pure_chip_behavior.json",
    )
    write_report(experiment_root, metadata, result, pure_behavior)
    print(f"Reporte: {experiment_root / 'report.md'}")


if __name__ == "__main__":
    main()
