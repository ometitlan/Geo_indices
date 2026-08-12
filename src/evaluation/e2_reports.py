"""Metrics, plots, and reports for E2 proportion experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from rasterio.windows import Window


CLASS_COLORS = [
    "#2A9D8F",
    "#F4A261",
    "#E76FAD",
    "#8AC926",
    "#E9C46A",
    "#8D99AE",
    "#1982C4",
    "#6A4C93",
]

CLASS_RGBA = np.asarray(
    [
        [42, 157, 143, 215],
        [244, 162, 97, 215],
        [231, 111, 173, 215],
        [138, 201, 38, 215],
        [233, 196, 106, 215],
        [141, 153, 174, 215],
        [25, 130, 196, 215],
        [106, 76, 147, 215],
    ],
    dtype=np.uint8,
)


def _finite_or_none(value: float) -> Optional[float]:
    value = float(value)
    return value if np.isfinite(value) else None


def _pearson(actual: np.ndarray, predicted: np.ndarray) -> Optional[float]:
    if actual.size < 2 or np.std(actual) < 1e-12 or np.std(predicted) < 1e-12:
        return None
    return _finite_or_none(np.corrcoef(actual, predicted)[0, 1])


def _basic_metrics(targets: np.ndarray, predictions: np.ndarray) -> Dict:
    error = predictions - targets
    return {
        "n": int(targets.shape[0]),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "dominant_accuracy": float(
            np.mean(np.argmax(targets, axis=1) == np.argmax(predictions, axis=1))
        ),
    }


def compute_proportion_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    regions: Sequence[str],
) -> Dict:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    regions = np.asarray(regions)
    if targets.shape != predictions.shape:
        raise ValueError(f"Shapes incompatibles: {targets.shape} != {predictions.shape}")
    if targets.ndim != 2 or targets.shape[1] != len(class_names):
        raise ValueError(f"Targets incompatibles con clases: {targets.shape}, {class_names}")
    if len(regions) != targets.shape[0]:
        raise ValueError("La cantidad de regiones no coincide con las predicciones")

    overall = _basic_metrics(targets, predictions)
    per_class: List[Dict] = []
    correlations: List[float] = []
    for class_index, class_name in enumerate(class_names):
        actual = targets[:, class_index]
        predicted = predictions[:, class_index]
        error = predicted - actual
        correlation = _pearson(actual, predicted)
        if correlation is not None:
            correlations.append(correlation)
        per_class.append(
            {
                "class": class_name,
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "bias": float(np.mean(error)),
                "pearson": correlation,
                "target_mean": float(np.mean(actual)),
                "prediction_mean": float(np.mean(predicted)),
            }
        )
    overall["macro_pearson"] = float(np.mean(correlations)) if correlations else None

    purity = np.max(targets, axis=1)
    purity_masks = {
        "all": np.ones(targets.shape[0], dtype=bool),
        "pure_ge_0.8": purity >= 0.8,
        "mixed_lt_0.8": purity < 0.8,
        "strongly_mixed_lt_0.6": purity < 0.6,
    }
    by_purity = {}
    for name, mask in purity_masks.items():
        if np.any(mask):
            by_purity[name] = _basic_metrics(targets[mask], predictions[mask])
        else:
            by_purity[name] = {"n": 0, "mae": None, "rmse": None, "bias": None}

    by_region: List[Dict] = []
    for region in sorted(set(regions.tolist())):
        mask = regions == region
        target_mean = np.mean(targets[mask], axis=0)
        prediction_mean = np.mean(predictions[mask], axis=0)
        by_region.append(
            {
                "region": region,
                "n": int(np.sum(mask)),
                "chip_mae": float(np.mean(np.abs(predictions[mask] - targets[mask]))),
                "mean_composition_mae": float(np.mean(np.abs(prediction_mean - target_mean))),
                "target_mean": target_mean.tolist(),
                "prediction_mean": prediction_mean.tolist(),
            }
        )

    return {
        "overall": overall,
        "per_class": per_class,
        "by_purity": by_purity,
        "by_region": by_region,
    }


def save_metrics(metrics: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def plot_training_history(history: Sequence[Dict], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    has_instance_proxies = "train_hard_token_occupancy_mae" in history[0]
    if has_instance_proxies:
        figure, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes = axes.flat
    else:
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set_title("Perdida durante el entrenamiento")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Jensen-Shannon + RMSE")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, [row["train_mae"] for row in history], label="train")
    axes[1].plot(epochs, [row["validation_mae"] for row in history], label="validation")
    axes[1].set_title("Error absoluto medio")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("MAE de fraccion")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    if has_instance_proxies:
        proxy_plots = [
            (
                2,
                "hard_token_occupancy_mae",
                "Histograma duro de tokens",
                "MAE contra mezcla real",
            ),
            (
                3,
                "pure_token_agreement",
                "Acuerdo en chips casi puros",
                "Fraccion de tokens con clase dominante",
            ),
            (
                4,
                "token_entropy",
                "Entropia de las predicciones por token",
                "Entropia normalizada",
            ),
            (
                5,
                "mixed_unique_argmax_classes",
                "Diversidad en chips mixtos",
                "Clases argmax unicas por chip",
            ),
        ]
        for axis_index, metric, title, ylabel in proxy_plots:
            axis = axes[axis_index]
            axis.plot(
                epochs,
                [row[f"train_{metric}"] for row in history],
                label="train",
            )
            axis.plot(
                epochs,
                [row[f"validation_{metric}"] for row in history],
                label="validation",
            )
            axis.set_title(title)
            axis.set_xlabel("Epoca")
            axis.set_ylabel(ylabel)
            axis.legend()
            axis.grid(alpha=0.25)

        figure.suptitle(
            "Nivel bolsa y proxies del comportamiento individual de los tokens\n"
            "Los proxies no sustituyen etiquetas espaciales por token.",
            fontsize=14,
        )
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_per_class(metrics: Dict, split_name: str, path: Path) -> None:
    rows = metrics["per_class"]
    names = [row["class"] for row in rows]
    mae = [row["mae"] for row in rows]
    rmse = [row["rmse"] for row in rows]
    x = np.arange(len(names))
    width = 0.38
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(x - width / 2, mae, width, label="MAE", color="#277DA1")
    axis.bar(x + width / 2, rmse, width, label="RMSE", color="#F8961E")
    axis.set_title(f"Error por clase - {split_name}")
    axis.set_ylabel("Error de fraccion (menor es mejor)")
    axis.set_xticks(x, names, rotation=25, ha="right")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_scatter_grid(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    split_name: str,
    path: Path,
) -> None:
    columns = 3 if len(class_names) <= 6 else 4
    rows = int(np.ceil(len(class_names) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis in axes.flat[len(class_names) :]:
        axis.axis("off")
    for index, (axis, class_name) in enumerate(zip(axes.flat, class_names)):
        actual = targets[:, index]
        predicted = predictions[:, index]
        correlation = _pearson(actual, predicted)
        mae = np.mean(np.abs(predicted - actual))
        rmse = np.sqrt(np.mean((predicted - actual) ** 2))
        bias = np.mean(predicted - actual)
        label = "n/a" if correlation is None else f"{correlation:.2f}"
        class_color = CLASS_COLORS[index % len(CLASS_COLORS)]
        density_map = LinearSegmentedColormap.from_list(
            f"{class_name}_density",
            ["#FFFFFF", class_color, "#111827"],
        )
        axis.hexbin(
            actual,
            predicted,
            gridsize=45,
            extent=(0, 1, 0, 1),
            mincnt=1,
            bins="log",
            cmap=density_map,
            linewidths=0,
            edgecolors="none",
        )
        axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
        axis.set_title(
            f"{class_name}\n"
            f"MAE={mae:.3f} | RMSE={rmse:.3f} | r={label} | sesgo={bias:+.3f}",
            fontsize=10,
        )
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"Fraccion real vs predicha - {split_name}\n"
        "La diagonal es prediccion perfecta; mayor intensidad indica mas muestras.",
        fontsize=13,
    )
    figure.supxlabel("Fraccion real")
    figure.supylabel("Fraccion predicha")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_calibration_grid(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    split_name: str,
    path: Path,
) -> None:
    bins = np.linspace(0.0, 1.0, 11)
    columns = 3 if len(class_names) <= 6 else 4
    rows = int(np.ceil(len(class_names) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis in axes.flat[len(class_names) :]:
        axis.axis("off")
    for index, (axis, class_name) in enumerate(zip(axes.flat, class_names)):
        actual = targets[:, index]
        predicted = predictions[:, index]
        bin_indices = np.clip(np.digitize(actual, bins, right=False) - 1, 0, len(bins) - 2)
        x_values = []
        y_values = []
        counts = []
        for bin_index in range(len(bins) - 1):
            mask = bin_indices == bin_index
            if np.any(mask):
                x_values.append(float(np.mean(actual[mask])))
                y_values.append(float(np.mean(predicted[mask])))
                counts.append(int(np.sum(mask)))
        sizes = 30 + 8 * np.sqrt(np.asarray(counts))
        axis.scatter(
            x_values,
            y_values,
            s=sizes,
            color=CLASS_COLORS[index % len(CLASS_COLORS)],
            alpha=0.8,
        )
        axis.plot(x_values, y_values, color=CLASS_COLORS[index % len(CLASS_COLORS)])
        axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
        axis.set_title(class_name)
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"Calibracion por intervalos - {split_name}\n"
        "Cada punto resume muestras con fracciones reales parecidas; su tamano indica abundancia.",
        fontsize=13,
    )
    figure.supxlabel("Fraccion real media del intervalo")
    figure.supylabel("Prediccion media del intervalo")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_purity(metrics: Dict, split_name: str, path: Path) -> None:
    order = ["all", "pure_ge_0.8", "mixed_lt_0.8", "strongly_mixed_lt_0.6"]
    labels = ["Todas", "Puras >= 0.8", "Mixtas < 0.8", "Muy mixtas < 0.6"]
    rows = [metrics["by_purity"][key] for key in order]
    values = [row["mae"] if row["mae"] is not None else 0.0 for row in rows]
    counts = [row["n"] for row in rows]
    figure, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(labels, values, color=["#577590", "#43AA8B", "#F9C74F", "#F94144"])
    axis.set_title(f"Error segun pureza de la mezcla - {split_name}")
    axis.set_ylabel("MAE de fraccion (menor es mejor)")
    axis.grid(axis="y", alpha=0.25)
    for bar, count in zip(bars, counts):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"n={count}",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_region_mae(metrics: Dict, split_name: str, path: Path) -> None:
    rows = sorted(metrics["by_region"], key=lambda row: row["mean_composition_mae"])
    names = [row["region"] for row in rows]
    values = [row["mean_composition_mae"] for row in rows]
    height = max(4.5, 0.42 * len(rows))
    figure, axis = plt.subplots(figsize=(10, height))
    axis.barh(names, values, color="#4D908E")
    axis.set_title(f"Error de composicion media por region - {split_name}")
    axis.set_xlabel("MAE entre la mezcla real y predicha de cada region")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_split_figures(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    metrics: Dict,
    split_name: str,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    slug = split_name.lower().replace(" ", "_")
    plot_per_class(metrics, split_name, figures_dir / f"{slug}_per_class.png")
    plot_scatter_grid(
        targets,
        predictions,
        class_names,
        split_name,
        figures_dir / f"{slug}_scatter.png",
    )
    plot_calibration_grid(
        targets,
        predictions,
        class_names,
        split_name,
        figures_dir / f"{slug}_calibration.png",
    )
    plot_purity(metrics, split_name, figures_dir / f"{slug}_pure_mixed.png")
    plot_region_mae(metrics, split_name, figures_dir / f"{slug}_region_mae.png")


def compute_token_diagnostics(
    token_predictions: np.ndarray,
    targets: Optional[np.ndarray] = None,
) -> Dict:
    probabilities = np.asarray(token_predictions, dtype=np.float64)
    if probabilities.ndim != 3:
        raise ValueError(
            f"Se esperaban probabilidades [N,T,C], se obtuvo {probabilities.shape}"
        )
    epsilon = 1e-12
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, epsilon, 1.0)),
        axis=-1,
    )
    normalized_entropy = entropy / np.log(probabilities.shape[-1])
    within_chip_std = np.std(probabilities, axis=1).mean(axis=1)
    dominant = np.argmax(probabilities, axis=-1)
    unique_classes = np.asarray(
        [len(np.unique(row)) for row in dominant],
        dtype=np.int64,
    )
    occupancy = np.bincount(
        dominant.reshape(-1),
        minlength=probabilities.shape[-1],
    ).astype(np.float64)
    occupancy /= occupancy.sum()
    hard_occupancy = np.eye(
        probabilities.shape[-1],
        dtype=np.float64,
    )[dominant].mean(axis=1)
    soft_occupancy = probabilities.mean(axis=1)
    diagnostics = {
        "mean_normalized_token_entropy": float(np.mean(normalized_entropy)),
        "mean_token_confidence": float(np.mean(np.max(probabilities, axis=-1))),
        "mean_within_chip_probability_std": float(np.mean(within_chip_std)),
        "mean_unique_argmax_classes_per_chip": float(np.mean(unique_classes)),
        "single_argmax_class_chip_fraction": float(np.mean(unique_classes == 1)),
        "argmax_token_occupancy": occupancy.tolist(),
        "mean_soft_hard_occupancy_gap": float(
            np.mean(np.abs(soft_occupancy - hard_occupancy))
        ),
    }
    if targets is not None:
        targets = np.asarray(targets)
        hard_occupancy_mae = np.mean(np.abs(hard_occupancy - targets), axis=1)
        purity = np.max(targets, axis=1)
        target_dominant = np.argmax(targets, axis=1)
        pure = purity >= 0.98
        mixed = np.max(targets, axis=1) < 0.8
        diagnostics["hard_token_occupancy_mae"] = float(
            np.mean(hard_occupancy_mae)
        )
        diagnostics["pure_chip_threshold"] = 0.98
        diagnostics["pure_chip_count"] = int(np.sum(pure))
        diagnostics["pure_token_agreement"] = (
            float(
                np.mean(
                    dominant[pure]
                    == target_dominant[pure, None]
                )
            )
            if np.any(pure)
            else None
        )
        diagnostics["mixed_chip_count"] = int(np.sum(mixed))
        diagnostics["mixed_hard_token_occupancy_mae"] = (
            float(np.mean(hard_occupancy_mae[mixed])) if np.any(mixed) else None
        )
        diagnostics["mixed_mean_unique_argmax_classes"] = (
            float(np.mean(unique_classes[mixed])) if np.any(mixed) else None
        )
        diagnostics["mixed_single_argmax_class_chip_fraction"] = (
            float(np.mean(unique_classes[mixed] == 1)) if np.any(mixed) else None
        )
        diagnostics["mixed_mean_within_chip_probability_std"] = (
            float(np.mean(within_chip_std[mixed])) if np.any(mixed) else None
        )
    return diagnostics


def plot_token_map_examples(
    targets: np.ndarray,
    predictions: np.ndarray,
    token_predictions: np.ndarray,
    indices: np.ndarray,
    records: Sequence[Dict],
    class_names: Sequence[str],
    token_grid: Sequence[int],
    project_root: Path,
    split_name: str,
    path: Path,
    max_examples: int = 6,
) -> None:
    errors = np.mean(np.abs(predictions - targets), axis=1)
    mixed_order = np.argsort(np.max(targets, axis=1))
    hard_order = np.argsort(errors)[::-1]
    selected: List[int] = []
    for candidate in list(mixed_order[: max_examples // 2]) + list(hard_order):
        candidate = int(candidate)
        if candidate not in selected:
            selected.append(candidate)
        if len(selected) >= min(max_examples, len(targets)):
            break

    rows = len(selected)
    figure, axes = plt.subplots(rows, 3, figsize=(13, 3.3 * rows))
    if rows == 1:
        axes = np.asarray([axes])
    palette = CLASS_RGBA[: len(class_names)]

    for row_index, local_index in enumerate(selected):
        record = records[int(indices[local_index])]
        naip_path = project_root / record["naip_path"]
        size = int(record["chip_size"])
        with rasterio.open(naip_path) as source:
            chip = source.read(
                [1, 2, 3],
                window=Window(
                    int(record["col"]),
                    int(record["row"]),
                    size,
                    size,
                ),
            )
        image = np.moveaxis(chip, 0, -1)
        image = np.clip(image, 0, 255).astype(np.uint8)

        token_classes = np.argmax(token_predictions[local_index], axis=-1).reshape(
            tuple(token_grid)
        )
        scale_y = max(1, size // int(token_grid[0]))
        scale_x = max(1, size // int(token_grid[1]))
        class_map = np.repeat(
            np.repeat(token_classes, scale_y, axis=0),
            scale_x,
            axis=1,
        )[:size, :size]
        overlay = palette[class_map]

        axes[row_index, 0].imshow(image)
        axes[row_index, 0].set_title(record["sample_id"], fontsize=9)
        axes[row_index, 0].axis("off")

        axes[row_index, 1].imshow(image)
        axes[row_index, 1].imshow(overlay, alpha=0.55)
        axes[row_index, 1].set_title("Argmax por token 14 x 14", fontsize=9)
        axes[row_index, 1].axis("off")

        x = np.arange(len(class_names))
        width = 0.38
        axes[row_index, 2].bar(
            x - width / 2,
            targets[local_index],
            width,
            label="real",
            color="#277DA1",
        )
        axes[row_index, 2].bar(
            x + width / 2,
            predictions[local_index],
            width,
            label="predicha",
            color="#F8961E",
        )
        axes[row_index, 2].set_ylim(0, 1)
        axes[row_index, 2].set_xticks(x, class_names, rotation=30, ha="right")
        axes[row_index, 2].set_title(f"MAE={errors[local_index]:.3f}", fontsize=9)
        axes[row_index, 2].grid(axis="y", alpha=0.2)
        if row_index == 0:
            axes[row_index, 2].legend()

    figure.suptitle(
        f"Mapas token-level exploratorios - {split_name}\n"
        "El color local no es ground truth; muestra la desagregacion aprendida.",
        fontsize=13,
        y=1.01,
    )
    figure.legend(
        handles=[
            Patch(facecolor=CLASS_COLORS[index], label=class_name)
            for index, class_name in enumerate(class_names)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=min(6, len(class_names)),
        frameon=False,
        title="Clase argmax del token",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_experiment_summary(
    path: Path,
    experiment_name: str,
    best_epoch: int,
    validation_metrics: Dict,
    test_metrics: Optional[Dict],
    class_names: Sequence[str],
    split_status: str,
) -> None:
    validation = validation_metrics["overall"]
    lines = [
        f"# {experiment_name}",
        "",
        "## Seleccion del modelo",
        "",
        f"- Mejor epoca: {best_epoch}",
        "- Criterio: menor MAE en regiones de validacion",
        f"- Estado del test: {split_status}",
        "",
        "## Resultados globales",
        "",
        "| Split | MAE | RMSE | Pearson macro | Dominante accuracy |",
        "|---|---:|---:|---:|---:|",
    ]

    def metric_row(name: str, metrics: Dict) -> str:
        overall = metrics["overall"]
        pearson = overall["macro_pearson"]
        pearson_text = "n/a" if pearson is None else f"{pearson:.4f}"
        return (
            f"| {name} | {overall['mae']:.4f} | {overall['rmse']:.4f} | "
            f"{pearson_text} | {overall['dominant_accuracy']:.4f} |"
        )

    lines.append(metric_row("Validation", validation_metrics))
    if test_metrics is not None:
        lines.append(metric_row("Test exploratorio", test_metrics))

    lines.extend(
        [
            "",
            "## Validacion por clase",
            "",
            "| Clase | MAE | RMSE | Pearson | Sesgo |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    validation_rows = {row["class"]: row for row in validation_metrics["per_class"]}
    for class_name in class_names:
        row = validation_rows[class_name]
        pearson = "n/a" if row["pearson"] is None else f"{row['pearson']:.4f}"
        lines.append(
            f"| {class_name} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{pearson} | {row['bias']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Lectura recomendada",
            "",
            "- Use MAE/RMSE para medir cercania numerica de las fracciones.",
            "- Use calibracion para detectar subestimacion de muestras puras o sobreestimacion de ausencias.",
            "- Compare puras contra mixtas: correlacion alta por extremos puede ocultar errores grandes.",
            "- Revise regiones individualmente antes de concluir que el modelo generaliza.",
            "",
            f"MAE de validacion usado para seleccion: {validation['mae']:.6f}.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
