"""Plot E4 test scatter with Bland-Altman residual outliers highlighted."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = PROJECT_ROOT / "outputs/e4/runs/e4_naip_bagged_mlp_v1"


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else None


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float | None]:
    residual = prediction - target
    denominator = float(np.sum((target - target.mean()) ** 2))
    return {
        "n": int(len(target)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "bias": float(np.mean(residual)),
        "r2": None if denominator == 0 else 1.0 - float(np.sum(residual**2)) / denominator,
        "pearson": correlation(target, prediction),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()

    run_dir = resolve(args.run_dir)
    prediction_path = run_dir / "predictions/bagged_mlp_ensemble_test_exploratory.csv"
    source_summary_path = run_dir / "test_exploratory_summary.json"
    output_dir = run_dir / "figures"
    output_path = output_dir / "test_scatter_ensemble_altman.png"
    audit_path = output_dir / "test_scatter_ensemble_altman.json"
    for path in (prediction_path, source_summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    frame = pd.read_csv(
        prediction_path,
        dtype={"tract_geoid": str, "county_geoid": str},
    )
    if len(frame) != 69:
        raise ValueError(f"Se esperaban 69 tractos, se encontraron {len(frame)}")
    target = frame["target"].to_numpy(dtype=np.float64)
    prediction = frame["prediction"].to_numpy(dtype=np.float64)
    residual = prediction - target
    absolute_error = np.abs(residual)
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Se encontraron valores no finitos.")

    # Bland-Altman limits of agreement, using the sample standard deviation.
    bias = float(residual.mean())
    residual_sd = float(residual.std(ddof=1))
    lower_agreement = bias - 1.96 * residual_sd
    upper_agreement = bias + 1.96 * residual_sd
    inlier = (residual >= lower_agreement) & (residual <= upper_agreement)
    outlier = ~inlier
    if int(inlier.sum()) < 3:
        raise ValueError("Muy pocos inliers para ajustar una tendencia.")

    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    full_metrics = source_summary["five_seed_mean_prediction_ensemble"]
    filtered_metrics = regression_metrics(target[inlier], prediction[inlier])
    slope, intercept = np.polyfit(target[inlier], prediction[inlier], deg=1)
    lower = min(0.0, float(target.min()), float(prediction.min()))
    upper = max(float(target.max()), float(prediction.max()))
    padding = max((upper - lower) * 0.07, 0.01)
    limits = (lower - padding, upper + padding)
    line_x = np.linspace(*limits, 200)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#0f172a",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
        }
    )
    fig, ax = plt.subplots(figsize=(9.1, 7.5), constrained_layout=True)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#ffffff")
    ax.fill_between(
        line_x,
        line_x + lower_agreement,
        line_x + upper_agreement,
        color="#94a3b8",
        alpha=0.10,
        label="Acuerdo Bland–Altman (95%)",
        zorder=0,
    )
    ax.plot(
        line_x,
        line_x + lower_agreement,
        color="#64748b",
        linestyle=":",
        linewidth=1.2,
        zorder=1,
    )
    ax.plot(
        line_x,
        line_x + upper_agreement,
        color="#64748b",
        linestyle=":",
        linewidth=1.2,
        zorder=1,
    )
    scatter = ax.scatter(
        target,
        prediction,
        c=absolute_error,
        cmap="viridis",
        s=60,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.65,
        zorder=3,
    )
    if outlier.any():
        ax.scatter(
            target[outlier],
            prediction[outlier],
            marker="X",
            s=145,
            facecolors="none",
            edgecolors="#dc2626",
            linewidths=2.0,
            label=f"Outliers Altman (n={int(outlier.sum())})",
            zorder=5,
        )
    ax.plot(
        line_x,
        line_x,
        linestyle="--",
        linewidth=1.8,
        color="#ef4444",
        label="Predicción ideal (1:1)",
        zorder=2,
    )
    ax.plot(
        line_x,
        slope * line_x + intercept,
        linewidth=2.1,
        color="#2563eb",
        label=f"Tendencia sin outliers (pendiente={slope:.2f})",
        zorder=2,
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, color="#e2e8f0", linewidth=0.8, alpha=0.8, zorder=0)
    ax.set_xlabel("Tasa de pobreza observada (ACS 2022)", fontsize=11)
    ax.set_ylabel("Tasa de pobreza estimada", fontsize=11)
    ax.set_title(
        "Test exploratorio con filtro de outliers Bland–Altman",
        fontsize=15,
        pad=20,
    )
    ax.text(
        0.5,
        1.015,
        "MLP pequeño + bagging · promedio de 5 semillas · 69 tractos",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    metric_text = (
        "Todos los tractos\n"
        f"MAE = {full_metrics['mae']:.3f} · r = {full_metrics['pearson']:.3f}\n\n"
        f"Sin outliers Altman (n={int(inlier.sum())})\n"
        f"MAE = {filtered_metrics['mae']:.3f} · r = {filtered_metrics['pearson']:.3f}\n"
        f"Límites residuales: {lower_agreement:.3f}, {upper_agreement:.3f}"
    )
    ax.text(
        0.035,
        0.965,
        metric_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.4,
        color="#0f172a",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
        zorder=6,
    )
    legend = ax.legend(loc="lower right", frameon=True, fontsize=8.7)
    legend.get_frame().set_edgecolor("#cbd5e1")
    legend.get_frame().set_alpha(0.95)
    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.82, pad=0.025)
    colorbar.set_label("Error absoluto |predicción − observado|", color="#0f172a")
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=args.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)

    audit = {
        "method": "Bland-Altman residual limits of agreement",
        "residual_definition": "prediction - target",
        "residual_standard_deviation_ddof": 1,
        "bias": bias,
        "lower_limit_1_96sd": lower_agreement,
        "upper_limit_1_96sd": upper_agreement,
        "inliers": int(inlier.sum()),
        "outliers": int(outlier.sum()),
        "outlier_tract_geoids": frame.loc[outlier, "tract_geoid"].astype(str).tolist(),
        "all_points_metrics": {
            key: full_metrics[key]
            for key in ("n", "mae", "rmse", "bias", "r2", "pearson", "spearman")
        },
        "filtered_metrics": filtered_metrics,
        "filtered_trend": {"slope": float(slope), "intercept": float(intercept)},
        "interpretation": (
            "Outliers remain visible and are excluded only from the blue sensitivity "
            "trend and filtered descriptive metrics."
        ),
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(output_path)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
