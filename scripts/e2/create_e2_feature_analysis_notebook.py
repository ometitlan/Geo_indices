"""Create the E2 feature analysis and classical-baseline notebook."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_e2_feature_analysis_baselines.ipynb"


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


cells = [
    markdown(
        """
        # E2: analisis de features y baselines clasicos

        Este notebook responde cuatro preguntas:

        1. Cuanta supervision existe para cada clase?
        2. Cuantos chips son puros y cuantos contienen mezclas?
        3. Los features DINOv3 separan la clase dominante en regiones no vistas?
        4. Que tan bien recuperan proporciones un modelo lineal y una MLP pequena?

        La unidad experimental es un chip NAIP `224x224` m con un vector objetivo
        de seis proporciones NLCD. Los splits son geograficos: ninguna region se
        comparte entre train, validation y test.

        Los modelos se ajustan exclusivamente con train. Se muestran validation
        y test para entender la transferencia geografica. El test actual debe
        considerarse **exploratorio ya consumido**, porque sus resultados ya se
        observaron en experimentos anteriores. Una afirmacion final necesitara
        un nuevo holdout geografico.
        """
    ),
    markdown(
        """
        ## 0. Dependencias y configuracion

        El notebook usa los features congelados ya extraidos. No carga DINOv3 ni
        vuelve a leer los GeoTIFF.
        """
    ),
    code(
        """
        from pathlib import Path
        import importlib.util
        import json
        import sys
        import time
        import warnings

        REQUIRED = {
            "numpy": "numpy",
            "pandas": "pandas",
            "matplotlib": "matplotlib",
            "sklearn": "scikit-learn",
        }
        missing = [package for module, package in REQUIRED.items() if importlib.util.find_spec(module) is None]
        if missing:
            raise ImportError("Faltan dependencias: " + ", ".join(sorted(missing)))

        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from IPython.display import display
        from sklearn.base import clone
        from sklearn.decomposition import PCA
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            balanced_accuracy_score,
            classification_report,
            f1_score,
        )
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC, LinearSVR
        from sklearn.multioutput import MultiOutputRegressor

        SEED = 42
        PCA_COMPONENTS = 128
        np.random.seed(SEED)
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        plt.style.use("seaborn-v0_8-whitegrid")


        def resolve_project_root() -> Path:
            cwd = Path.cwd().resolve()
            for base in [cwd, *cwd.parents]:
                for candidate in (base, base / "HACK-Spectral-Unmixing"):
                    if (candidate / "data" / "processed" / "e2").exists():
                        return candidate.resolve()
            raise FileNotFoundError(f"No se encontro la raiz del proyecto desde {cwd}")


        PROJECT_ROOT = resolve_project_root()
        MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "e2" / "chips_e2_6class.jsonl"
        FEATURE_DIR = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / "e2"
            / "features"
            / "e2_6class_dinov3_vitl14_enhanced"
        )
        FEATURE_PATH = FEATURE_DIR / "features.npy"
        FEATURE_META_PATH = FEATURE_DIR / "metadata.json"
        SPLIT_CONFIG_PATH = (
            PROJECT_ROOT
            / "outputs"
            / "e2"
            / "runs"
            / "e2_6class_pilot5_seed42"
            / "config.json"
        )
        OUTPUT_DIR = PROJECT_ROOT / "outputs" / "e2" / "notebook_feature_baselines"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        print("python:", sys.executable)
        print("project:", PROJECT_ROOT)
        print("outputs:", OUTPUT_DIR)
        """
    ),
    markdown("## 1. Cargar manifiesto, features y split geografico"),
    code(
        """
        with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]

        with FEATURE_META_PATH.open("r", encoding="utf-8") as handle:
            feature_meta = json.load(handle)

        with SPLIT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            split_config = json.load(handle)

        features = np.load(FEATURE_PATH, mmap_mode="r")
        class_names = list(records[0]["target_names"])
        targets = np.asarray([record["target"] for record in records], dtype=np.float32)

        frame = pd.DataFrame(
            {
                "sample_id": [record["sample_id"] for record in records],
                "region": [record["region"] for record in records],
                "valid_ratio": [record["valid_ratio"] for record in records],
                "row": [record["row"] for record in records],
                "col": [record["col"] for record in records],
            }
        )
        for class_index, class_name in enumerate(class_names):
            frame[class_name] = targets[:, class_index]

        frame["dominant_index"] = targets.argmax(axis=1)
        frame["dominant_class"] = [class_names[index] for index in frame["dominant_index"]]
        frame["max_fraction"] = targets.max(axis=1)
        frame["active_classes_10pct"] = (targets >= 0.10).sum(axis=1)

        assert features.shape[0] == len(records) == len(frame)
        assert features.shape[1] == feature_meta["feature_shape"][1]
        assert np.allclose(targets.sum(axis=1), 1.0, atol=1e-5)
        assert np.isfinite(targets).all()

        print("chips:", f"{len(frame):,}")
        print("regions:", frame["region"].nunique())
        print("features:", features.shape, features.dtype)
        print("classes:", class_names)
        """
    ),
    code(
        """
        val_regions = set(split_config["val_regions"])
        test_regions = set(split_config["test_regions"])
        all_regions = set(frame["region"])
        train_regions = all_regions - val_regions - test_regions

        assert train_regions.isdisjoint(val_regions)
        assert train_regions.isdisjoint(test_regions)
        assert val_regions.isdisjoint(test_regions)

        frame["split"] = np.select(
            [
                frame["region"].isin(val_regions),
                frame["region"].isin(test_regions),
            ],
            ["validation", "test"],
            default="train",
        )

        split_summary = (
            frame.groupby("split", observed=True)
            .agg(chips=("sample_id", "size"), regions=("region", "nunique"))
            .reindex(["train", "validation", "test"])
        )
        split_summary["chip_percent"] = 100 * split_summary["chips"] / len(frame)
        display(split_summary.round(2))

        train_idx = np.flatnonzero(frame["split"].to_numpy() == "train")
        val_idx = np.flatnonzero(frame["split"].to_numpy() == "validation")
        test_idx = np.flatnonzero(frame["split"].to_numpy() == "test")
        """
    ),
    markdown(
        """
        ### Como leer la division de datos

        Cada barra representa un conjunto diferente. Lo importante no es solo
        tener muchos chips: las regiones tambien deben estar separadas.

        - **Train** ensena los patrones al modelo.
        - **Validation** sirve para comparar configuraciones.
        - **Test** se guarda para una unica evaluacion final.

        Como ninguna region aparece en dos conjuntos, el resultado mide si el
        modelo funciona en lugares nuevos, no si memoriza una zona conocida.
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        split_colors = ["#4c78a8", "#f58518", "#54a24b"]

        axes[0].barh(split_summary.index, split_summary["chips"], color=split_colors)
        axes[0].set_title("Cantidad de chips")
        axes[0].set_xlabel("Chips")
        for index, value in enumerate(split_summary["chips"]):
            axes[0].text(value + 120, index, f"{int(value):,}", va="center")

        axes[1].barh(split_summary.index, split_summary["regions"], color=split_colors)
        axes[1].set_title("Regiones independientes")
        axes[1].set_xlabel("Regiones")
        for index, value in enumerate(split_summary["regions"]):
            axes[1].text(value + 0.8, index, str(int(value)), va="center")

        fig.suptitle("Division geografica del experimento")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "geographic_split_overview.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ## 2. Abundancia de clases

        Se muestran tres cantidades distintas:

        - `equivalent_chips`: suma de las fracciones; conserva toda la supervision.
        - `dominant_chips`: chips donde la clase es la fraccion mas grande.
        - `present_10pct`: chips donde ocupa al menos 10% del area.

        Para un problema de unmixing, `equivalent_chips` es mas informativo que
        contar solamente etiquetas dominantes.
        """
    ),
    code(
        """
        abundance_rows = []
        for class_name in class_names:
            values = frame[class_name].to_numpy()
            abundance_rows.append(
                {
                    "class": class_name,
                    "mean_fraction_pct": 100 * values.mean(),
                    "equivalent_chips": values.sum(),
                    "dominant_chips": int((frame["dominant_class"] == class_name).sum()),
                    "present_10pct": int((values >= 0.10).sum()),
                    "pure_80pct": int((values >= 0.80).sum()),
                }
            )

        abundance = pd.DataFrame(abundance_rows).set_index("class")
        display(abundance.round(2))
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        colors = plt.cm.Set2(np.linspace(0, 1, len(class_names)))

        axes[0].bar(abundance.index, abundance["mean_fraction_pct"], color=colors)
        axes[0].set_ylabel("Fraccion media del dataset (%)")
        axes[0].set_title("Abundancia por area")
        axes[0].tick_params(axis="x", rotation=30)

        width = 0.38
        x = np.arange(len(class_names))
        axes[1].bar(x - width / 2, abundance["dominant_chips"], width, label="dominante", color=colors)
        axes[1].bar(x + width / 2, abundance["pure_80pct"], width, label=">=80% puro", color=colors, alpha=0.65)
        axes[1].set_xticks(x, class_names, rotation=30)
        axes[1].set_ylabel("Numero de chips")
        axes[1].set_title("Dominancia y pureza")
        axes[1].legend(
            handles=[
                Patch(facecolor="#666666", alpha=1.0, label="dominante"),
                Patch(facecolor="#666666", alpha=0.45, label=">=80% puro"),
            ]
        )

        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "class_abundance.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Lectura de la grafica

        El panel izquierdo responde: **si tomamos 100 m2 representativos del
        dataset, cuantos pertenecen a cada clase?** `urban` y
        `low_vegetation` concentran mas de la mitad del area supervisada.

        El panel derecho separa cantidad de ejemplos y calidad de esos ejemplos.
        Una barra clara cercana a la barra oscura significa que la clase tiene
        muchos chips casi puros. `tree` es la clase con menor soporte; por ello
        una metrica global alta puede ocultar errores importantes en arbolado.
        """
    ),
    markdown(
        """
        ## 3. Pureza, mezcla y composicion de los splits

        Un chip **puro** tiene al menos 80% de una sola clase. Un chip
        **mezclado** contiene una combinacion mas equilibrada. Los chips
        mezclados son especialmente importantes porque el objetivo final es
        estimar proporciones, no solamente asignar una etiqueta.
        """
    ),
    code(
        """
        purity_summary = pd.Series(
            {
                "pure_ge_90pct": (frame["max_fraction"] >= 0.90).mean(),
                "pure_ge_80pct": (frame["max_fraction"] >= 0.80).mean(),
                "mixed_lt_80pct": (frame["max_fraction"] < 0.80).mean(),
                "strongly_mixed_lt_60pct": (frame["max_fraction"] < 0.60).mean(),
                "two_or_more_classes_ge_10pct": (frame["active_classes_10pct"] >= 2).mean(),
            },
            name="fraction_of_chips",
        )
        display((100 * purity_summary).round(2).to_frame("percent"))

        pure_count = int((frame["max_fraction"] >= 0.80).sum())
        mixed_count = len(frame) - pure_count
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].pie(
            [pure_count, mixed_count],
            labels=["Puros >=80%", "Mezclados <80%"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#4c78a8", "#f58518"],
            wedgeprops={"width": 0.48, "edgecolor": "white"},
        )
        axes[0].set_title("Que tipo de chips tenemos?")

        for split_name, color in zip(["train", "validation", "test"], ["#4c78a8", "#f58518", "#54a24b"]):
            values = frame.loc[frame["split"] == split_name, "max_fraction"]
            axes[1].hist(
                values,
                bins=np.linspace(0.2, 1.0, 25),
                alpha=0.45,
                density=True,
                label=split_name,
                color=color,
            )
        axes[1].axvline(0.8, color="black", linestyle="--", linewidth=1, label="limite puro/mezclado")
        axes[1].set_xlabel("Proporcion de la clase mayoritaria")
        axes[1].set_ylabel("Frecuencia relativa")
        axes[1].set_title("Pureza en cada conjunto")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "purity_by_split.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Lectura de la grafica

        Aproximadamente **82 de cada 100 chips son casi puros**. Esto ayuda a
        reconocer clases, pero deja menos ejemplos para aprender mezclas finas.

        En el histograma, valores cerca de `1.0` representan chips dominados por
        una clase; valores alejados de `1.0` representan mezclas. Las tres curvas
        tienen una forma razonablemente similar, de modo que validation no esta
        compuesto exclusivamente por casos faciles o dificiles.
        """
    ),
    code(
        """
        split_composition = (
            frame.groupby("split", observed=True)[class_names]
            .mean()
            .reindex(["train", "validation", "test"])
        )
        display((100 * split_composition).round(2).rename_axis("split"))

        fig, ax = plt.subplots(figsize=(11, 4.2))
        left = np.zeros(len(split_composition))
        for class_name, color in zip(class_names, colors):
            values = split_composition[class_name].to_numpy()
            bars = ax.barh(split_composition.index, values, left=left, label=class_name, color=color)
            for row, (bar, value) in enumerate(zip(bars, values)):
                if value >= 0.06:
                    ax.text(
                        left[row] + value / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{100 * value:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
            left += values
        ax.set_xlim(0, 1)
        ax.set_xlabel("Composicion promedio: cada barra suma 100%")
        ax.set_title("Que clases contiene cada conjunto geografico?")
        ax.legend(ncol=3, bbox_to_anchor=(0.5, -0.23), loc="upper center")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "split_composition.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Lectura de la grafica

        Cada barra es el promedio de todos los chips de un conjunto y suma 100%.
        Las barras no tienen que ser identicas: validation y test contienen
        regiones nuevas. La diferencia mas visible es precisamente la dificultad
        del experimento: el modelo debe transferir a composiciones geograficas
        distintas de las observadas durante entrenamiento.
        """
    ),
    markdown(
        """
        ## 4. Variacion entre regiones

        La evaluacion geografica es exigente porque cada region tiene una mezcla
        distinta. Esta matriz permite detectar regiones casi puras y regiones de
        transicion que aportan la supervision mas util para unmixing.
        """
    ),
    code(
        """
        region_composition = frame.groupby("region")[class_names].mean()
        region_composition["dominant_class"] = region_composition[class_names].idxmax(axis=1)
        region_composition["max_fraction"] = region_composition[class_names].max(axis=1)
        region_composition = region_composition.sort_values(
            ["dominant_class", "max_fraction"], ascending=[True, False]
        )

        fig, ax = plt.subplots(figsize=(10, 15))
        image = ax.imshow(region_composition[class_names].to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(np.arange(len(class_names)), class_names, rotation=30)
        ax.set_yticks(np.arange(len(region_composition)), region_composition.index, fontsize=7)
        ax.set_title("Fraccion media por region")
        fig.colorbar(image, ax=ax, label="Fraccion")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "region_composition_heatmap.png", dpi=160, bbox_inches="tight")
        plt.show()

        print("Regiones mas mezcladas:")
        display(region_composition.nsmallest(12, "max_fraction")[class_names + ["max_fraction"]].round(3))
        """
    ),
    markdown(
        """
        ### Lectura del mapa de calor

        Cada fila es una region y cada columna una clase. Amarillo significa
        mucha presencia y morado poca presencia. Una fila con varios colores
        claros representa una region mezclada y suele aportar informacion mas
        valiosa para estimar proporciones.

        Las regiones casi puras facilitan reconocer extremos; las regiones
        mezcladas permiten aprender transiciones. Necesitamos ambos tipos.
        """
    ),
    markdown(
        """
        ## 5. Diagnostico de los features y PCA

        DINOv3 produce 1,536 numeros por chip. PCA los resume en menos ejes para
        poder visualizarlos. Puntos cercanos representan chips que DINOv3
        considera visualmente parecidos; puntos separados representan apariencias
        distintas.
        """
    ),
    code(
        """
        feature_sample = np.asarray(features[:: max(1, len(features) // 2000)])
        feature_norms = np.linalg.norm(feature_sample, axis=1)
        print("finite:", bool(np.isfinite(feature_sample).all()))
        print("norm min/mean/max:", feature_norms.min(), feature_norms.mean(), feature_norms.max())

        scaler = StandardScaler()
        start = time.perf_counter()
        X_train_scaled = scaler.fit_transform(np.asarray(features[train_idx]))
        X_val_scaled = scaler.transform(np.asarray(features[val_idx]))

        pca = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=SEED)
        X_train = pca.fit_transform(X_train_scaled)
        X_val = pca.transform(X_val_scaled)
        elapsed = time.perf_counter() - start

        print(f"preprocesamiento: {elapsed:.1f} s")
        print(f"varianza explicada con {PCA_COMPONENTS} componentes: {pca.explained_variance_ratio_.sum():.3f}")
        print("train:", X_train.shape, "validation:", X_val.shape)
        """
    ),
    code(
        """
        rng = np.random.default_rng(SEED)
        plot_count = min(3500, len(train_idx))
        selected = rng.choice(len(train_idx), size=plot_count, replace=False)
        dominant_train = frame.iloc[train_idx]["dominant_index"].to_numpy()

        fig, ax = plt.subplots(figsize=(8, 6))
        for class_index, (class_name, color) in enumerate(zip(class_names, colors)):
            mask = dominant_train[selected] == class_index
            ax.scatter(
                X_train[selected[mask], 0],
                X_train[selected[mask], 1],
                s=9,
                alpha=0.45,
                label=class_name,
                color=color,
            )
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.set_title("Features DINOv3: train coloreado por clase dominante")
        ax.legend(markerscale=2, ncol=2)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "feature_pca_dominant.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Lectura de la nube PCA

        No se espera que PCA produzca grupos perfectos porque solo muestra dos
        direcciones de 128. Aun asi, grupos compactos indican que los features
        contienen informacion util.

        Si dos colores se superponen mucho, un clasificador tendra dificultad
        para separarlos. La superposicion entre `low_vegetation`, `crop` y
        `barren` anticipa las confusiones observadas mas adelante.
        """
    ),
    markdown(
        """
        ## 6. Funciones de evaluacion

        Las predicciones de regresion se proyectan al simplex: valores no
        negativos y suma igual a 1. Esto permite comparar modelos con una salida
        fisicamente interpretable.
        """
    ),
    code(
        """
        def project_to_simplex(prediction: np.ndarray) -> np.ndarray:
            clipped = np.clip(np.asarray(prediction, dtype=np.float64), 0.0, None)
            totals = clipped.sum(axis=1, keepdims=True)
            zero_rows = totals[:, 0] <= 1e-12
            if zero_rows.any():
                clipped[zero_rows] = 1.0 / clipped.shape[1]
                totals = clipped.sum(axis=1, keepdims=True)
            return (clipped / totals).astype(np.float32)


        def safe_pearson(actual: np.ndarray, predicted: np.ndarray) -> float:
            if np.std(actual) < 1e-12 or np.std(predicted) < 1e-12:
                return float("nan")
            return float(np.corrcoef(actual, predicted)[0, 1])


        def evaluate_proportions(
            actual: np.ndarray,
            predicted: np.ndarray,
            regions: np.ndarray,
        ) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
            predicted = project_to_simplex(predicted)
            per_class_rows = []
            for index, class_name in enumerate(class_names):
                error = predicted[:, index] - actual[:, index]
                per_class_rows.append(
                    {
                        "class": class_name,
                        "mae": np.abs(error).mean(),
                        "rmse": np.sqrt(np.mean(error**2)),
                        "pearson": safe_pearson(actual[:, index], predicted[:, index]),
                        "bias": error.mean(),
                    }
                )

            sample_metrics = {
                "mae": float(np.abs(predicted - actual).mean()),
                "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
                "pearson": safe_pearson(actual.ravel(), predicted.ravel()),
            }

            region_rows = []
            for region in sorted(set(regions)):
                mask = regions == region
                region_actual = actual[mask].mean(axis=0)
                region_predicted = predicted[mask].mean(axis=0)
                region_rows.append(
                    {
                        "region": region,
                        "mae": np.abs(region_predicted - region_actual).mean(),
                        "rmse": np.sqrt(np.mean((region_predicted - region_actual) ** 2)),
                        "pearson": safe_pearson(region_actual, region_predicted),
                    }
                )

            return sample_metrics, pd.DataFrame(per_class_rows).set_index("class"), pd.DataFrame(region_rows)


        y_train = targets[train_idx]
        y_val = targets[val_idx]
        val_region_array = frame.iloc[val_idx]["region"].to_numpy()
        """
    ),
    markdown(
        """
        ## 7. Baseline constante

        Este modelo no mira los features. Siempre responde con la composicion
        promedio de train. Funciona como una referencia minima: un modelo util
        debe reducir claramente su error.

        Ejemplo: si siempre respondieramos "33% urbano" sin observar la imagen,
        acertariamos algunas veces por casualidad. Los modelos siguientes deben
        demostrar que realmente usan la informacion visual.
        """
    ),
    code(
        """
        train_mean = y_train.mean(axis=0)
        constant_val = np.repeat(train_mean[None, :], len(val_idx), axis=0)
        constant_metrics, constant_per_class, constant_regions = evaluate_proportions(
            y_val, constant_val, val_region_array
        )
        display(pd.Series(constant_metrics, name="constant_train_mean").to_frame())
        """
    ),
    markdown(
        """
        ## 8. SVM lineal: clase dominante

        Esta prueba no resuelve unmixing. Mide si el descriptor global contiene
        suficiente informacion para separar la clase de mayor cobertura en una
        region nunca vista.
        """
    ),
    code(
        """
        dominant_train = frame.iloc[train_idx]["dominant_index"].to_numpy()
        dominant_val = frame.iloc[val_idx]["dominant_index"].to_numpy()

        svm_classifier = LinearSVC(C=1.0, class_weight="balanced", dual=False, random_state=SEED, max_iter=10000)
        start = time.perf_counter()
        svm_classifier.fit(X_train, dominant_train)
        svm_val_pred = svm_classifier.predict(X_val)
        svm_seconds = time.perf_counter() - start

        svm_summary = pd.Series(
            {
                "balanced_accuracy": balanced_accuracy_score(dominant_val, svm_val_pred),
                "macro_f1": f1_score(dominant_val, svm_val_pred, average="macro"),
                "fit_seconds": svm_seconds,
            },
            name="LinearSVC_validation",
        )
        display(svm_summary.to_frame())
        print(classification_report(dominant_val, svm_val_pred, target_names=class_names, zero_division=0))
        """
    ),
    code(
        """
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(
            dominant_val,
            svm_val_pred,
            display_labels=class_names,
            normalize="true",
            cmap="Blues",
            values_format=".2f",
            ax=ax,
        )
        ax.set_title("LinearSVC: matriz normalizada en validation")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "linear_svc_confusion_validation.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Como leer la matriz de confusion

        - Las **filas** son la clase real.
        - Las **columnas** son la prediccion.
        - La diagonal oscura representa aciertos.
        - Los valores fuera de la diagonal muestran con que clase se confunde.

        `urban`, `crop` y `water` presentan diagonales fuertes. En cambio,
        `low_vegetation` se confunde con `crop` y `barren`, mientras que una
        parte importante de `barren` se interpreta como `low_vegetation`.
        Esta figura explica mejor el problema que una sola cifra de accuracy.
        """
    ),
    markdown(
        """
        ## 9. LinearSVR: proporciones

        Se ajusta un regresor lineal independiente por clase. Es un baseline
        rapido para saber cuanto puede recuperarse sin interacciones no lineales.
        """
    ),
    code(
        """
        linear_svr = MultiOutputRegressor(
            LinearSVR(
                C=0.5,
                epsilon=0.02,
                loss="squared_epsilon_insensitive",
                dual=False,
                tol=1e-4,
                max_iter=10000,
                random_state=SEED,
            ),
            n_jobs=-1,
        )
        start = time.perf_counter()
        linear_svr.fit(X_train, y_train)
        linear_svr_val = project_to_simplex(linear_svr.predict(X_val))
        linear_svr_seconds = time.perf_counter() - start

        linear_svr_metrics, linear_svr_per_class, linear_svr_regions = evaluate_proportions(
            y_val, linear_svr_val, val_region_array
        )
        linear_svr_metrics["fit_seconds"] = linear_svr_seconds
        display(pd.Series(linear_svr_metrics, name="LinearSVR_validation").to_frame())
        display(linear_svr_per_class.round(4))
        """
    ),
    markdown(
        """
        ## 10. MLP pequena: proporciones

        La MLP opera sobre los componentes PCA, no sobre imagenes. Por eso puede
        entrenarse en CPU en pocos minutos y sirve para explorar arquitectura,
        regularizacion y balance antes de volver al backbone.
        """
    ),
    code(
        """
        mlp = MLPRegressor(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=250,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=15,
            random_state=SEED,
            verbose=False,
        )
        start = time.perf_counter()
        mlp.fit(X_train, y_train)
        mlp_val = project_to_simplex(mlp.predict(X_val))
        mlp_seconds = time.perf_counter() - start

        mlp_metrics, mlp_per_class, mlp_regions = evaluate_proportions(
            y_val, mlp_val, val_region_array
        )
        mlp_metrics["fit_seconds"] = mlp_seconds
        mlp_metrics["iterations"] = mlp.n_iter_
        display(pd.Series(mlp_metrics, name="MLP_validation").to_frame())
        display(mlp_per_class.round(4))
        """
    ),
    markdown(
        """
        ## 11. Comparacion de modelos

        Las metricas principales responden preguntas diferentes:

        - **MAE**: error medio en la proporcion. Menor es mejor. Un MAE de 0.12
          equivale aproximadamente a 12 puntos porcentuales de error por clase.
        - **RMSE**: penaliza mas los errores grandes. Menor es mejor.
        - **Pearson**: indica si el modelo aumenta y disminuye junto con la
          realidad. Mayor es mejor; `1.0` seria una relacion perfecta.
        """
    ),
    code(
        """
        comparison = pd.DataFrame(
            {
                "constant_train_mean": constant_metrics,
                "LinearSVR": linear_svr_metrics,
                "MLP": mlp_metrics,
            }
        ).T
        display(comparison.round(4))

        per_class_comparison = pd.concat(
            {
                "constant": constant_per_class,
                "LinearSVR": linear_svr_per_class,
                "MLP": mlp_per_class,
            },
            names=["model", "class"],
        )
        display(per_class_comparison.round(4))

        val_purity = frame.iloc[val_idx]["max_fraction"].to_numpy()
        prediction_by_model = {
            "constant": constant_val,
            "LinearSVR": linear_svr_val,
            "MLP": mlp_val,
        }
        purity_masks = {
            "all": np.ones(len(val_idx), dtype=bool),
            "pure_ge_80pct": val_purity >= 0.80,
            "mixed_lt_80pct": val_purity < 0.80,
            "strongly_mixed_lt_60pct": val_purity < 0.60,
        }
        purity_rows = []
        for model_name, prediction in prediction_by_model.items():
            for subset_name, mask in purity_masks.items():
                if not mask.any():
                    continue
                subset_metrics, _, _ = evaluate_proportions(
                    y_val[mask],
                    prediction[mask],
                    val_region_array[mask],
                )
                purity_rows.append(
                    {
                        "model": model_name,
                        "subset": subset_name,
                        "chips": int(mask.sum()),
                        **subset_metrics,
                    }
                )
        purity_comparison = pd.DataFrame(purity_rows).set_index(["model", "subset"])
        display(purity_comparison.round(4))

        validation_report = {
            "split": "validation",
            "n_train": int(len(train_idx)),
            "n_validation": int(len(val_idx)),
            "pca_components": PCA_COMPONENTS,
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "svm_dominant_class": svm_summary.to_dict(),
            "proportion_models": comparison.to_dict(orient="index"),
            "per_class": per_class_comparison.reset_index().to_dict(orient="records"),
            "by_purity": purity_comparison.reset_index().to_dict(orient="records"),
        }


        def json_safe(value):
            if isinstance(value, dict):
                return {key: json_safe(item) for key, item in value.items()}
            if isinstance(value, list):
                return [json_safe(item) for item in value]
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not np.isfinite(value):
                return None
            return value


        report_path = OUTPUT_DIR / "validation_metrics.json"
        report_path.write_text(json.dumps(json_safe(validation_report), indent=2), encoding="utf-8")
        print("reporte:", report_path)
        """
    ),
    markdown(
        """
        ### Resumen visual de modelos

        En el panel izquierdo una barra mas corta es mejor. En el derecho una
        barra mas larga es mejor. La referencia constante debe quedar claramente
        por debajo de los modelos que usan features.
        """
    ),
    code(
        """
        model_order = ["constant_train_mean", "LinearSVR", "MLP"]
        model_labels = ["Promedio constante", "LinearSVR", "MLP"]
        model_colors = ["#9d9d9d", "#4c78a8", "#f58518"]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        mae_values = comparison.loc[model_order, "mae"].to_numpy()
        pearson_values = comparison.loc[model_order, "pearson"].to_numpy()

        axes[0].barh(model_labels, mae_values, color=model_colors)
        axes[0].invert_yaxis()
        axes[0].set_title("Error medio (MAE)")
        axes[0].set_xlabel("Menor es mejor")
        for index, value in enumerate(mae_values):
            axes[0].text(value + 0.005, index, f"{value:.3f}", va="center")

        axes[1].barh(model_labels, pearson_values, color=model_colors)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, 1)
        axes[1].set_title("Seguimiento de la variacion (Pearson)")
        axes[1].set_xlabel("Mayor es mejor")
        for index, value in enumerate(pearson_values):
            axes[1].text(value + 0.02, index, f"{value:.3f}", va="center")

        fig.suptitle("Los features aportan informacion frente al promedio constante")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "model_overall_comparison.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Interpretacion

        Tanto LinearSVR como MLP reducen aproximadamente a la mitad el error del
        promedio constante. La MLP obtiene un MAE ligeramente menor, pero
        LinearSVR conserva una correlacion algo mayor. La diferencia es pequena:
        todavia no existe un ganador absoluto.
        """
    ),
    markdown(
        """
        ### Rendimiento por clase

        Las siguientes barras muestran donde funciona cada modelo. Para MAE,
        barras cortas son mejores. Para Pearson, barras largas son mejores.
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        x = np.arange(len(class_names))
        width = 0.36

        axes[0].bar(
            x - width / 2,
            linear_svr_per_class.loc[class_names, "mae"],
            width,
            label="LinearSVR",
            color="#4c78a8",
        )
        axes[0].bar(
            x + width / 2,
            mlp_per_class.loc[class_names, "mae"],
            width,
            label="MLP",
            color="#f58518",
        )
        axes[0].set_xticks(x, class_names, rotation=30)
        axes[0].set_ylabel("MAE")
        axes[0].set_title("Error por clase: menor es mejor")
        axes[0].legend()

        axes[1].bar(
            x - width / 2,
            linear_svr_per_class.loc[class_names, "pearson"],
            width,
            label="LinearSVR",
            color="#4c78a8",
        )
        axes[1].bar(
            x + width / 2,
            mlp_per_class.loc[class_names, "pearson"],
            width,
            label="MLP",
            color="#f58518",
        )
        axes[1].set_xticks(x, class_names, rotation=30)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Pearson")
        axes[1].set_title("Seguimiento por clase: mayor es mejor")
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "model_per_class_comparison.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Interpretacion por clase

        `urban` es la clase mas estable. `water` tambien sigue bien la variacion,
        aunque ambos modelos tienden a subestimarla. `barren` y
        `low_vegetation` son los principales cuellos de botella: sus apariencias
        cambian mucho entre regiones y se solapan con otras coberturas.
        """
    ),
    markdown(
        """
        ### Casos puros frente a casos mezclados

        Esta es la comparacion mas cercana al objetivo de unmixing. Separamos
        chips casi dominados por una clase de chips donde varias clases comparten
        el area.
        """
    ),
    code(
        """
        subset_order = ["pure_ge_80pct", "mixed_lt_80pct", "strongly_mixed_lt_60pct"]
        subset_labels = ["Puros >=80%", "Mezclados <80%", "Muy mezclados <60%"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        x = np.arange(len(subset_order))
        width = 0.36

        for offset, model_name, color in [
            (-width / 2, "LinearSVR", "#4c78a8"),
            (width / 2, "MLP", "#f58518"),
        ]:
            model_rows = purity_comparison.loc[model_name]
            axes[0].bar(
                x + offset,
                model_rows.loc[subset_order, "mae"],
                width,
                label=model_name,
                color=color,
            )
            axes[1].bar(
                x + offset,
                model_rows.loc[subset_order, "pearson"],
                width,
                label=model_name,
                color=color,
            )

        axes[0].set_xticks(x, subset_labels, rotation=20)
        axes[0].set_ylabel("MAE")
        axes[0].set_title("Error: menor es mejor")
        axes[0].legend()

        axes[1].set_xticks(x, subset_labels, rotation=20)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Pearson")
        axes[1].set_title("Seguimiento: mayor es mejor")
        axes[1].legend()

        fig.suptitle("Que ocurre cuando el chip contiene mezclas?")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "pure_vs_mixed_comparison.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Interpretacion de mezclas

        La MLP funciona mejor en chips casi puros, pero pierde mas correlacion
        cuando las clases se mezclan. LinearSVR mantiene un comportamiento mas
        estable en los casos mezclados. Por ahora, LinearSVR es el baseline mas
        prudente para estudiar unmixing, aunque la MLP tenga menor MAE global.
        """
    ),
    code(
        """
        fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
        for class_index, (class_name, ax) in enumerate(zip(class_names, axes.ravel())):
            ax.scatter(y_val[:, class_index], mlp_val[:, class_index], s=12, alpha=0.35, color=colors[class_index])
            ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
            ax.set_title(f"{class_name} | r={mlp_per_class.loc[class_name, 'pearson']:.2f}")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
        fig.supxlabel("Fraccion real")
        fig.supylabel("Fraccion predicha por MLP")
        fig.suptitle("MLP en regiones de validation", y=1.01)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "mlp_validation_scatter.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Como leer los diagramas real vs. predicho

        Cada punto es un chip. La linea diagonal representa una prediccion
        perfecta. Puntos debajo de la linea indican subestimacion y puntos encima
        indican sobreestimacion.

        La nube de `urban` sigue bien la diagonal. En `water` aparecen muchos
        puntos debajo, confirmando subestimacion. `barren` y `low_vegetation`
        presentan dispersion amplia, por lo que necesitan mejores ejemplos o
        informacion espacial mas local.
        """
    ),
    code(
        """
        region_comparison = (
            constant_regions.set_index("region")[["mae"]]
            .rename(columns={"mae": "constant_mae"})
            .join(linear_svr_regions.set_index("region")[["mae"]].rename(columns={"mae": "linear_svr_mae"}))
            .join(mlp_regions.set_index("region")[["mae"]].rename(columns={"mae": "mlp_mae"}))
            .sort_values("mlp_mae", ascending=False)
        )
        display(region_comparison.round(4))

        ax = region_comparison.sort_values("mlp_mae").plot(
            kind="barh",
            figsize=(10, 5.5),
            color=["#9d9d9d", "#4c78a8", "#f58518"],
        )
        ax.set_xlabel("MAE sobre composicion media regional")
        ax.set_title("En que regiones nuevas funciona mejor?")
        ax.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "validation_region_mae.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Interpretacion por region

        Una barra corta significa que la composicion promedio de esa region se
        recupero bien. Las regiones urbanas de Boston y Salt Lake City son
        relativamente faciles. Bingham Mine y Great Salt Lake son mas dificiles,
        lo que coincide con los problemas observados en `barren` y mezclas de
        agua con suelo.
        """
    ),
    markdown(
        """
        ## 12. Desempeno en test geografico

        Test contiene ocho regiones diferentes de train y validation. Los
        modelos siguientes son exactamente los mismos: scaler, PCA y modelos
        fueron ajustados solo con train. Por tanto, validation y test pueden
        compararse como dos grupos distintos de regiones no vistas.

        **Advertencia metodologica:** este test ya se habia observado en el
        piloto DINO anterior. Es util para diagnostico, pero ya no es un holdout
        completamente ciego. Para una conclusion final tendremos que reservar
        nuevas regiones.
        """
    ),
    code(
        """
        X_test_scaled = scaler.transform(np.asarray(features[test_idx]))
        X_test = pca.transform(X_test_scaled)
        y_test = targets[test_idx]
        test_region_array = frame.iloc[test_idx]["region"].to_numpy()
        dominant_test = frame.iloc[test_idx]["dominant_index"].to_numpy()

        svm_test_pred = svm_classifier.predict(X_test)
        svm_test_summary = {
            "balanced_accuracy": float(balanced_accuracy_score(dominant_test, svm_test_pred)),
            "macro_f1": float(f1_score(dominant_test, svm_test_pred, average="macro")),
        }

        constant_test = np.repeat(train_mean[None, :], len(test_idx), axis=0)
        linear_svr_test = project_to_simplex(linear_svr.predict(X_test))
        mlp_test = project_to_simplex(mlp.predict(X_test))

        constant_test_metrics, constant_test_per_class, constant_test_regions = evaluate_proportions(
            y_test, constant_test, test_region_array
        )
        linear_svr_test_metrics, linear_svr_test_per_class, linear_svr_test_regions = evaluate_proportions(
            y_test, linear_svr_test, test_region_array
        )
        mlp_test_metrics, mlp_test_per_class, mlp_test_regions = evaluate_proportions(
            y_test, mlp_test, test_region_array
        )

        test_comparison = pd.DataFrame(
            {
                "constant_train_mean": constant_test_metrics,
                "LinearSVR": linear_svr_test_metrics,
                "MLP": mlp_test_metrics,
            }
        ).T
        display(pd.Series(svm_test_summary, name="LinearSVC_test").to_frame())
        display(test_comparison.round(4))
        """
    ),
    markdown(
        """
        ### Validation frente a test

        Si los resultados son similares, la conclusion es estable entre dos
        grupos de regiones nuevas. Si test cae mucho, las decisiones tomadas con
        validation no transfieren bien.
        """
    ),
    code(
        """
        split_model_rows = []
        for split_name, metrics_by_model in [
            (
                "validation",
                {
                    "Promedio constante": constant_metrics,
                    "LinearSVR": linear_svr_metrics,
                    "MLP": mlp_metrics,
                },
            ),
            (
                "test",
                {
                    "Promedio constante": constant_test_metrics,
                    "LinearSVR": linear_svr_test_metrics,
                    "MLP": mlp_test_metrics,
                },
            ),
        ]:
            for model_name, metrics in metrics_by_model.items():
                split_model_rows.append({"split": split_name, "model": model_name, **metrics})
        split_model_comparison = pd.DataFrame(split_model_rows)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        model_display_order = ["Promedio constante", "LinearSVR", "MLP"]
        x = np.arange(len(model_display_order))
        width = 0.36
        for offset, split_name, color in [
            (-width / 2, "validation", "#f58518"),
            (width / 2, "test", "#54a24b"),
        ]:
            rows = split_model_comparison.set_index(["split", "model"]).loc[split_name]
            axes[0].bar(
                x + offset,
                rows.loc[model_display_order, "mae"],
                width,
                label=split_name,
                color=color,
            )
            axes[1].bar(
                x + offset,
                rows.loc[model_display_order, "pearson"],
                width,
                label=split_name,
                color=color,
            )

        axes[0].set_xticks(x, model_display_order, rotation=15)
        axes[0].set_ylabel("MAE")
        axes[0].set_title("Error: menor es mejor")
        axes[0].legend()
        axes[1].set_xticks(x, model_display_order, rotation=15)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Pearson")
        axes[1].set_title("Seguimiento: mayor es mejor")
        axes[1].legend()
        fig.suptitle("Los mismos modelos en validation y test geografico")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "validation_vs_test_models.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Resultado de test por clase

        Esta figura evita que una buena metrica global oculte una clase mala.
        Para MAE, menor es mejor. Para Pearson, mayor es mejor.
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        x = np.arange(len(class_names))
        width = 0.36
        axes[0].bar(
            x - width / 2,
            linear_svr_test_per_class.loc[class_names, "mae"],
            width,
            label="LinearSVR",
            color="#4c78a8",
        )
        axes[0].bar(
            x + width / 2,
            mlp_test_per_class.loc[class_names, "mae"],
            width,
            label="MLP",
            color="#f58518",
        )
        axes[0].set_xticks(x, class_names, rotation=30)
        axes[0].set_ylabel("MAE")
        axes[0].set_title("Test: error por clase")
        axes[0].legend()

        axes[1].bar(
            x - width / 2,
            linear_svr_test_per_class.loc[class_names, "pearson"],
            width,
            label="LinearSVR",
            color="#4c78a8",
        )
        axes[1].bar(
            x + width / 2,
            mlp_test_per_class.loc[class_names, "pearson"],
            width,
            label="MLP",
            color="#f58518",
        )
        axes[1].set_xticks(x, class_names, rotation=30)
        axes[1].set_ylim(-0.1, 1)
        axes[1].set_ylabel("Pearson")
        axes[1].set_title("Test: seguimiento por clase")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "test_model_per_class.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Test en chips puros y mezclados

        Esta separacion muestra si un buen resultado proviene solamente de los
        extremos `0` y `1`, o si el modelo tambien estima composiciones
        intermedias.
        """
    ),
    code(
        """
        test_purity = frame.iloc[test_idx]["max_fraction"].to_numpy()
        test_purity_masks = {
            "pure_ge_80pct": test_purity >= 0.80,
            "mixed_lt_80pct": test_purity < 0.80,
            "strongly_mixed_lt_60pct": test_purity < 0.60,
        }
        test_predictions = {"LinearSVR": linear_svr_test, "MLP": mlp_test}
        test_purity_rows = []
        for model_name, prediction in test_predictions.items():
            for subset_name, mask in test_purity_masks.items():
                subset_metrics, _, _ = evaluate_proportions(
                    y_test[mask], prediction[mask], test_region_array[mask]
                )
                test_purity_rows.append(
                    {
                        "model": model_name,
                        "subset": subset_name,
                        "chips": int(mask.sum()),
                        **subset_metrics,
                    }
                )
        test_purity_comparison = pd.DataFrame(test_purity_rows).set_index(["model", "subset"])
        display(test_purity_comparison.round(4))

        subset_order = ["pure_ge_80pct", "mixed_lt_80pct", "strongly_mixed_lt_60pct"]
        subset_labels = ["Puros >=80%", "Mezclados <80%", "Muy mezclados <60%"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        x = np.arange(len(subset_order))
        width = 0.36
        for offset, model_name, color in [
            (-width / 2, "LinearSVR", "#4c78a8"),
            (width / 2, "MLP", "#f58518"),
        ]:
            rows = test_purity_comparison.loc[model_name]
            axes[0].bar(x + offset, rows.loc[subset_order, "mae"], width, label=model_name, color=color)
            axes[1].bar(
                x + offset,
                rows.loc[subset_order, "pearson"],
                width,
                label=model_name,
                color=color,
            )
        axes[0].set_xticks(x, subset_labels, rotation=20)
        axes[0].set_ylabel("MAE")
        axes[0].set_title("Test: error por nivel de mezcla")
        axes[0].legend()
        axes[1].set_xticks(x, subset_labels, rotation=20)
        axes[1].set_ylim(-0.1, 1)
        axes[1].set_ylabel("Pearson")
        axes[1].set_title("Test: seguimiento por nivel de mezcla")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "test_pure_vs_mixed.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Real frente a predicho en test

        Pearson puede verse alto si el modelo separa correctamente los extremos,
        incluso cuando las proporciones estan lejos de la diagonal. Por eso esta
        grafica debe leerse junto con MAE y sesgo.
        """
    ),
    code(
        """
        fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
        for class_index, (class_name, ax) in enumerate(zip(class_names, axes.ravel())):
            ax.scatter(
                y_test[:, class_index],
                mlp_test[:, class_index],
                s=12,
                alpha=0.35,
                color=colors[class_index],
            )
            ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
            pearson = mlp_test_per_class.loc[class_name, "pearson"]
            mae = mlp_test_per_class.loc[class_name, "mae"]
            ax.set_title(f"{class_name} | r={pearson:.2f} | MAE={mae:.2f}")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
        fig.supxlabel("Fraccion real")
        fig.supylabel("Fraccion predicha por MLP")
        fig.suptitle("MLP en regiones de test", y=1.01)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "mlp_test_scatter.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    markdown(
        """
        ### Error por region de test

        Permite saber si el promedio global esta dominado por regiones faciles.
        Una barra corta significa mejor reconstruccion de la composicion regional.
        """
    ),
    code(
        """
        test_region_comparison = (
            constant_test_regions.set_index("region")[["mae"]]
            .rename(columns={"mae": "constant_mae"})
            .join(
                linear_svr_test_regions.set_index("region")[["mae"]]
                .rename(columns={"mae": "linear_svr_mae"})
            )
            .join(
                mlp_test_regions.set_index("region")[["mae"]]
                .rename(columns={"mae": "mlp_mae"})
            )
            .sort_values("mlp_mae")
        )
        display(test_region_comparison.round(4))
        ax = test_region_comparison.plot(
            kind="barh",
            figsize=(10, 5.5),
            color=["#9d9d9d", "#4c78a8", "#f58518"],
        )
        ax.set_xlabel("MAE sobre composicion media regional")
        ax.set_title("Test: desempeno en cada region nueva")
        ax.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "test_region_mae.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
    ),
    code(
        """
        test_report = {
            "status": "exploratory_consumed_holdout",
            "trained_on": "train_only",
            "n_test": int(len(test_idx)),
            "regions": sorted(test_regions),
            "svm_dominant_class": svm_test_summary,
            "proportion_models": test_comparison.to_dict(orient="index"),
            "per_class": pd.concat(
                {"LinearSVR": linear_svr_test_per_class, "MLP": mlp_test_per_class},
                names=["model", "class"],
            ).reset_index().to_dict(orient="records"),
            "by_purity": test_purity_comparison.reset_index().to_dict(orient="records"),
            "by_region": test_region_comparison.reset_index().to_dict(orient="records"),
        }
        test_report_path = OUTPUT_DIR / "test_metrics.json"
        test_report_path.write_text(json.dumps(json_safe(test_report), indent=2), encoding="utf-8")
        print("reporte test:", test_report_path)
        """
    ),
    markdown(
        """
        ## Lectura recomendada

        - Si `LinearSVC` es fuerte pero los regresores fallan, los features
          distinguen clases puras pero no codifican bien las mezclas.
        - Si MLP mejora claramente a LinearSVR, existen relaciones no lineales
          utiles en el descriptor global.
        - Si ambos fallan sobre chips mezclados, aumentar ventanas superpuestas
          no corrige por si solo la supervision. La siguiente mejora debe
          conservar tokens espaciales y construir objetivos locales.
        - Las clases con pocos `equivalent_chips` o pocas regiones independientes
          requieren mas geografia, no solamente mas ventanas vecinas.
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Agro ViT (pytorch)",
            "language": "python",
            "name": "agro-pytorch",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NOTEBOOK_PATH.write_text(
    json.dumps(notebook, ensure_ascii=True, indent=1) + "\n",
    encoding="utf-8",
)
print(NOTEBOOK_PATH)
