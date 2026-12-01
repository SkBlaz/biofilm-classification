"""Small, deterministic benchmark reports used by the GUI and CLI pipeline."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

MODEL_DISPLAY_NAMES = {
    "decisiontree": "Decision tree",
    "dummy": "Majority baseline",
    "gridsearch": "KNN grid search",
    "logistic": "Logistic regression",
    "rf": "Random forest",
    "tabicl": "TabICLv2 (CPU)",
    "xgb": "XGBoost",
}

LEGACY_SVD_COMPONENTS = {16, 32, 64, 128, 256, 512}


def ablation_plateau(frame: pd.DataFrame, tolerance: float = 0.01, window: int = 2) -> float | None:
    """Return the first tested subset whose later observed scores stay nearby."""
    if frame.empty or window < 1:
        return None
    ordered = frame.sort_values("top_n").reset_index(drop=True)
    for index in range(len(ordered) - window):
        current = float(ordered.loc[index, "accuracy"])
        later = ordered.loc[index + 1 :, "accuracy"].astype(float)
        if later.max() - current <= tolerance and later.min() >= current - tolerance:
            return float(ordered.loc[index, "top_n"])
    return None


def canonical_model_name(model_name: object) -> str:
    """Return the stable learner key used by current and legacy result files."""
    raw_name = re.sub(r"\s+", " ", str(model_name)).strip()
    lowered = raw_name.lower()
    if lowered in MODEL_DISPLAY_NAMES:
        return lowered
    if "randomforestclassifier" in lowered:
        return "rf"
    if "dummyclassifier" in lowered:
        return "dummy"
    if "decisiontreeclassifier" in lowered:
        return "decisiontree"
    if "logisticregression" in lowered:
        return "logistic"
    if "xgbclassifier" in lowered:
        return "xgb"
    if "gridsearchcv" in lowered or "kneighborsclassifier" in lowered:
        return "gridsearch"
    return raw_name or "model"


def _model_report_name(model_name: object, max_length: int = 80) -> tuple[str, str]:
    """Return readable, filesystem-safe names for current and legacy reports."""
    raw_name = re.sub(r"\s+", " ", str(model_name)).strip() or "model"
    canonical_name = canonical_model_name(raw_name)
    display_name = MODEL_DISPLAY_NAMES.get(canonical_name, raw_name)
    safe_source = canonical_name if canonical_name in MODEL_DISPLAY_NAMES else raw_name
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", safe_source).strip("_") or "model"
    if len(safe_name) > max_length:
        digest = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:12]
        safe_name = f"{safe_name[: max_length - len(digest) - 1].rstrip('_')}_{digest}"
        display_name = f"Legacy model {digest}"
    return display_name, safe_name


def _boolean_values(values: pd.Series) -> pd.Series:
    """Normalize booleans stored by pandas as bools or TSV strings."""
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _preferred_configuration(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the predeclared all-feature configuration without test-score cherry-picking."""
    candidates = frame.copy()
    if "component_setting" in candidates:
        settings = candidates["component_setting"].astype(str).str.strip().str.lower()
        all_features = candidates[settings.isin({"all", "all_columns"})]
        if not all_features.empty:
            return all_features

    if "thr_features" in candidates:
        with_thresholds = candidates[_boolean_values(candidates["thr_features"])]
        if not with_thresholds.empty:
            candidates = with_thresholds

    if "component_setting" in candidates:
        all_features = candidates[candidates["component_setting"].astype(str).str.lower() == "all"]
        if not all_features.empty:
            return all_features

    if "n_components" in candidates:
        all_features = candidates[candidates["n_components"].astype(str).str.lower() == "all"]
        if not all_features.empty:
            return all_features

    if "n_components" not in candidates:
        return candidates
    numeric_components = pd.to_numeric(candidates["n_components"], errors="coerce")
    if numeric_components.notna().any():
        return candidates[numeric_components == numeric_components.max()]
    return candidates


def _configuration_key(row: pd.Series) -> str:
    """Return a distinct key for every preprocessing configuration, including legacy TSVs."""
    explicit = str(row.get("component_setting", "")).strip().lower()
    if explicit and explicit != "nan":
        return explicit
    components = str(row.get("n_components", "unknown")).strip()
    threshold_flag = str(row.get("thr_features", "true")).strip().lower() in {"true", "1", "yes"}
    if components.lower() == "all":
        return "all_columns" if threshold_flag else "threshold_only"
    try:
        numeric_components = int(float(components))
    except ValueError:
        numeric_components = None
    if numeric_components in LEGACY_SVD_COMPONENTS:
        # Older result files ran both threshold-flag values for SVD even though
        # the flag did not alter those arrays. Treat them as one configuration.
        return f"svd_{numeric_components}"
    # Before component_setting was recorded, the all-column and threshold-only
    # endpoints were written as their actual numeric column counts.
    return "all_columns" if threshold_flag else "threshold_only"


def _configuration_display(key: str) -> str:
    if key in {"all", "all_columns"}:
        return "All generated columns"
    if key == "threshold_only":
        return "Threshold-derived features only (subset)"
    match = re.fullmatch(r"svd_(.+?)(?:_(all_columns|threshold_only))?", key)
    if match:
        suffix = "" if match.group(2) in {None, "all_columns"} else " (threshold-derived input)"
        return f"SVD {match.group(1)} components{suffix}"
    return key.replace("_", " ").capitalize()


def _configuration_order(key: str) -> tuple[int, float, str]:
    if key in {"all", "all_columns"}:
        return 0, 0, key
    if key == "threshold_only":
        return 1, 0, key
    match = re.match(r"svd_([0-9.]+)", key)
    return 2, float(match.group(1)) if match else float("inf"), key


def _ranking_features(rankings: pd.DataFrame, top_n: int) -> list[str]:
    feature_column = "feature" if "feature" in rankings.columns else rankings.columns[0]
    score_columns = [column for column in rankings.columns if column != feature_column]
    if not score_columns:
        return []
    return rankings.sort_values(score_columns[0], ascending=False)[feature_column].astype(str).head(top_n).tolist()


def _classification_scope(source: Path) -> tuple[str, str]:
    """Return filename and title labels that keep benchmark variants separate."""
    scope = source.stem.removeprefix("classification_")
    if scope in {"", "classification"}:
        return "", "All generated columns"
    safe_scope = re.sub(r"[^A-Za-z0-9_-]+", "_", scope).strip("_")
    display_scope = {
        "all": "All generated columns",
        "no_counts_features": "Without count-derived columns",
    }.get(scope, scope.replace("_", " ").capitalize())
    return f"{safe_scope}_", display_scope


def write_confusion_matrices(classification_file: str | Path, output_dir: str | Path) -> list[Path]:
    """Write matrices for each learner's predeclared all-feature evaluation."""
    source = Path(classification_file)
    if not source.is_file():
        return []
    frame = pd.read_csv(source, sep="\t")
    required = {"model", "test_set", "predicted_set", "accuracy"}
    if not required.issubset(frame.columns):
        return []
    frame = frame[frame["predicted_set"].fillna("").astype(str).str.len() > 0].copy()
    if frame.empty:
        return []
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    scope_prefix, scope_display = _classification_scope(source)
    outputs: list[Path] = []
    frame["canonical_model"] = frame["model"].map(canonical_model_name)
    for model_name, model_frame in frame.groupby("canonical_model", sort=True):
        selected = _preferred_configuration(model_frame)
        true_values = [value for values in selected["test_set"] for value in str(values).split(",")]
        predictions = [value for values in selected["predicted_set"] for value in str(values).split(",")]
        if len(true_values) != len(predictions):
            continue
        labels = sorted(set(true_values) | set(predictions))
        matrix = confusion_matrix(true_values, predictions, labels=labels)
        display_name, safe_name = _model_report_name(model_name)
        table = pd.DataFrame(matrix, index=labels, columns=labels)
        table.index.name = "true"
        report_stem = f"confusion_matrix_{scope_prefix}{safe_name}"
        table.to_csv(destination / f"{report_stem}.tsv", sep="\t")
        row_totals = table.sum(axis=1).replace(0, np.nan)
        normalized_table = table.div(row_totals, axis=0).fillna(0.0)
        normalized_table.index.name = "true"
        normalized_table.to_csv(destination / f"{report_stem}_normalized.tsv", sep="\t")
        plt.figure(figsize=(max(5, len(labels) * 1.2), max(4, len(labels) * 0.9)))
        sns.heatmap(normalized_table, annot=True, fmt=".1%", cmap="Blues", cbar=False, vmin=0, vmax=1)
        overall_accuracy = float(np.trace(matrix) / matrix.sum()) if matrix.sum() else float("nan")
        plt.title(f"Held-out confusion matrix: {display_name}\n{scope_display}; accuracy {overall_accuracy:.1%}")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.tight_layout()
        image_path = destination / f"{report_stem}.png"
        plt.savefig(image_path, dpi=180)
        plt.close()
        outputs.append(image_path)
    return outputs


def write_classification_plot(classification_file: str | Path, output_dir: str | Path) -> Path | None:
    """Plot held-out accuracy for current short learner names and legacy estimator strings."""
    source = Path(classification_file)
    if not source.is_file():
        return None
    frame = pd.read_csv(source, sep="\t")
    required = {"model", "n_components", "accuracy"}
    if not required.issubset(frame.columns):
        return None
    frame = frame.copy()
    frame["accuracy"] = pd.to_numeric(frame["accuracy"], errors="coerce")
    frame = frame.dropna(subset=["accuracy"])
    if frame.empty:
        return None
    frame["canonical_model"] = frame["model"].map(canonical_model_name)
    frame["display_model"] = frame["canonical_model"].map(lambda value: MODEL_DISPLAY_NAMES.get(value, value))
    frame["configuration_key"] = frame.apply(_configuration_key, axis=1)
    frame["configuration"] = frame["configuration_key"].map(_configuration_display)
    preferred_order = list(MODEL_DISPLAY_NAMES)
    present = frame["canonical_model"].drop_duplicates().tolist()
    model_order = [MODEL_DISPLAY_NAMES[key] for key in preferred_order if key in present]
    model_order.extend(MODEL_DISPLAY_NAMES.get(key, key) for key in present if key not in preferred_order)
    configuration_keys = sorted(frame["configuration_key"].drop_duplicates(), key=_configuration_order)
    configuration_order = [_configuration_display(key) for key in configuration_keys]

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, max(4.5, len(model_order) * 0.9 + 2)))
    sns.barplot(
        data=frame,
        y="display_model",
        x="accuracy",
        hue="configuration",
        hue_order=configuration_order,
        order=model_order,
        palette="colorblind",
        alpha=0.7,
        capsize=0.15,
    )
    _scope_prefix, scope_display = _classification_scope(source)
    plt.title(f"Held-out classification accuracy — {scope_display}")
    plt.ylabel("")
    plt.xlabel("Held-out accuracy")
    plt.xlim(0, 1)
    plt.legend(title="Configuration", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    plt.tight_layout()
    output = destination / f"{source.stem}.pdf"
    plt.savefig(output, dpi=300)
    plt.close()
    return output


def write_ablation_plot(
    ablation_file: str | Path,
    output_dir: str | Path,
    total_features: int | None = None,
) -> Path | None:
    """Plot every evaluated RF subset and state that counts refer to generated columns."""
    source = Path(ablation_file)
    if not source.is_file():
        return None
    frame = pd.read_csv(source, sep="\t")
    if not {"top_n", "accuracy"}.issubset(frame.columns):
        return None
    frame = frame.copy()
    frame["top_n"] = pd.to_numeric(frame["top_n"], errors="coerce")
    frame["accuracy"] = pd.to_numeric(frame["accuracy"], errors="coerce")
    frame = frame.dropna(subset=["top_n", "accuracy"]).sort_values("top_n")
    if frame.empty:
        return None
    best = frame.loc[frame["accuracy"].idxmax()]
    plateau = ablation_plateau(frame)
    family_aware = "total_feature_families" in frame and frame["total_feature_families"].notna().any()
    if family_aware:
        total_features = int(frame["total_feature_families"].dropna().iloc[0])
    elif total_features is None:
        total_features = (
            int(frame["total_features"].dropna().iloc[0])
            if "total_features" in frame and frame["total_features"].notna().any()
            else int(frame["top_n"].max())
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    sns.lineplot(data=frame, x="top_n", y="accuracy")
    plt.vlines(best["top_n"], 0, best["accuracy"], color="red", linestyle="dashed")
    plt.plot(best["top_n"], best["accuracy"], "ro")
    unit = "feature families" if family_aware else "generated columns"
    if plateau is not None:
        plt.axvline(plateau, color="#356b8c", linestyle="dotted")
        plt.annotate(
            f"Stationary phase begins\n{int(plateau)} tested {unit}",
            xy=(plateau, 0.03),
            xycoords=("data", "axes fraction"),
            xytext=(6, 8),
            textcoords="offset points",
            color="#356b8c",
            fontsize=9,
        )
    selected_columns = (
        f"; {int(best['selected_columns'])} generated columns" if family_aware and pd.notna(best.get("selected_columns")) else ""
    )
    plt.annotate(
        "Highest observed subset (exploratory)\n"
        f"{int(best['top_n'])} of {total_features} {unit}{selected_columns}\n"
        f"Accuracy: {best['accuracy']:.3f}",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        ha="left",
        va="top",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#777777", "alpha": 0.9},
    )
    plt.title("Tuned RF feature-family ablation (exploratory)" if family_aware else "RF feature-subset sensitivity (exploratory)")
    plt.xlabel(
        "Top measurement feature families considered (fold-local RF ranking)"
        if family_aware
        else "Top generated feature columns considered (RF ranking)"
    )
    plt.ylabel(
        "Mean held-out accuracy (same nested evaluation as classification)"
        if family_aware
        else "Mean held-out accuracy for each fixed subset size"
    )
    plt.xlim(left=0)
    plt.ylim(0, 1)
    plt.tight_layout()
    output = destination / "ablation_rf.pdf"
    plt.savefig(output, dpi=300)
    plt.close()
    return output


def write_feature_correlation(
    data_file: str | Path, rankings_file: str | Path, output_dir: str | Path, top_n: int = 20, threshold: float = 0.8
) -> list[Path]:
    """Write a clustered correlation heatmap and connected correlation clusters."""
    data = pd.read_csv(data_file, sep="\t", index_col=0)
    rankings = pd.read_csv(rankings_file, sep="\t")
    features = [feature for feature in _ranking_features(rankings, top_n) if feature in data.columns]
    numeric = data[features].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    if len(numeric.columns) < 2:
        return []
    correlation = numeric.replace([np.inf, -np.inf], np.nan).corr()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    matrix_path = destination / "top_feature_correlation.tsv"
    correlation.to_csv(matrix_path, sep="\t")
    plot_values = correlation.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(plot_values, 1.0)
    plot_correlation = pd.DataFrame(plot_values, index=correlation.index, columns=correlation.columns)
    clustered = sns.clustermap(plot_correlation, cmap="vlag", center=0, vmin=-1, vmax=1, figsize=(12, 10))
    heatmap_path = destination / "top_feature_correlation_clustered.png"
    clustered.savefig(heatmap_path, dpi=180)
    plt.close(clustered.fig)

    parent = {feature: feature for feature in correlation.columns}

    def find(feature: str) -> str:
        while parent[feature] != feature:
            parent[feature] = parent[parent[feature]]
            feature = parent[feature]
        return feature

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left_index, left in enumerate(correlation.columns):
        for right in correlation.columns[left_index + 1 :]:
            if abs(float(correlation.loc[left, right])) > threshold:
                union(left, right)
    clusters: dict[str, list[str]] = {}
    for feature in correlation.columns:
        clusters.setdefault(find(feature), []).append(feature)
    clusters_path = destination / "top_feature_correlation_clusters.txt"
    with clusters_path.open("w", encoding="utf-8") as output:
        output.write(f"Clusters at |r| > {threshold}\n")
        for number, members in enumerate(sorted(clusters.values(), key=lambda values: values[0]), start=1):
            output.write(f"Cluster {number}: {', '.join(members)}\n")
    return [matrix_path, heatmap_path, clusters_path]


def write_feature_boxplots(data_file: str | Path, rankings_file: str | Path, output_dir: str | Path, top_n: int = 10) -> list[Path]:
    """Create class-stratified feature-value boxplots for the top ranked features."""
    data = pd.read_csv(data_file, sep="\t", index_col=0)
    if "label" not in data.columns:
        return []
    rankings = pd.read_csv(rankings_file, sep="\t")
    destination = Path(output_dir) / "feature_values"
    destination.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for feature in _ranking_features(rankings, top_n):
        if feature not in data.columns:
            continue
        numeric_values = pd.to_numeric(data[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        values = pd.DataFrame({"label": data["label"].astype(str), "value": numeric_values}).dropna()
        if values.empty:
            continue
        plt.figure(figsize=(max(6, len(values["label"].unique()) * 1.2), 5))
        sns.boxplot(data=values, x="label", y="value", color="#6c8ebf", showfliers=False)
        sns.stripplot(data=values, x="label", y="value", color="#202b3c", alpha=0.35, size=3)
        means = values.groupby("label", sort=False, as_index=False)["value"].mean()
        sns.scatterplot(data=means, x="label", y="value", color="#f28e2b", marker="D", s=55, label="Mean", zorder=5)
        plt.title(f"{feature} by class")
        plt.xlabel("Class")
        plt.ylabel(feature)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        safe_name = "".join(character if character.isalnum() or character in "-_" else "_" for character in str(feature))
        output = destination / f"{safe_name}.png"
        plt.savefig(output, dpi=180)
        plt.close()
        outputs.append(output)
    return outputs
