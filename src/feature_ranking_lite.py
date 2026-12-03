import argparse
import gc
import json
import logging
import os
import re
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn import tree
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import DataConversionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

try:
    from benchmark_outputs import write_confusion_matrices, write_feature_boxplots, write_feature_correlation
    from cv_planning import get_adaptive_cv
    from feature_taxonomy import is_threshold_derived_feature
    from input_validation import METADATA_COLUMNS, read_feature_table
    from tabicl_learner import LEARNER as TABICL
    from tabicl_learner import MISSING_VALUE, MicroICSTabICL, fill_missing, numeric_features, verified_checkpoint
except ImportError:  # Package import from the repository root.
    from .benchmark_outputs import write_confusion_matrices, write_feature_boxplots, write_feature_correlation
    from .cv_planning import get_adaptive_cv
    from .feature_taxonomy import is_threshold_derived_feature
    from .input_validation import METADATA_COLUMNS, read_feature_table
    from .tabicl_learner import LEARNER as TABICL
    from .tabicl_learner import MISSING_VALUE, MicroICSTabICL, fill_missing, numeric_features, verified_checkpoint

warnings.simplefilter(action="ignore", category=DataConversionWarning)

try:
    from tpot import TPOTClassifier

    TPOT_AVAILABLE = False
except ImportError:
    TPOT_AVAILABLE = False
    TPOTClassifier = None

try:
    from autogluon.tabular import TabularPredictor

    AUTOGLUON_AVAILABLE = False
except ImportError:
    AUTOGLUON_AVAILABLE = False
    TabularPredictor = None

if not TPOT_AVAILABLE or not AUTOGLUON_AVAILABLE:
    print("Skipping tpot and autogluon, uncomment to enable (takes a lot of time)")


parameters = {
    "n_neighbors": [3, 5, 7, 11, 15, 21, 31],
    "metric": ["euclidean", "manhattan"],
    "weights": ["uniform", "distance"],
}


logging.basicConfig(format="%(asctime)s %(message)s", level=logging.DEBUG)
logger = logging.getLogger(__name__)
np.random.seed(123)

PARALLELISM = -1
PARTIAL_CACHE_VERSION = 6
PROGRESS_PREFIX = "MICROICS_PROGRESS "

RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": np.arange(10, 101, 10),
    "max_features": ["sqrt", "log2", 0.1, 0.2, 0.3],
    "max_depth": list(np.arange(5, 31, 5)),
    "min_samples_split": np.arange(2, 21, 2),
    "min_samples_leaf": np.arange(1, 11, 1),
    "bootstrap": [True, False],
    "class_weight": [None, "balanced", "balanced_subsample"],
}


def emit_pipeline_progress(phase, phase_index, phase_total, completed, total, detail, sub_total=None):
    """Emit a machine-readable progress event while retaining a useful text log."""
    event = {
        "phase": phase,
        "phase_index": phase_index,
        "phase_total": phase_total,
        "completed": completed,
        "total": total,
        "detail": detail,
    }
    if sub_total is not None:
        event["sub_total"] = sub_total
    logger.info("%s%s", PROGRESS_PREFIX, json.dumps(event, separators=(",", ":")))


def search_fit_count(model, n_splits):
    """Return the number of fits that a verbose sklearn search will report."""
    if isinstance(model, RandomizedSearchCV):
        return model.n_iter * n_splits
    if isinstance(model, GridSearchCV):
        return len(ParameterGrid(model.param_grid)) * n_splits
    return 1


def get_benchmark_runtime_config():
    """Return runtime settings for the learning benchmark."""
    if os.getenv("CI", "").lower() == "true":
        return {
            "n_iter": 2,
            "repetitions": 1,
            "n_components": ["all"],
        }
    return {
        "n_iter": 10,
        # Preserve the published benchmark protocol, including its three seeded
        # repetitions, so GUI and command-line results remain comparable.
        "repetitions": 3,
        "n_components": [16, 32, 64, 128, 256, 512, "all"],
    }


def configured_parallelism() -> int:
    """Return the requested worker count for estimators and model searches."""
    return PARALLELISM if PARALLELISM == -1 else max(1, PARALLELISM)


def make_tuned_random_forest(cv, n_iter, search_jobs):
    """Build the tuned RF used by classification and final-model training."""
    return RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=42, n_jobs=1),
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring=make_scorer(f1_score, average="weighted"),
        cv=cv,
        verbose=0,
        random_state=42,
        n_jobs=search_jobs,
        pre_dispatch=search_jobs if search_jobs > 0 else "2*n_jobs",
    )


def benchmark_configurations(component_counts, feature_count, threshold_feature_count):
    """Return the published main-branch preprocessing evaluation sequence."""
    configurations = []
    for count in component_counts:
        if count != "all" and count > feature_count:
            continue
        for threshold_features in (True, False):
            if count == "all":
                setting = "threshold_only" if not threshold_features and threshold_feature_count else "all_columns"
            else:
                setting = f"svd_{count}"
            configurations.append((count, threshold_features, setting))
    return configurations


def partial_evaluation_path(partial_dir, filter_mode, repetition, n_components, thr_features, model_name, fold, replication_unit):
    """Return a cache path specific to the selected evaluation protocol."""
    protocol = f"grouped-{replication_unit}" if replication_unit else "published-main"
    filename = (
        f"v{PARTIAL_CACHE_VERSION}_{filter_mode}_partial_{repetition}_n{n_components}_"
        f"thr{thr_features}_{model_name}_rep{protocol}_fold{fold}.tsv"
    )
    return os.path.join(partial_dir, filename)


def prepare_fold_features(x_train, x_test, n_components, thr_features, thr_indices):
    """Prepare one fold once so every learner reuses the same transformed arrays."""
    if not thr_features and n_components == "all" and len(thr_indices) > 0:
        x_train = x_train[:, thr_indices]
        x_test = x_test[:, thr_indices]

    svd_transformer = None
    if n_components != "all":
        svd_transformer = TruncatedSVD(n_components=int(n_components), n_iter=15, random_state=42).fit(x_train)
        x_train = svd_transformer.transform(x_train)
        x_test = svd_transformer.transform(x_test)

    return x_train, x_test, svd_transformer, x_train.shape[1]


def get_out_dir(sub="ranking_results"):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), sub)


def convert_to_one_hot(x_data: pd.DataFrame):
    """
    Converts every nominal feature x with values {A1, A2, ..., AN} into
    N features.

    :param x_data: data frame to modify
    :return: modified dataframe and feature groups {old name: list of new names, ...}
    """
    categorical_features = list(x_data.select_dtypes(exclude="number").columns)
    numeric_data = x_data.drop(categorical_features, axis=1)
    parts = [numeric_data]
    feature_groups = {col: [col] for col in numeric_data.columns}
    n_rows = x_data.shape[0]
    for c in categorical_features:
        one_hot = pd.get_dummies(x_data[[c]])
        if len(one_hot.columns) < n_rows:
            logger.info(f"Will include categorical {c}")
            parts.append(one_hot)
            feature_groups[c] = list(one_hot.columns)
    return pd.concat(parts, axis=1), feature_groups


class Ranking:
    """
    Superclass of feature ranking methods. Every subclass must implement compute_scores.
    """

    def __init__(self, name):
        self.name = name
        self.features: list[str] | None = None
        self.scores: list[str] | None = None

    def fit(self, xs: pd.DataFrame, y: pd.Series):
        """
        Does some preprocessing (one-hot etc.), computes the scores (needs to be implemented
        in a subclass), and does some paostprocessing - sums up the scores of nominal features
        to obtain the importances of the original features.
        """
        xs, feature_groups = convert_to_one_hot(xs)
        self.features = list(feature_groups)
        self.scores = [0.0 for _ in self.features]
        partial_scores = self.compute_scores(xs, y)
        for i, c_original in enumerate(self.features):
            self.scores[i] = sum(partial_scores[c] for c in feature_groups[c_original])

    def compute_scores(self, xs: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """
        Actually computes the scores for input features ``xs`` and target values ``y``

        :return: a dictionary ``{feature name: feature importance, ...}``
        """
        raise NotImplementedError()

    @property
    def names_and_scores(self):
        return self.features, self.scores


class ForestRanking(Ranking):
    """
    Random forest feature ranking via bagging of 200 trees (by default).
    """

    def __init__(self, n_estimators=200, max_features=1.0):
        super().__init__(f"RandomForest(n={n_estimators}, p={max_features})")
        self.model = RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, random_state=1234)

    def compute_scores(self, xs: pd.DataFrame, y: pd.Series):
        self.model.fit(xs.values, y.values)
        return dict(zip(xs.columns, self.model.feature_importances_))


def load_data(path_to_data: str, *, fixed_missing=False, write_intermediate=True):
    """
    Loads the data into pandas dataframe, replaces nans and infinities
    with something negative and (max of finite) + something, respectively.
    """
    data = read_feature_table(path_to_data).set_index("sampleName")
    if fixed_missing:
        columns = [name for name in data if name not in METADATA_COLUMNS and not name.startswith("Unnamed:")]
        features = numeric_features(data[columns]).replace([np.inf, -np.inf], MISSING_VALUE).fillna(MISSING_VALUE)
        if "label" in data:
            features["label"] = data["label"]
        data = features
    else:
        for c in data.columns:
            if pd.api.types.is_numeric_dtype(data[c]):
                finite = data[c].replace([np.inf, -np.inf], np.nan)
                max_val = finite.max()
                if pd.isna(max_val):
                    data[c] = finite.fillna(-666)
                else:
                    data[c] = data[c].replace([np.inf, -np.inf], [max_val + 3.14, -666]).fillna(-666)
            else:
                data[c] = data[c].fillna("missing")

    if "label" in data.columns:
        missing_label_mask = data["label"].isna() | (data["label"].astype(str).str.strip().str.lower() == "missing")
        if missing_label_mask.any():
            dropped_count = int(missing_label_mask.sum())
            logger.warning(f"Dropping {dropped_count} rows with missing 'label' from {path_to_data}")
            data = data.loc[~missing_label_mask].copy()

    data = data.copy()

    # Using haccs to get poss aggregated ..
    data["noPos"] = ["--".join([j for j in x.split("--") if "pos" not in j]) for x in data.index.values.tolist()]
    # data.index = range(len(data))
    # cols = [x for x in data.columns if x != 'label']
    # fil = {x: 'mean' for x in cols}
    # fil['label'] = 'first'
    # fil['noPos'] = 'first'
    # data = data.groupby('noPos').agg(fil)
    if write_intermediate:
        data.to_csv(path_to_data + "intermediary_aggregated.tsv", sep="\t")
    return data.drop(["noPos"], axis=1)


#    return data


def validate_target_labels(data: pd.DataFrame, target_col: str, source_file: str):
    """Fail early if the supervised target contains missing labels."""
    if target_col not in data.columns:
        raise ValueError(f"Target column '{target_col}' not found in {source_file}. Available columns: {list(data.columns)}")

    target = data[target_col]
    missing_mask = target.isna() | (target.astype(str).str.strip().str.lower() == "missing")
    if missing_mask.any():
        missing_samples = data.index[missing_mask].astype(str).tolist()
        preview = ", ".join(missing_samples[:10])
        more = "" if len(missing_samples) <= 10 else f", ... ({len(missing_samples)} total)"
        raise ValueError(
            f"Target column '{target_col}' in {source_file} contains missing labels for: {preview}{more}. "
            "Fix or remove these rows before training; missing labels must not become a learned class."
        )


def compute_rankings(data: str, path_to_data: str, target_col="label", skip: bool = False, fout: str = "", *, plot_dir=None):
    """
    Computes feature rankings for the data found at ``path_to_data``,
    where the target column is ``target_col``.

    Saves the rankings into files (csv and pdf) to the output directory
    (see ``get_out_dir``).
    """
    validate_target_labels(data, target_col, path_to_data)

    # Handle case where path_to_data has no directory separator
    path_parts = path_to_data.split("/")[:-1]
    if path_parts:
        base_dir = "/".join(path_parts)
    else:
        base_dir = "."  # Current directory if no path is specified
    fout = base_dir + f"/rankings_{target_col}.tsv"
    logger.info(fout)

    output_file = fout

    x_columns = list(filter(lambda c: c != target_col, data.columns))
    x_columns = list(filter(lambda c: c != "Unnamed:", x_columns))
    x_columns = list(filter(lambda c: c != "Unnamed: ", x_columns))
    x_data = data[x_columns]
    y_data = data[target_col]

    if os.path.isfile(output_file):
        logger.info(f"Loading ranking from {output_file}")
        scores_data = pd.read_csv(output_file, sep="\t")
        return x_data, y_data, scores_data

    rf_model = ForestRanking()
    models = [rf_model]

    if skip:
        return x_data, y_data, None
    scores_data = pd.DataFrame(index=x_columns, columns=[model.name for model in models], data=0.0)
    for model in models:
        logger.info(f"Computing rankings for {model} - shape: {x_data.shape}")
        model.fit(x_data, y_data)
        for feature, score in zip(*model.names_and_scores):
            scores_data.at[feature, model.name] = score
    scores_data = scores_data.sort_values(rf_model.name, ascending=False)
    out_dir = plot_dir or get_out_dir()
    os.makedirs(out_dir, exist_ok=True)
    file_appendix = os.path.basename(path_to_data)
    file_appendix = file_appendix[: file_appendix.rfind(".")]
    show_rankings(scores_data, os.path.join(out_dir, f"rankings_{file_appendix}.pdf"))

    logger.info(f"Saving the ranking results to {output_file}")
    scores_data.reset_index().rename(columns={"index": "feature"}).to_csv(output_file, sep="\t", index=False)
    return x_data, y_data, scores_data


def show_rankings(rankings_data: pd.DataFrame, out_file: str):
    """Creates a bar-plot of feature importances and saves it to the output file."""
    ax = rankings_data.plot.bar(rot=90, figsize=(60, 8))
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_file)


def name_manipulator(value: str):
    """
    Extracts (L628, C03, 001, 24) from the names such as

    ``12042023_s_Lm_st_L628_p_C03_pos001_tm_24_ch_Syto9_z_11_`` -> This we deprecated ..

    or

    --> This is theconvention indeed
    ``13042023--s--Lm--st--L628--p--C03--pos001--tm--24--ch--Syto9--z--21``

    Used to compute training/testing examples. This extractor will produce
    optimistic splits (it turns out that the same date for given sev leaks some
    data from, for example, bazenček C03 to bazenček C04).
    """

    return value.split("--")[4]


def name_manipulator_date(value: str):
    """
    Extracts the date and sev from the names as in the ``name_manipulator``.
    This computes better training/test splits.
    """
    return (value[:8], re.search(r"st--([^-_]+)-", value).group(1))


def do_classification_simple(
    X,
    ys,
    path_to_data,
    filter_mode="all",
    save_models=False,
    all_learners=False,
    replication_unit=None,
    learner="rf",
    progress_phase_index=2,
    progress_phase_total=5,
    tabicl_features=None,
    tabicl_svd=False,
):
    tabicl_only = learner == TABICL and not all_learners
    if tabicl_only:
        tabicl_features = X
    tabicl_columns = tabicl_features.columns if tabicl_features is not None else None
    tabicl_values = fill_missing(tabicl_features) if tabicl_features is not None else None
    all_cols = X.columns
    sample_names = X.index.astype(str).tolist()
    thr_indices = np.asarray([enx for enx, column in enumerate(all_cols) if is_threshold_derived_feature(column)])
    X = X.values
    y = pd.Categorical(ys.values).codes
    catmap = dict(zip(y, ys.values))
    upsampling = 1

    # Create tuned RandomForest using RandomizedSearchCV
    # Adapt CV folds and iterations based on dataset and class size
    n_samples = X.shape[0]
    groups = None
    if replication_unit:
        try:
            from input_validation import replication_group
        except ImportError:
            from .input_validation import replication_group
        groups = np.asarray([replication_group(name, replication_unit) for name in sample_names])
    cv_rf, n_splits, min_class_count, cv_strategy, cv_reason = get_adaptive_cv(y, max_splits=5, groups=groups)
    if groups is not None:
        cv_rf = list(cv_rf.split(np.zeros((len(y), 1)), y, groups))
    runtime_config = get_benchmark_runtime_config()
    n_iter = runtime_config["n_iter"]
    logger.info(
        f"Using {n_splits} CV folds and {n_iter} iterations for dataset with {n_samples} samples "
        f"(strategy: {cv_strategy}, minimum class count: {min_class_count}). {cv_reason}"
    )

    search_jobs = configured_parallelism()
    # Parallelize the search, not both levels. Nested ``n_jobs=-1`` caused each
    # outer worker to start another full worker pool for large feature tables.
    tuned_rf = make_tuned_random_forest(cv_rf, n_iter, search_jobs)

    if all_learners:
        models = {
            "dummy": DummyClassifier(),
            "decisiontree": tree.DecisionTreeClassifier(),
            "logistic": LogisticRegression(),
            "rf": tuned_rf,
            "xgb": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=1, objective="binary:logistic", n_jobs=search_jobs),
            "gridsearch": GridSearchCV(
                KNeighborsClassifier(),
                parameters,
                n_jobs=search_jobs,
                pre_dispatch=search_jobs if search_jobs > 0 else "2*n_jobs",
            ),
            #'tpot': TPOTClassifier(generations=5, population_size=20, cv=5, random_state=42, verbosity=2, n_jobs=PARALLELISM, memory='auto'),
        }

        # Add TPOT only if available
        if TPOT_AVAILABLE:
            models["tpot"] = TPOTClassifier(
                generations=5,
                population_size=20,
                cv=5,
                random_state=42,
                verbosity=2,
                n_jobs=PARALLELISM,
                memory="auto",
            )
    elif tabicl_only:
        models = {TABICL: MicroICSTabICL(threads=2 if search_jobs == -1 else min(search_jobs, 2))}
    else:
        # Default behavior: only RandomForest (fast)
        learner_models = {
            "rf": tuned_rf,
            "dummy": DummyClassifier(),
            "decisiontree": tree.DecisionTreeClassifier(),
            "logistic": LogisticRegression(),
            "xgb": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=1, objective="binary:logistic", n_jobs=search_jobs),
            "gridsearch": GridSearchCV(
                KNeighborsClassifier(),
                parameters,
                n_jobs=search_jobs,
                pre_dispatch=search_jobs if search_jobs > 0 else "2*n_jobs",
            ),
        }
        if learner not in learner_models:
            raise ValueError(f"Unsupported learner: {learner}")
        models = {learner: learner_models[learner]}

    # Add autogluon model only if available
    if AUTOGLUON_AVAILABLE and not tabicl_only:
        models["autogluon"] = TabularPredictor(label="label")

    if all_learners and tabicl_values is not None:
        models[TABICL] = MicroICSTabICL(threads=2 if search_jobs == -1 else min(search_jobs, 2))

    outputs = []
    # Handle case where path_to_data has no directory separator
    path_parts = path_to_data.split("/")[:-1]
    if path_parts:
        base_dir = "/".join(path_parts)
    else:
        base_dir = "."  # Current directory if no path is specified
    partial_dir = base_dir + "/partial/"
    if TABICL in models:
        data_hash = joblib.hash((all_cols.tolist(), sample_names, X, y, tabicl_columns.tolist(), tabicl_values))
        partial_dir = os.path.join(base_dir, f"partial_tabicl_{data_hash}")
    if not os.path.isdir(partial_dir):
        os.mkdir(partial_dir)

    # Store CV results to find best hyperparameters for final model training
    cv_results = []
    failed_models = []

    skf, outer_n_splits, outer_min_class_count, outer_cv_strategy, outer_cv_reason = get_adaptive_cv(y, max_splits=3, groups=groups)
    if groups is not None:
        skf = list(skf.split(np.zeros((len(y), 1)), y, groups))
    logger.info(
        f"Outer evaluation uses {outer_n_splits} folds (strategy: {outer_cv_strategy}, "
        f"minimum class count: {outer_min_class_count}). {outer_cv_reason}"
    )

    configurations = benchmark_configurations(runtime_config["n_components"], X.shape[1], len(thr_indices))
    repetitions = runtime_config["repetitions"]
    if tabicl_only:
        repetitions = 1
    configuration_models = {}
    for configuration in configurations:
        components, threshold_features, _ = configuration
        selected = {name: model for name, model in models.items() if name != TABICL}
        if TABICL in models and threshold_features and (components == "all" or (tabicl_svd and components <= tabicl_values.shape[1])):
            selected[TABICL] = models[TABICL]
        if selected:
            configuration_models[configuration] = selected
    evaluation_total = repetitions * outer_n_splits * sum(map(len, configuration_models.values()))
    saved_models = set(models) if save_models else set()
    if filter_mode != "all":
        saved_models.discard(TABICL)
    final_model_total = len(saved_models)
    progress_total = evaluation_total + final_model_total
    progress_completed = 0
    phase_label = "Benchmark all features" if filter_mode == "all" else "Benchmark without count features"
    emit_pipeline_progress(
        phase_label,
        progress_phase_index,
        progress_phase_total,
        progress_completed,
        progress_total,
        f"{phase_label}: planning {evaluation_total} cross-validation evaluations",
    )

    for repetition in range(repetitions):
        for (desc_components, thr_features, component_setting), selected_models in configuration_models.items():
            split_iterator = iter(skf) if groups is not None else skf.split(X, y)
            for i, (train_index, test_index) in enumerate(split_iterator):
                x_train = X[train_index]
                x_test = X[test_index]
                y_train = y[train_index]
                y_test = y[test_index]
                if not tabicl_only:
                    standard_fold = prepare_fold_features(x_train, x_test, desc_components, thr_features, thr_indices)
                if TABICL in selected_models:
                    tabicl_fold = prepare_fold_features(
                        tabicl_values[train_index], tabicl_values[test_index], desc_components, True, thr_indices
                    )

                for model_name, model in selected_models.items():
                    x_train_model, x_test_model, svd_transformer, effective_components = (
                        tabicl_fold if model_name == TABICL else standard_fold
                    )
                    partial_path = partial_evaluation_path(
                        partial_dir,
                        filter_mode,
                        repetition,
                        desc_components,
                        thr_features,
                        model_name,
                        i,
                        replication_unit,
                    )

                    if os.path.isfile(partial_path):
                        emit_pipeline_progress(
                            phase_label,
                            progress_phase_index,
                            progress_phase_total,
                            progress_completed,
                            progress_total,
                            f"{phase_label}: resuming evaluation {progress_completed + 1} of {evaluation_total} ({model_name}, fold {i + 1}/{outer_n_splits})",
                        )
                        with open(partial_path) as f:
                            output = f.read().strip().split("\t")
                        if len(output) == 10:
                            output.append(component_setting)
                        outputs.append(output)
                        if model_name in saved_models:
                            cv_results.append(
                                {
                                    "model_name": model_name,
                                    "repetition": repetition,
                                    "n_components": desc_components,
                                    "thr_features": thr_features,
                                    "fold": i,
                                    "accuracy": float(output[6]),
                                    "svd_transformer": None,
                                }
                            )
                        logger.info(f"Loaded existing partial evaluation from {partial_path}, skipping model evaluation")
                        progress_completed += 1
                        emit_pipeline_progress(
                            phase_label,
                            progress_phase_index,
                            progress_phase_total,
                            progress_completed,
                            progress_total,
                            f"{phase_label}: completed {progress_completed} of {evaluation_total} evaluations",
                        )
                        continue

                    model_for_fold = clone(model)
                    if isinstance(model, RandomizedSearchCV | GridSearchCV):
                        groups_train = groups[train_index] if groups is not None else None
                        cv_inner, n_splits_inner, min_class_count_inner, inner_cv_strategy, inner_cv_reason = get_adaptive_cv(
                            y_train, max_splits=5, groups=groups_train
                        )
                        if groups_train is not None:
                            cv_inner = list(cv_inner.split(np.zeros((len(y_train), 1)), y_train, groups_train))
                        logger.info(
                            f"Using {n_splits_inner} inner CV folds for {model_name} on fold {i} "
                            f"(strategy: {inner_cv_strategy}, minimum class count: {min_class_count_inner}). {inner_cv_reason}"
                        )
                        model_for_fold.set_params(cv=cv_inner)

                    sub_total = (
                        search_fit_count(model_for_fold, n_splits_inner)
                        if isinstance(model_for_fold, RandomizedSearchCV | GridSearchCV)
                        else 1
                    )
                    if isinstance(model_for_fold, RandomizedSearchCV | GridSearchCV):
                        # Per-fit lines make long searches observable. Avoid hundreds of
                        # thousands of lines for an exhaustive grid while still reporting
                        # its exact planned fit count in the structured event below.
                        model_for_fold.set_params(verbose=2 if sub_total <= 1000 else 1)
                    component_label = (
                        f"SVD {desc_components} components"
                        if component_setting.startswith("svd_")
                        else "all generated columns"
                        if component_setting == "all_columns"
                        else "threshold-derived features only (subset)"
                    )
                    emit_pipeline_progress(
                        phase_label,
                        progress_phase_index,
                        progress_phase_total,
                        progress_completed,
                        progress_total,
                        f"{phase_label}: evaluation {progress_completed + 1} of {evaluation_total} — {model_name}, repetition {repetition + 1}/{repetitions}, {component_label}, fold {i + 1}/{outer_n_splits}",
                        sub_total=sub_total,
                    )

                    logger.info(
                        f"Running {desc_components} ({effective_components} features) "
                        f"{' '.join(str(model_for_fold).split())}, fold: {i}, filter mode: {filter_mode}"
                    )

                    model_failed = False
                    if "TabularPredictor" in str(model_for_fold) and AUTOGLUON_AVAILABLE:
                        # if desc_components == "all":
                        #    continue
                        x_train_ag = pd.DataFrame(x_train_model)
                        x_test_ag = pd.DataFrame(x_test_model)
                        y_train_ag = pd.DataFrame(y_train)
                        y_test_ag = pd.DataFrame(y_test)
                        y_train_ag.columns = ["label"]
                        y_test_ag.columns = ["label"]

                        train_data = pd.concat([x_train_ag, y_train_ag], axis=1)
                        test_data = pd.concat([x_test_ag, y_test_ag], axis=1)

                        model_for_fold = TabularPredictor(label="label")
                        predictor = (
                            model_for_fold.fit(train_data, ag_args_fit={"num_cpus": PARALLELISM})
                            if PARALLELISM != -1
                            else model_for_fold.fit(train_data)
                        )
                        # predictor = model.fit(train_data)
                        y_hat = predictor.predict(test_data)
                        acc = accuracy_score(y_test_ag, y_hat)
                        mname = str(model_for_fold)
                        del model_for_fold
                        model_for_fold = mname
                        gc.collect()
                    elif "TabularPredictor" in str(model_for_fold) and not AUTOGLUON_AVAILABLE:
                        # Skip autogluon if not available
                        logger.warning(f"Skipping {model_name} - autogluon not available")
                        continue
                    else:
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                model_for_fold.fit(x_train_model, y_train)
                                y_hat = model_for_fold.predict(x_test_model)
                        except Exception as e:
                            model_failed = True
                            failed_models.append(f"{model_name} fold {i}: {e}")
                            logger.warning(
                                f"Repetition {repetition} with {desc_components} components (THR: {thr_features}) model {model_name} fold {i} raised {e} (filter mode {filter_mode})"
                            )
                            y_hat = np.ones(len(x_test_model))

                        acc = accuracy_score(y_test, y_hat)

                    if model_failed:
                        continue

                    # Store CV results for later use in final model training
                    if model_name in saved_models:
                        cv_results.append(
                            {
                                "model_name": model_name,
                                "repetition": repetition,
                                "n_components": desc_components,
                                "thr_features": thr_features,
                                "fold": i,
                                "accuracy": acc,
                                "svd_transformer": svd_transformer,
                            }
                        )

                    test_map = ",".join([str(catmap[x]) for x in y_test])
                    prediction_map = ",".join([str(catmap.get(int(x), x)) for x in np.asarray(y_hat)])
                    output = [
                        "RESULT",
                        model_name,
                        upsampling,
                        desc_components,
                        effective_components,
                        i,
                        acc,
                        test_map,
                        thr_features,
                        prediction_map,
                        component_setting,
                    ]
                    with open(partial_path, "w") as f:
                        f.write("\t".join([str(x) for x in output]))
                        logger.info(f"Stored partial evaluation to {partial_path}")
                    outputs.append([str(x) for x in output])
                    progress_completed += 1
                    emit_pipeline_progress(
                        phase_label,
                        progress_phase_index,
                        progress_phase_total,
                        progress_completed,
                        progress_total,
                        f"{phase_label}: completed {progress_completed} of {evaluation_total} evaluations",
                    )
    if failed_models:
        details = "; ".join(failed_models[:5])
        logger.error(f"Benchmark incomplete; retaining {partial_dir} for resume. Failures: {details}")
        raise RuntimeError(f"Benchmark incomplete ({len(failed_models)} failed evaluations). Re-run to resume from partial results.")
    if os.path.isdir(partial_dir):
        shutil.rmtree(partial_dir)
        logger.info("All model evaluation complete, deleted partial results")
    dfx = pd.DataFrame(outputs)
    dfx.columns = [
        "tag",
        "model",
        "upsampling",
        "n_components",
        "effective_n_components",
        "fold",
        "accuracy",
        "test_set",
        "thr_features",
        "predicted_set",
        "component_setting",
    ]
    # Handle case where path_to_data has no directory separator
    path_parts = path_to_data.split("/")[:-1]
    if path_parts:
        base_dir = "/".join(path_parts)
    else:
        base_dir = "."  # Current directory if no path is specified
    fout = base_dir + f"/classification_{filter_mode}.tsv"
    dfx = dfx.sort_values(by=["accuracy"])
    dfx.to_csv(fout, sep="\t", index=False)

    logger.info(f"Wrote classification outputs to {fout}")

    # Train final models on all data using best hyperparameters from cross-validation
    if save_models and cv_results:
        logger.info("Training final models on all data using best hyperparameters from cross-validation")

        # Convert cv_results to DataFrame for easier analysis
        cv_df = pd.DataFrame(cv_results)

        # Find best hyperparameters for each model (prioritize 'all' features and thr_features=True)
        best_configs = {}
        for model_name in cv_df["model_name"].unique():
            model_results = cv_df[cv_df["model_name"] == model_name]

            # First try with 'all' features and thr_features=True
            preferred_results = model_results[(model_results["n_components"] == "all") & (model_results["thr_features"])]

            if len(preferred_results) > 0:
                # Use mean accuracy across folds for the preferred configuration
                best_config = preferred_results.groupby(["n_components", "thr_features"])["accuracy"].mean().reset_index()
                best_config = best_config.loc[best_config["accuracy"].idxmax()]
            else:
                # Fall back to best overall configuration
                best_config = model_results.groupby(["n_components", "thr_features"])["accuracy"].mean().reset_index()
                best_config = best_config.loc[best_config["accuracy"].idxmax()]

            best_configs[model_name] = {
                "n_components": best_config["n_components"],
                "thr_features": best_config["thr_features"],
                "accuracy": best_config["accuracy"],
            }

        # Handle case where path_to_data has no directory separator
        path_parts = path_to_data.split("/")[:-1]
        if path_parts:
            base_dir = "/".join(path_parts)
        else:
            base_dir = "."  # Current directory if no path is specified
        models_dir = base_dir + "/models"
        os.makedirs(models_dir, exist_ok=True)

        # Train final models using best configurations on ALL data
        for model_name, config in best_configs.items():
            final_number = progress_completed - evaluation_total + 1
            emit_pipeline_progress(
                phase_label,
                progress_phase_index,
                progress_phase_total,
                progress_completed,
                progress_total,
                f"{phase_label}: fitting final {model_name} model ({final_number} of {final_model_total})",
            )
            logger.info(
                f"Training final {model_name} model with n_components={config['n_components']}, thr_features={config['thr_features']}"
            )

            # Prepare data using the same logic from CV
            X_final = tabicl_values.copy() if model_name == TABICL else X.copy()
            if not config["thr_features"] and config["n_components"] == "all" and len(thr_indices) > 0:
                X_final = X_final[:, thr_indices]

            # Create a fresh model instance
            if model_name in models:
                if model_name == "dummy":
                    final_model = DummyClassifier()
                elif model_name == "decisiontree":
                    final_model = tree.DecisionTreeClassifier()
                elif model_name == "logistic":
                    final_model = LogisticRegression()
                elif model_name == "rf":
                    # Use tuned RandomForest for final model with adaptive CV folds
                    cv_final, n_splits_final, min_class_count_final, final_cv_strategy, final_cv_reason = get_adaptive_cv(y, max_splits=5)
                    n_iter_final = runtime_config["n_iter"]
                    logger.info(
                        f"Using {n_splits_final} CV folds and {n_iter_final} iterations for final model training with {X_final.shape[0]} samples "
                        f"(strategy: {final_cv_strategy}, minimum class count: {min_class_count_final}). {final_cv_reason}"
                    )

                    final_model = make_tuned_random_forest(cv_final, n_iter_final, search_jobs)
                elif model_name == "xgb":
                    final_model = XGBClassifier(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=1,
                        objective="binary:logistic",
                        n_jobs=search_jobs,
                    )
                elif model_name == "gridsearch":
                    cv_final, n_splits_final, min_class_count_final, final_cv_strategy, final_cv_reason = get_adaptive_cv(y, max_splits=5)
                    logger.info(
                        f"Using {n_splits_final} CV folds for final KNN tuning with {X_final.shape[0]} samples "
                        f"(strategy: {final_cv_strategy}, minimum class count: {min_class_count_final}). "
                        f"{final_cv_reason}"
                    )
                    final_model = GridSearchCV(
                        KNeighborsClassifier(),
                        parameters,
                        cv=cv_final,
                        n_jobs=search_jobs,
                        pre_dispatch=search_jobs if search_jobs > 0 else "2*n_jobs",
                        verbose=0,
                    )
                elif model_name == TABICL:
                    final_model = clone(models[model_name])
                elif model_name == "tpot" and TPOT_AVAILABLE:
                    final_model = TPOTClassifier(
                        generations=5,
                        population_size=20,
                        cv=5,
                        random_state=42,
                        verbosity=2,
                        n_jobs=PARALLELISM,
                        memory="auto",
                    )
                else:
                    logger.warning(f"Unknown model type {model_name}, skipping final model training")
                    continue

                # Apply SVD transformation if needed
                svd_transformer = None
                n_components_val = config["n_components"]
                if config["n_components"] != "all":
                    n_components_val = int(config["n_components"])
                    svd_transformer = TruncatedSVD(n_components=n_components_val, n_iter=15, random_state=42)
                    X_final = svd_transformer.fit_transform(X_final)
                else:
                    n_components_val = X_final.shape[1]

                # Skip autogluon for final model training as it's complex to handle
                if model_name == "autogluon":
                    logger.info(f"Skipping final model training for {model_name} (autogluon)")
                    continue

                try:
                    final_sub_total = (
                        search_fit_count(final_model, n_splits_final) if isinstance(final_model, RandomizedSearchCV | GridSearchCV) else 1
                    )
                    if isinstance(final_model, RandomizedSearchCV | GridSearchCV):
                        final_model.set_params(verbose=2 if final_sub_total <= 1000 else 1)
                    emit_pipeline_progress(
                        phase_label,
                        progress_phase_index,
                        progress_phase_total,
                        progress_completed,
                        progress_total,
                        f"{phase_label}: fitting final {model_name} model ({final_number} of {final_model_total})",
                        sub_total=final_sub_total,
                    )
                    # Train final model on all data
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        final_model.fit(X_final, y)

                    # For RandomizedSearchCV models, log the best parameters and use best estimator
                    if hasattr(final_model, "best_params_"):
                        logger.info(f"Best parameters for {model_name}: {final_model.best_params_}")
                        logger.info(f"Best CV score for {model_name}: {final_model.best_score_}")
                        # Save the best estimator instead of the search object
                        model_to_save = final_model.best_estimator_
                    else:
                        model_to_save = final_model

                    # Save the final model
                    model_path = os.path.join(models_dir, f"{model_name}_model.joblib")
                    joblib.dump(model_to_save, model_path)
                    logger.info(f"Saved final model {model_name} to {model_path}")

                    # Save metadata
                    metadata = {
                        "feature_names": list(tabicl_columns if model_name == TABICL else all_cols),
                        "strict_feature_columns": True,
                        "replication_unit": replication_unit or "stratified",
                        "target_mapping": catmap,
                        "n_components": config["n_components"],
                        "thr_features": config["thr_features"],
                        "thr_indices": [] if model_name == TABICL else thr_indices.tolist(),
                        "filter_mode": filter_mode,
                        "model_name": model_name,
                        "cv_accuracy": config["accuracy"],
                        "svd_transformer": svd_transformer,
                    }

                    feature_settings = json.loads(os.environ.get("IMAGINE_FEATURE_SETTINGS_JSON", "{}"))
                    settings_path = os.path.join(base_dir, "feature_generation_settings.json")
                    if not feature_settings and os.path.isfile(settings_path):
                        with open(settings_path, encoding="utf-8") as settings_file:
                            feature_settings = json.load(settings_file)
                    if feature_settings:
                        metadata["feature_generation_settings"] = feature_settings

                    # Add hyperparameter tuning info for RandomizedSearchCV models
                    if hasattr(final_model, "best_params_"):
                        metadata["best_params"] = final_model.best_params_
                        metadata["best_cv_score"] = final_model.best_score_

                    metadata_path = os.path.join(models_dir, f"{model_name}_metadata.joblib")
                    joblib.dump(metadata, metadata_path)
                    logger.info(f"Saved metadata for final model {model_name} to {metadata_path}")

                except Exception as e:
                    if model_name == TABICL:
                        raise
                    logger.error(f"Failed to train final model {model_name}: {e}")
                progress_completed += 1
                emit_pipeline_progress(
                    phase_label,
                    progress_phase_index,
                    progress_phase_total,
                    progress_completed,
                    progress_total,
                    f"{phase_label}: finished final {model_name} model ({final_number} of {final_model_total})",
                )


def compute_ablation_scores(xs, y, replication_unit=None, report_progress=False):
    """Reproduce the published main-branch RF feature-column ablation."""
    groups = None
    if replication_unit:
        try:
            from input_validation import replication_group
        except ImportError:
            from .input_validation import replication_group
        groups = np.asarray([replication_group(name, replication_unit) for name in xs.index.astype(str)])

    # This deliberately preserves the published protocol: rank once on the full
    # labelled table, then evaluate increasingly large prefixes of that ranking.
    ranking_model = RandomForestClassifier()
    ranking_model.fit(xs, y)
    sorted_indices = np.argsort(ranking_model.feature_importances_)[::-1]

    X_init = xs.values
    y_init = pd.Categorical(y.values).codes
    skf, rfe_n_splits, rfe_min_class_count, rfe_cv_strategy, rfe_cv_reason = get_adaptive_cv(y_init, max_splits=3, groups=groups)
    logger.info(
        f"RFE evaluation uses {rfe_n_splits} folds (strategy: {rfe_cv_strategy}, "
        f"minimum class count: {rfe_min_class_count}). {rfe_cv_reason}"
    )
    splits = list(skf.split(X_init, y_init, groups))
    top_feature_counts = list(range(1, len(sorted_indices), 20))
    progress_total = len(splits) * len(top_feature_counts)
    progress_completed = 0

    if report_progress:
        emit_pipeline_progress(
            "Feature ablation",
            4,
            5,
            progress_completed,
            progress_total,
            f"Feature ablation: planning {len(top_feature_counts)} published feature-column subsets across {len(splits)} folds",
        )

    out_df = []
    for top_n in top_feature_counts:
        X = X_init[:, sorted_indices[:top_n]]
        accuracies = []
        for fold_index, (train_index, test_index) in enumerate(splits):
            if report_progress:
                emit_pipeline_progress(
                    "Feature ablation",
                    4,
                    5,
                    progress_completed,
                    progress_total,
                    f"Feature ablation: testing top {top_n} of {X_init.shape[1]} generated columns, fold {fold_index + 1}/{len(splits)}",
                )
            fresh_model = RandomForestClassifier()
            fresh_model.fit(X[train_index], y_init[train_index])
            y_hat = fresh_model.predict(X[test_index])
            accuracies.append(accuracy_score(y_init[test_index], y_hat))
            progress_completed += 1

        mean_acc = np.mean(accuracies)
        logger.info("Testing top features: %s out of %s (acc: %s)", top_n, len(sorted_indices), mean_acc)
        out_df.append({"top_n": top_n, "accuracy": mean_acc})
    return pd.DataFrame(out_df)


def do_classification_rfe(xs, y, path_to_data, tagname="all", replication_unit=None, report_progress=False):
    dfx_out = compute_ablation_scores(xs, y, replication_unit=replication_unit, report_progress=report_progress)
    # Handle case where path_to_data has no directory separator
    path_parts = path_to_data.split("/")[:-1]
    if path_parts:
        base_dir = "/".join(path_parts)
    else:
        base_dir = "."  # Current directory if no path is specified
    fout = base_dir + f"/ablation_ranking_{tagname}.tsv"
    dfx_out.to_csv(fout, sep="\t", index=False)
    print(dfx_out)


def main(argv=None):
    global PARALLELISM

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Prepared datasets to analyze (paths to them)",
    )
    parser.add_argument(
        "--fout",
        default="",
        help="Ranking output file, e.g., 'ranking.out' (specify the full path)",
    )

    parser.add_argument(
        "--parallelism",
        default=-1,
        help="Number of concurrent threads for parallel approaches",
    )

    parser.add_argument(
        "--save_models",
        action="store_true",
        help="Save trained models for inference (default: False)",
    )

    parser.add_argument(
        "--all_learners",
        action="store_true",
        help="Enable all machine learning algorithms (default: False, only RandomForest)",
    )
    parser.add_argument(
        "--replication_unit",
        "--replication-unit",
        choices=["position", "well", "date"],
        default=None,
        help="Optional grouped CV: keep date, well, or imaging position together",
    )
    parser.add_argument(
        "--learner",
        choices=["rf", "dummy", "decisiontree", "logistic", "xgb", "gridsearch", TABICL],
        default="rf",
        help="Single learner to benchmark when --all_learners is not used",
    )
    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=0.8,
        help="Absolute correlation threshold used to group redundant top features",
    )

    parser.add_argument("--top-features", type=int, default=10, help="Number of ranked feature-value boxplots")
    parser.add_argument("--tabicl-svd", action="store_true", help="Include SVD comparisons for TabICLv2")

    try:
        arguments = parser.parse_args(argv)
    except SystemExit:
        parser.print_help()
        exit(999)

    PARALLELISM = int(arguments.parallelism)
    if not 0 < arguments.correlation_threshold <= 1:
        parser.error("--correlation-threshold must be between 0 and 1")
    if not 1 <= arguments.top_features <= 500:
        parser.error("--top-features must be between 1 and 500")
    save_models = arguments.save_models
    all_learners = arguments.all_learners
    tabicl_only = arguments.learner == TABICL and not all_learners
    include_tabicl = tabicl_only or all_learners
    if include_tabicl:
        try:
            verified_checkpoint()
        except (OSError, RuntimeError, ValueError) as exc:
            if tabicl_only:
                raise
            logger.warning("Skipping TabICLv2 in All learners: %s", exc)
            include_tabicl = False
        else:
            logger.info("Including TabICLv2 in the learning benchmark")
    total_phases = 4 if tabicl_only else 5

    files = [base_file[: base_file.rfind(".")] + appendix + ".tsv" for base_file in arguments.files for appendix in [""]]
    for file in files:
        logger.info(f"Processing {file}")
        data = load_data(file, fixed_missing=tabicl_only)
        tabicl_features = None
        if include_tabicl and all_learners:
            named_data = load_data(file, fixed_missing=True, write_intermediate=False)
            tabicl_features = named_data.loc[data.index].drop(columns="label")
        ranking_steps = 1 if tabicl_only else 2
        if not tabicl_only:
            data = data.assign(date=[name.split("--")[0] for name in data.index])
            emit_pipeline_progress("Rank features", 1, total_phases, 0, ranking_steps, "Ranking features by acquisition date (1 of 2)")
            compute_rankings(data, file, skip=False, target_col="date")
            data = data.drop("date", axis=1)

        emit_pipeline_progress("Rank features", 1, total_phases, ranking_steps - 1, ranking_steps, "Ranking features by class label")
        plot_dir = os.path.join(os.path.dirname(file), "visualizations") if tabicl_only else None
        xs, y, _ = compute_rankings(data, file, skip=False, target_col="label", plot_dir=plot_dir)
        emit_pipeline_progress("Rank features", 1, total_phases, ranking_steps, ranking_steps, "Feature ranking complete")

        assert "date" not in xs.columns

        do_classification_simple(
            xs,
            y,
            file,
            save_models=save_models,
            all_learners=all_learners,
            replication_unit=arguments.replication_unit,
            learner=arguments.learner,
            progress_phase_index=2,
            progress_phase_total=total_phases,
            tabicl_features=tabicl_features,
            tabicl_svd=arguments.tabicl_svd,
        )

        xs_no_counts = xs.loc[:, ["counts" not in column for column in xs]]
        tabicl_no_counts = None
        if tabicl_features is not None:
            tabicl_no_counts = tabicl_features.loc[:, ["counts" not in column for column in tabicl_features]]
            if tabicl_no_counts.shape[1] == 0:
                tabicl_no_counts = None
                logger.warning("Skipping TabICLv2 without count features: no feature columns remain")
        if xs_no_counts.shape[1]:
            do_classification_simple(
                xs_no_counts,
                y,
                file,
                "no_counts_features",
                save_models=save_models,
                all_learners=all_learners,
                replication_unit=arguments.replication_unit,
                learner=arguments.learner,
                progress_phase_index=3,
                progress_phase_total=total_phases,
                tabicl_features=tabicl_no_counts,
                tabicl_svd=arguments.tabicl_svd,
            )
        else:
            logger.warning("Skipping benchmark without count features: no feature columns remain")

        if not tabicl_only:
            do_classification_rfe(xs, y, file, replication_unit=arguments.replication_unit, report_progress=True)

        output_dir = os.path.join(os.path.dirname(file), "visualizations")
        report_total = 4
        report_index = 0
        emit_pipeline_progress("Write training outputs", total_phases, total_phases, report_index, report_total, "Writing confusion matrix")
        write_confusion_matrices(os.path.join(os.path.dirname(file), "classification_all.tsv"), output_dir)
        report_index += 1
        if xs_no_counts.shape[1]:
            emit_pipeline_progress(
                "Write training outputs",
                total_phases,
                total_phases,
                report_index,
                report_total,
                "Writing confusion matrix without count features",
            )
            write_confusion_matrices(os.path.join(os.path.dirname(file), "classification_no_counts_features.tsv"), output_dir)
            report_index += 1
        rankings_file = os.path.join(os.path.dirname(file), "rankings_label.tsv")
        if os.path.isfile(rankings_file):
            emit_pipeline_progress(
                "Write training outputs", total_phases, total_phases, report_index, report_total, "Writing feature correlation report"
            )
            write_feature_correlation(file, rankings_file, output_dir, threshold=arguments.correlation_threshold)
            emit_pipeline_progress(
                "Write training outputs", total_phases, total_phases, report_index + 1, report_total, "Writing feature boxplots"
            )
            write_feature_boxplots(file, rankings_file, output_dir, top_n=arguments.top_features)
        emit_pipeline_progress(
            "Write training outputs", total_phases, total_phases, report_total, report_total, "Training outputs complete"
        )


if __name__ == "__main__":
    main()
