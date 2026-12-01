# %% imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FILENAME = "OBSchAYa_BAZA_SNM_2 (1).xlsx"
N_REPEATS = 10
SPECS = {
    1: {"name": "Петля", "columns": ["AR", "BD", "CP"], "audit_column": "AR",
        "fields": ["urethral_width_difference_cm", "mean_flow_ml_s", "esr1_351_gg"]},
    0: {"name": "Гель", "columns": ["AO", "BC", "CH"], "audit_column": "BC",
        "fields": ["urethral_length_cm", "max_flow_ml_s", "col1a1_1546_gg"]},
}
MODELS = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="newton-cholesky", max_iter=100, tol=1e-9)),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=3, min_samples_leaf=3, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2,
                                                     min_samples_leaf=3, random_state=42),
}

# %% data
def load_groups(source):
    letters = ["A", "B", "C", *sorted({c for spec in SPECS.values() for c in spec["columns"]})]
    data = pd.read_excel(source, sheet_name=0, usecols=",".join(letters), engine="openpyxl")
    data.columns = letters
    data = data.loc[data["A"].notna()].copy()
    if not data["B"].isin([0, 1]).all() or not data["C"].isin([0, 1]).all():
        raise ValueError("Столбцы B (исход) и C (операция) должны содержать 0 или 1.")
    if data.duplicated(["C", "A"]).any():
        raise ValueError("Номера наблюдений повторяются внутри группы операции.")
    groups = {}
    for operation, spec in SPECS.items():
        subset = data.loc[data["C"] == operation]
        X = subset[spec["columns"]].apply(pd.to_numeric)
        y = subset["B"].astype(int)
        if not np.isfinite(X).all().all() or not X.iloc[:, 2].isin([0, 1]).all():
            raise ValueError(f"Некорректные предикторы: операция {operation}.")
        # Identical feature vectors stay in the same validation fold.
        signatures = pd.MultiIndex.from_frame(X.round(10))
        groups[operation] = (X, y, pd.factorize(signatures)[0])
    return groups

# %% evaluation
def scores(y, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "f1": f1_score(y, prediction), "f1_class_0": f1_score(y, prediction, pos_label=0),
            "balanced_accuracy": balanced_accuracy_score(y, prediction)}


def compare(groups):
    rows, repeats, audit, fitted = [], [], [], {}
    splits_by_seed = {}
    for seed in range(42, 1042):
        schedules = {
            op: list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, signature))
            for op, (X, y, signature) in groups.items()
        }
        if all(y.iloc[train].nunique() == y.iloc[test].nunique() == 2
               for op, (_, y, _) in groups.items() for train, test in schedules[op]):
            splits_by_seed[seed] = schedules
            if len(splits_by_seed) == N_REPEATS:
                break
    if len(splits_by_seed) != N_REPEATS:
        raise ValueError("Недостаточно разбиений с обоими классами в каждом фолде.")
    primary = next(iter(splits_by_seed))
    for operation, (X, y, signature) in groups.items():
        spec = SPECS[operation]
        audit_column = spec["audit_column"]
        counts = X.groupby(signature).size()
        for label in (0, 1):
            values = X.loc[y == label, audit_column]
            audit.append({"operation": operation, "outcome": label, "n": len(values),
                          "column": audit_column, "min": round(float(values.min()), 10),
                          "max": round(float(values.max()), 10),
                          "repeated_vectors": int((counts > 1).sum()),
                          "rows_in_repeated_vectors": int(counts[counts > 1].sum())})
        variants = [(key, est, X, "main") for key, est in MODELS.items()]
        variants.append(("logistic", MODELS["logistic"], X.drop(columns=audit_column), "ablation"))
        for seed, schedules in splits_by_seed.items():
            splits = schedules[operation]
            for train, test in splits:
                if np.intersect1d(signature[train], signature[test]).size:
                    raise RuntimeError("Одинаковые векторы попали в обучение и проверку.")
            if seed == primary:
                rows.append({"operation": operation, "model": "always_1", "variant": "baseline",
                             **scores(y, np.ones(len(y), dtype=int))})
            for key, estimator, features, variant in variants:
                probability = cross_val_predict(estimator, features, y, cv=splits, method="predict_proba")[:, 1]
                result = {"operation": operation, "model": key, "variant": variant,
                          **scores(y, probability >= 0.5)}
                repeats.append({"seed": seed, **result})
                if seed == primary:
                    rows.append(result)
        fitted[operation] = {key: clone(estimator).fit(X, y) for key, estimator in MODELS.items()}
    return pd.DataFrame(rows), pd.DataFrame(repeats), pd.DataFrame(audit), fitted

# %% results
def repeat_ranges(repeats):
    return repeats.groupby(["operation", "variant", "model"], sort=False)[
        ["sensitivity", "specificity", "f1", "f1_class_0", "balanced_accuracy"]
    ].agg(["min", "max"]).round(3)


def equations(fitted):
    rows = []
    for operation, models in fitted.items():
        scale, model = models["logistic"].steps[0][1], models["logistic"].steps[1][1]
        weights = model.coef_[0] / scale.scale_
        intercept = model.intercept_[0] - scale.mean_ @ weights
        terms = "".join(f" {weight:+.6f}·{column}" for weight, column in zip(weights, SPECS[operation]["columns"]))
        rows.append(f"{operation} — {SPECS[operation]['name']}: z = {intercept:.6f}{terms}")
    return rows
