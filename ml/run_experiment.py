"""Train and evaluate three intent classifiers on the official CLINC150 splits."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_curve
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
EXPECTED = {
    "train": 15_000, "val": 3_000, "test": 4_500,
    "oos_train": 100, "oos_val": 100, "oos_test": 1_000,
}


def load_splits(path):
    raw = json.loads(path.read_bytes())
    splits = {
        name: pd.DataFrame(raw[name], columns=["utterance", "intent"])
        for name in EXPECTED
    }
    counts = {name: len(frame) for name, frame in splits.items()}
    if counts != EXPECTED:
        raise ValueError(f"Expected the official full dataset split sizes, found {counts}")
    intents = sorted(splits["train"]["intent"].unique())
    if len(intents) != 150 or any(set(splits[name]["intent"]) != set(intents) for name in ("val", "test")):
        raise ValueError("Expected the same 150 in-scope labels across train, val, and test.")
    if any(set(splits[name]["intent"]) != {"oos"} for name in ("oos_train", "oos_val", "oos_test")):
        raise ValueError("Expected the out-of-scope partitions to have only the oos label.")
    return splits, counts, intents


def model_settings():
    return [
        ("Multinomial Naive Bayes", MultinomialNB, [
            {"alpha": 0.1}, {"alpha": 0.5}, {"alpha": 1.0},
        ]),
        ("Logistic Regression", LogisticRegression, [
            {"C": 1.0, "max_iter": 1000},
            {"C": 4.0, "max_iter": 1000},
            {"C": 10.0, "max_iter": 1000},
        ]),
        ("Random Forest", RandomForestClassifier, [
            {"n_estimators": 100, "max_features": "sqrt", "random_state": SEED, "n_jobs": 4},
            {"n_estimators": 150, "max_features": "sqrt", "random_state": SEED, "n_jobs": 4},
        ]),
    ]


def fit_using_validation(name, model_class, choices, x_train, y_train, x_val, y_val):
    best_score = -1.0
    best = None
    for params in choices:
        model = model_class(**params)
        start = perf_counter()
        model.fit(x_train, y_train)
        train_seconds = perf_counter() - start
        prediction = model.predict(x_val)
        score = float(f1_score(y_val, prediction, average="macro", zero_division=0))
        print(f"{name} {params}: validation macro-F1={score:.4f}, fit={train_seconds:.2f}s", flush=True)
        if score > best_score:
            best_score = score
            best = (model, params, train_seconds, float(accuracy_score(y_val, prediction)), score)
    return best


def choose_rejection_threshold(model, x_val, x_oos_val):
    # A confident prediction counts as an in-scope decision.
    known = model.predict_proba(x_val).max(axis=1)
    unfamiliar = model.predict_proba(x_oos_val).max(axis=1)
    labels = np.r_[np.ones(len(known)), np.zeros(len(unfamiliar))]
    false_accept, true_accept, thresholds = roc_curve(
        labels, np.r_[known, unfamiliar], drop_intermediate=False
    )
    balanced = (true_accept + 1 - false_accept) / 2
    # Skip the infinite reject-everything threshold. On ties, keep more in-scope inputs.
    threshold_index = 1 + np.flatnonzero(balanced[1:] == balanced[1:].max())[-1]
    return float(thresholds[threshold_index]), float(balanced[threshold_index])


def overlap_counts(frames):
    normalized = {
        name: set(frame["utterance"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip())
        for name, frame in frames.items() if name in ("train", "val", "test")
    }
    return {
        f"{first}_{second}": len(normalized[first] & normalized[second])
        for first, second in (("train", "val"), ("train", "test"), ("val", "test"))
    }


def measure_prediction_ms(model, x_test):
    # A small warmed batch of individual predictions, with TF-IDF already computed.
    samples = x_test[:32]
    model.predict_proba(samples[0])
    times = []
    for row in samples:
        start = perf_counter()
        model.predict_proba(row)
        times.append((perf_counter() - start) * 1000)
    return median(times)


def evaluate(name, selected, threshold, threshold_score, x_test, y_test, x_oos_test, intents):
    model, params, train_seconds, validation_accuracy, validation_f1 = selected
    scores = model.predict_proba(x_test)
    confidence = scores.max(axis=1)
    prediction = model.classes_[scores.argmax(axis=1)]
    unfamiliar_confidence = model.predict_proba(x_oos_test).max(axis=1)
    report = classification_report(y_test, prediction, labels=intents, output_dict=True, zero_division=0)
    pairs = Counter((actual, found) for actual, found in zip(y_test, prediction) if actual != found)
    return {
        "model": name, "selected_parameters": params, "train_seconds": train_seconds,
        "validation_accuracy": validation_accuracy, "validation_macro_f1": validation_f1,
        "test_accuracy": float(accuracy_score(y_test, prediction)),
        "test_macro_precision": report["macro avg"]["precision"],
        "test_macro_recall": report["macro avg"]["recall"],
        "test_macro_f1": report["macro avg"]["f1-score"],
        "rejection_threshold": threshold, "validation_rejection_balanced_accuracy": threshold_score,
        "oos_recall": float(np.mean(unfamiliar_confidence < threshold)),
        "in_scope_retention": float(np.mean(confidence >= threshold)),
        "in_scope_correct_and_accepted": float(np.mean((prediction == y_test) & (confidence >= threshold))),
        "median_prediction_ms": measure_prediction_ms(model, x_test),
        "top_confusions": [
            {"actual": actual, "predicted": found, "count": count}
            for (actual, found), count in pairs.most_common(5)
        ],
    }, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "clinc150.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    frames, counts, intents = load_splits(args.data)
    print(f"CLINC150 official partitions: {counts}", flush=True)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)
    x_train = vectorizer.fit_transform(frames["train"]["utterance"])
    x_val = vectorizer.transform(frames["val"]["utterance"])
    x_oos_val = vectorizer.transform(frames["oos_val"]["utterance"])
    y_train = frames["train"]["intent"].to_numpy()
    y_val = frames["val"]["intent"].to_numpy()

    model_rows, intent_rows = [], []
    # Bound the BLAS thread pool consistently. Random Forest uses four worker threads.
    with threadpool_limits(limits=1):
        selected_models = []
        for name, model_class, choices in model_settings():
            selected = fit_using_validation(name, model_class, choices, x_train, y_train, x_val, y_val)
            threshold, threshold_score = choose_rejection_threshold(selected[0], x_val, x_oos_val)
            selected_models.append((name, selected, threshold, threshold_score))

        # All model choices and thresholds are frozen before using either test split.
        x_test = vectorizer.transform(frames["test"]["utterance"])
        x_oos_test = vectorizer.transform(frames["oos_test"]["utterance"])
        y_test = frames["test"]["intent"].to_numpy()
        for name, selected, threshold, threshold_score in selected_models:
            row, per_intent = evaluate(
                name, selected, threshold, threshold_score, x_test, y_test, x_oos_test, intents
            )
            model_rows.append(row)
            intent_rows.extend(
                {"model": name, "intent": intent, **per_intent[intent]} for intent in intents
            )
            print(f"{name}: test accuracy={row['test_accuracy']:.2%}, "
                  f"macro-F1={row['test_macro_f1']:.4f}, OOS recall={row['oos_recall']:.2%}", flush=True)

    summary = {
        "dataset": "CLINC150 full",
        "dataset_sha256": sha256(args.data.read_bytes()).hexdigest(),
        "split_counts": counts, "in_scope_intents": len(intents),
        "feature_count": len(vectorizer.vocabulary_),
        "normalized_text_overlap": overlap_counts(frames),
        "software": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "models": model_rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(model_rows).drop(columns=["selected_parameters", "top_confusions"]).to_csv(
        args.output / "model_comparison.csv", index=False
    )
    pd.DataFrame(intent_rows).to_csv(args.output / "per_intent_metrics.csv", index=False)
    print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
