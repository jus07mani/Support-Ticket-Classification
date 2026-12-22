"""Fit two logistic regressions and evaluate them on the same unseen tickets."""
import argparse
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from prepare import DATA, ROOT, STOP, MASK, clean

OUT = ROOT / "outputs"
TARGETS = ("category", "priority")
REVIEW_THRESHOLD = 0.60


def load_split():
    df = pd.read_csv(DATA, keep_default_na=False)
    if df.text.duplicated().any() or df.text.str.strip().eq("").any():
        raise ValueError("Rebuild the data with prepare.py before fitting.")
    # Stratify on the pair so that small classes occur in both partitions.
    return train_test_split(df, test_size=0.2, random_state=42,
                            stratify=df.category + "/" + df.priority)


def weights(labels, mode):
    if mode == "equal":
        return None
    if mode == "balanced":
        return "balanced"
    # Intermediate penalty for rare classes, selected on the training split.
    return (len(labels) / (labels.nunique() * labels.value_counts())).pow(0.5).to_dict()


def features():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=8000, sublinear_tf=True)


def train(train_df):
    # Fit IDF and vocabulary only on training tickets. Replies and tags are excluded.
    vectorizer = features()
    x = vectorizer.fit_transform(train_df.text)
    models = {}
    with threadpool_limits(limits=1):
        for key in TARGETS:
            model = LogisticRegression(C=3.0, class_weight=weights(train_df[key], "sqrt"), max_iter=400)
            models[key] = model.fit(x, train_df[key])
    return vectorizer, models


def evaluate(fitted, train_df, test_df):
    vectorizer, models = fitted
    x = vectorizer.transform(test_df.text)
    stats, predictions = [], pd.DataFrame(index=test_df.index)
    for key, model in models.items():
        actual = test_df[key]
        pred = model.predict(x)
        predictions[key] = actual
        predictions[key + "_predicted"] = pred
        predictions[key + "_score"] = model.predict_proba(x).max(axis=1)
        report = classification_report(actual, pred, output_dict=True, zero_division=0)
        labels = list(model.classes_)
        majority = train_df[key].mode().iloc[0]
        macro = report["macro avg"]
        stats.append(dict(target=key, baseline=(actual == majority).mean(),
                          accuracy=report["accuracy"], precision=macro["precision"],
                          recall=macro["recall"], macro_f1=macro["f1-score"]))
        pd.DataFrame([report[k] for k in labels], index=labels).to_csv(
            OUT / f"{key}_scores.csv", index_label="label", float_format="%.6f")
        cm = confusion_matrix(actual, pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            OUT / f"{key}_confusion.csv", index_label="actual")
    predictions["review"] = ((predictions.priority_predicted == "high") |
                             (predictions.category_score < REVIEW_THRESHOLD) |
                             (predictions.priority_score < REVIEW_THRESHOLD))
    predictions.to_csv(OUT / "test_predictions.csv", index_label="row", float_format="%.8f")
    summary = pd.DataFrame(stats).set_index("target")
    summary.to_csv(OUT / "metrics.csv", float_format="%.8f")
    return summary


def predict(fitted, text):
    vec, models = fitted
    x = vec.transform([clean(text)])
    if x.nnz == 0:
        return {"review": True, "reason": "No known terms. Request more details."}
    result = {}
    for key, model in models.items():
        p = model.predict_proba(x)[0]
        result[key] = str(model.classes_[p.argmax()])
        result[key + "_score"] = round(float(p.max()), 6)
    result["review"] = (result["priority"] == "high" or
                        min(result[k + "_score"] for k in TARGETS) < REVIEW_THRESHOLD)
    return result


def export(fitted):
    """Write plain numbers and words for the local demo. No binary model loading."""
    vec, models = fitted
    package = {"terms": vec.get_feature_names_out().tolist(), "idf": vec.idf_.round(9).tolist(),
               "stop": sorted(STOP), "mask": MASK, "threshold": REVIEW_THRESHOLD}
    for key, model in models.items():
        package[key] = {"labels": model.classes_.tolist(),
                        "weights": model.coef_.round(9).tolist(),
                        "bias": model.intercept_.round(9).tolist()}
    encoded = json.dumps(package, separators=(",", ":"))
    (OUT / "demo.js").write_text("window.REPORT = " + encoded + ";", encoding="utf-8")


def run():
    OUT.mkdir(exist_ok=True)
    train_df, test_df = load_split()
    fitted = train(train_df)
    metrics = evaluate(fitted, train_df, test_df)
    export(fitted)
    print(f"Train {len(train_df):,} | Test {len(test_df):,}")
    print(metrics.round(4).to_string())
    return fitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Optional ticket to classify after fitting")
    args = parser.parse_args()
    pipeline = run()
    if args.text:
        print(json.dumps(predict(pipeline, args.text), indent=2))
