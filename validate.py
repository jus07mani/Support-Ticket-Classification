"""Optional hyperparameter comparison held entirely inside the training partition."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from tickets import OUT, TARGETS, features, load_split, weights


def compare():
    dev, _ = load_split()
    train, valid = train_test_split(dev, test_size=0.2, random_state=43,
                                   stratify=dev.category + "/" + dev.priority)
    vec = features()
    x_train, x_valid = vec.fit_transform(train.text), vec.transform(valid.text)
    rows = []
    with threadpool_limits(limits=1):
        for target in TARGETS:
            for c in [1.0, 3.0]:
                for mode in ["balanced", "sqrt", "equal"]:
                    clf = LogisticRegression(C=c, class_weight=weights(train[target], mode),
                                             max_iter=400)
                    clf.fit(x_train, train[target])
                    pred = clf.predict(x_valid)
                    rows.append(dict(target=target, C=c, weighting=mode,
                                     accuracy=accuracy_score(valid[target], pred),
                                     macro_f1=f1_score(valid[target], pred, average="macro")))
    result = pd.DataFrame(rows).sort_values(["target", "macro_f1"], ascending=[True, False])
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "validation.csv", index=False, float_format="%.7f")
    return result


if __name__ == "__main__":
    print(compare().to_string(index=False))
