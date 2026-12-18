"""Write reference outputs of the Python package for the parity tests.

Run it with the Python package ``nsa-od`` installed (the version named in
``PYTHON_VERSION`` below)::

    python scripts/parity/make_fixtures.py

It fits every detector of the Python package on small synthetic data sets
and stores the scores in ``test/fixtures/parity``. ``test/parity.test.ts``
then checks that the JavaScript detectors reproduce them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import nsa_test_lab
from nsa_test_lab.factory import MODEL_CLASSES
from nsa_test_lab.utils import generate_data

PYTHON_VERSION = "1.1.0"
OUT = Path(__file__).resolve().parents[2] / "test" / "fixtures" / "parity"


def rounded(values):
    return [float(f"{v:.13g}") for v in np.asarray(values, dtype=float).ravel()]


def make_data():
    data = {}
    for key, n_features, seed in (("2d", 2, 3), ("5d", 5, 4)):
        X_train, X_test, y_test = generate_data(
            n_train=150, n_test=80, n_features=n_features, contamination=0.2,
            random_state=seed)
        # Known non-self rows for semi-supervised and online detectors.
        _, X_other, y_other = generate_data(
            n_train=1, n_test=60, n_features=n_features, contamination=0.25,
            random_state=seed + 100)
        X_more, _, _ = generate_data(
            n_train=40, n_test=10, n_features=n_features, random_state=seed + 200)
        data[key] = {
            "X_train": X_train, "X_test": X_test, "y_test": y_test,
            "X_known": X_other[y_other == 1][:12],
            "X_more": X_more,
        }
    return data


def outputs(model, case):
    scores = model.decision_function(case["X_test"])
    labels = model.predict(case["X_test"])
    out = {
        "scores": rounded(scores),
        "train_scores": rounded(model.decision_scores_),
        "threshold": float(model.threshold_),
        "auc": float(roc_auc_score(case["y_test"], scores)),
        "false_alarm": float(labels[case["y_test"] == 0].mean()),
        "detected": float(labels[case["y_test"] == 1].mean()),
    }
    if hasattr(model, "n_detectors_"):
        out["n_detectors"] = int(model.n_detectors_)
    return out


def main():
    assert nsa_test_lab.__version__ == PYTHON_VERSION, nsa_test_lab.__version__
    OUT.mkdir(parents=True, exist_ok=True)
    data = make_data()
    (OUT / "data.json").write_text(json.dumps({
        key: {name: np.asarray(value).tolist() for name, value in case.items()}
        for key, case in data.items()}))
    for name, cls in sorted(MODEL_CLASSES.items()):
        cases = []
        for key, case in data.items():
            for labelled in ((False, True) if cls._uses_labels else (False,)):
                for folds in (5, None):
                    if folds is None and (key != "2d" or labelled):
                        continue
                    model = cls(random_state=0, calibration_folds=folds)
                    X, y = case["X_train"], None
                    if labelled:
                        X = np.vstack([X, case["X_known"]])
                        y = np.r_[np.zeros(len(case["X_train"]), int),
                                  np.ones(len(case["X_known"]), int)]
                    model.fit(X, y)
                    entry = {"data": key, "labelled": labelled,
                             "params": {"random_state": 0,
                                        "calibration_folds": folds},
                             "fit": outputs(model, case)}
                    if hasattr(model, "partial_fit"):
                        X_new = np.vstack([case["X_more"], case["X_known"][:4]])
                        y_new = np.r_[np.zeros(len(case["X_more"]), int),
                                      np.ones(4, int)]
                        model.partial_fit(X_new, y_new if labelled else None)
                        entry["partial_fit"] = outputs(model, case)
                    cases.append(entry)
        (OUT / f"{name}.json").write_text(json.dumps(
            {"model": name, "python_version": PYTHON_VERSION, "cases": cases}))
    print(f"wrote {len(MODEL_CLASSES)} detectors to {OUT}")


if __name__ == "__main__":
    main()
