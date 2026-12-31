"""HTRU2 pulsar/RFI classifier."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

HTRU2_COLUMNS = [
    "mean_profile", "std_profile", "kurtosis_profile", "skewness_profile",
    "mean_dmsnr", "std_dmsnr", "kurtosis_dmsnr", "skewness_dmsnr", "target",
]


def load_htru2(filepath):
    # read HTRU2, skip header if one slipped in
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"HTRU2 file not found: {path}")

    df = pd.read_csv(path, header=None, names=HTRU2_COLUMNS, dtype=str)
    first = [t.lower() for t in df.iloc[0].astype(str).tolist()]
    if any("profile" in t or "dmsnr" in t or t == "target" for t in first):
        df = df.iloc[1:].reset_index(drop=True)
    df = df.astype(float)
    if len(df) != 17898:
        raise ValueError(f"expected 17898 rows, got {len(df)}")
    return df


def train_and_save_classifier(df, model_out_path="models/pulsar_rfi_rf.joblib"):
    out = Path(model_out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    X = df[HTRU2_COLUMNS[:-1]].to_numpy(dtype=float)
    y = df["target"].astype(int).to_numpy()

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_pos = cross_val_score(clf, X, y, cv=cv, scoring="f1")
    f1_macro = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")
    auc = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
    clf.fit(X, y)
    joblib.dump(clf, out)

    return {
        "cv_f1_macro_mean": round(float(np.mean(f1_macro)), 4),
        "cv_f1_macro_std": round(float(np.std(f1_macro)), 4),
        "cv_f1_positive_mean": round(float(np.mean(f1_pos)), 4),
        "cv_f1_positive_std": round(float(np.std(f1_pos)), 4),
        "cv_roc_auc_mean": round(float(np.mean(auc)), 4),
        "n_train": int(len(y)),
        "model_path": str(out),
    }


def score_candidates(features, model_path="models/pulsar_rfi_rf.joblib", threshold=0.5):
    # predict pulsar probability for candidate feature rows
    clf = joblib.load(model_path)
    probs = clf.predict_proba(np.asarray(features, dtype=float))[:, 1]
    preds = (probs >= threshold).astype(int)
    return {"pulsar_probability": probs, "is_pulsar": preds}
