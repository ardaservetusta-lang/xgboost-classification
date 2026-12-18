
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

from preprocess import preprocess


RANDOM_STATE = 42
MODEL_FILE = "model.ubj"


def build_model():
    return xgb.XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.03,
        min_child_weight=2,
        reg_lambda=2,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def smote_oversample(X, y, random_state=RANDOM_STATE):
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    n_max = counts.max()
    X_out = [X]
    y_out = [y]
    for c, n in zip(classes, counts):
        if n >= n_max:
            continue
        Xc = X[y == c]
        n_new = n_max - n
        k = min(5, len(Xc) - 1)
        nbrs = NearestNeighbors(n_neighbors=k + 1).fit(Xc)
        seeds = rng.randint(0, len(Xc), n_new)
        nbr_idxs = nbrs.kneighbors(Xc[seeds], return_distance=False)[:, 1:]
        chosen = nbr_idxs[np.arange(n_new), rng.randint(0, k, n_new)]
        gap = rng.uniform(0, 1, (n_new, X.shape[1]))
        synthetic = Xc[seeds] + gap * (Xc[chosen] - Xc[seeds])
        X_out.append(synthetic)
        y_out.append(np.full(n_new, c))
    return np.vstack(X_out), np.concatenate(y_out)


def cross_validate(X_raw, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    accs, f1s = [], []
    ya = y.values
    cols = list(X_raw.columns)
    for fold, (tr, te) in enumerate(cv.split(X_raw, ya), start=1):
        X_tr_raw = X_raw.iloc[tr].reset_index(drop=True)
        X_te_raw = X_raw.iloc[te].reset_index(drop=True)
        Xs_raw, ys = smote_oversample(X_tr_raw.values, ya[tr])
        Xs_pp = preprocess(pd.DataFrame(Xs_raw, columns=cols))
        Xte_pp = preprocess(X_te_raw)
        m = build_model()
        m.fit(Xs_pp.values, ys)
        p = m.predict(Xte_pp.values)
        a = accuracy_score(ya[te], p)
        f = f1_score(ya[te], p, average="macro")
        accs.append(a)
        f1s.append(f)
        print("  fold %d: acc=%.4f  macroF1=%.4f" % (fold, a, f))
    print("  MEAN:    acc=%.4f  macroF1=%.4f  composite=%.4f" %
          (np.mean(accs), np.mean(f1s), (np.mean(accs) + np.mean(f1s)) / 2))


def main():
    print("Loading raw training data ...")
    X_raw = pd.read_csv("X_train.csv")
    y = pd.read_csv("y_train.csv")["label"].astype(int)
    print("  X_train shape:", X_raw.shape, "  y_train shape:", y.shape)
    print("  class counts:", y.value_counts().to_dict())

    print("\nCross-validating (SMOTE on raw -> preprocess -> fit) ...")
    cross_validate(X_raw, y)

    print("\nRetraining on full set with SMOTE oversampling ...")
    cols = list(X_raw.columns)
    X_os_raw, y_os = smote_oversample(X_raw.values, y.values)
    print("  Oversampled shape:", X_os_raw.shape)
    X_os_pp = preprocess(pd.DataFrame(X_os_raw, columns=cols))
    model = build_model()
    model.fit(X_os_pp.values, y_os)

    print("\nSaving model to", MODEL_FILE)
    model.save_model(MODEL_FILE)

    with open("model_metadata.json", "w") as fh:
        json.dump({"framework": "xgboost", "model_file": MODEL_FILE}, fh, indent=2)
    print("Saved model_metadata.json.")
    print("\nDone.")


if __name__ == "__main__":
    main()
