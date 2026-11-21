"""
Walk-forward evaluation of the LSTM across the three feature sets
(the remaining three of the nine experiments).

Sequence construction: the input for day i is the feature matrix for days
i-SEQ_LEN+1 .. i, and the label is the direction of day i+1. A test sequence
may reach back into the training period, which is legitimate: those are past
observations, not future ones. The embargo in wf_core removes the single
training row whose label depends on the first test day's close.

Each configuration is trained with several random seeds, because the result
otherwise varies with the weight initialisation.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

from wf_core import FEATURE_SETS, load, make_folds, metrics, inner_split

SEQ_LEN = 20
SEEDS = (42, 202, 777)
UNITS = 32
DROPOUT = 0.2
EPOCHS = 60
BATCH = 64

core = load()
y_all = core["target"].values
folds = make_folds(len(core))


def sequences(X, y, idx):
    """Build (n, SEQ_LEN, n_features) tensors for the rows in `idx`."""
    idx = idx[idx >= SEQ_LEN - 1]
    Xs = np.stack([X[i - SEQ_LEN + 1: i + 1] for i in idx])
    return Xs, y[idx]


def build(n_feat, seed):
    tf.keras.utils.set_random_seed(seed)
    m = Sequential([
        Input(shape=(SEQ_LEN, n_feat)),
        LSTM(UNITS),
        Dropout(DROPOUT),
        Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy")
    return m


rows, pooled, preds = [], {}, []

for set_name, cols in FEATURE_SETS.items():
    X_all = core[cols].values.astype(float)
    pool_y, pool_p, pool_s = [], [], []

    for k, (tr, te) in enumerate(folds):
        sc = StandardScaler().fit(X_all[tr])            # training fold only
        Xs = sc.transform(X_all)

        Xtr, ytr = sequences(Xs, y_all, tr)
        Xte, yte = sequences(Xs, y_all, te)

        # inner split for early stopping, taken from the training window only
        i_tr, i_va = inner_split(len(ytr))
        cw = {0: len(ytr) / (2 * (ytr == 0).sum()),
              1: len(ytr) / (2 * (ytr == 1).sum())}

        scores = []
        for seed in SEEDS:
            model = build(Xtr.shape[2], seed)
            model.fit(Xtr[i_tr], ytr[i_tr],
                      validation_data=(Xtr[i_va], ytr[i_va]),
                      epochs=EPOCHS, batch_size=BATCH, class_weight=cw,
                      callbacks=[EarlyStopping(monitor="val_loss", patience=8,
                                               restore_best_weights=True)],
                      verbose=0)
            scores.append(model.predict(Xte, verbose=0).ravel())
            tf.keras.backend.clear_session()

        score = np.mean(scores, axis=0)                 # average over seeds
        pred = (score >= 0.5).astype(int)

        m = metrics(yte, pred, score)
        spread = float(np.std([metrics(yte, (s >= 0.5).astype(int))["macro_f1"]
                               for s in scores]))
        rows.append(dict(model="LSTM", feature_set=set_name, fold=k + 1,
                         n_train=len(ytr), n_test=len(yte),
                         test_start=core["date"][te[0]].date(),
                         test_end=core["date"][te[-1]].date(),
                         params=f"seq={SEQ_LEN},units={UNITS},drop={DROPOUT}",
                         seed_macro_f1_sd=round(spread, 4), **m))
        pool_y.append(yte); pool_p.append(pred); pool_s.append(score)
        te_used = te[te >= SEQ_LEN - 1]
        preds.append(pd.DataFrame(dict(
            model="LSTM", feature_set=set_name, fold=k + 1,
            date=core["date"].values[te_used], y_true=yte,
            y_pred=pred, y_score=score)))
        print(f"  LSTM {set_name:12} fold {k+1}  macroF1={m['macro_f1']:.4f}"
              f"  acc={m['accuracy']:.4f}  seed-SD={spread:.4f}", flush=True)

    pooled[set_name] = metrics(np.concatenate(pool_y),
                               np.concatenate(pool_p), np.concatenate(pool_s))

res = pd.DataFrame(rows)
res.to_csv("results_lstm_folds.csv", index=False)
pd.concat(preds, ignore_index=True).to_csv("preds_lstm.csv", index=False)
pool = pd.DataFrame([dict(model="LSTM", feature_set=f, **v) for f, v in pooled.items()])
pool.to_csv("results_lstm_pooled.csv", index=False)

print("\n=== LSTM pooled over all five test folds ===")
print(pool[["feature_set", "accuracy", "macro_f1", "f1_up", "f1_down",
            "roc_auc", "pred_up_rate"]].round(4).to_string(index=False))
