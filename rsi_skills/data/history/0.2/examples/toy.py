"""A small synthetic tabular task to try the skill end to end without any real data or GPU.

  python examples/toy.py make --out TOY            # TOY/{train,pool,val,test}.csv
  python examples/toy.py fit --train TOY/train.csv --rows TOY/pool.csv,TOY/val.csv,TOY/test.csv --out TOY/pred_base
        -> TOY/pred_base/{pool,val,test}.csv (id, y, p): stands in for "train your model, score the rows"

Periods 1-6 = training period (split into train and a held-out diagnosis pool), 7 = val, 8-10 = test.
Positives come from two patterns; the second one (few transactions, high fee rate) is rare in train, so a model
trained on train misses it: the failures the skill should find and repair.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

COLS = ["n_in", "n_out", "n_total", "amt_min", "amt_mean", "amt_max", "age_days", "fee_rate"]


def make(out, n=12000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        period = int(rng.integers(1, 11))
        n_in, n_out = int(rng.poisson(3)), int(rng.poisson(3))
        if n_in + n_out == 0:
            n_in = 1
        a = np.sort(rng.lognormal(0, 1.2, 3))
        age = int(rng.exponential(200))
        fee = float(rng.beta(2, 20))
        rare = (n_in + n_out) <= 2 and fee > 0.12
        score = 1.2 * (a[2] > 6) + 1.0 * (age < 30) + (3.0 if rare else 0.0) - 1.8 + rng.normal(0, 0.6)
        y = int(score > 0)
        # the rare positive pattern is under-sampled in the training period
        if rare and y == 1 and period <= 6 and rng.random() < 0.85:
            continue
        rows.append({"id": f"r{i}", "period": period, "n_in": n_in, "n_out": n_out, "n_total": n_in + n_out,
                     "amt_min": round(a[0], 6), "amt_mean": round(float(np.clip(a.mean(), a[0], a[2])), 6),
                     "amt_max": round(a[2], 6), "age_days": age, "fee_rate": round(fee, 6), "label": y})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr = [r for r in rows if r["period"] <= 6]
    rng.shuffle(tr)
    parts = {"train": tr[: len(tr) // 2], "pool": tr[len(tr) // 2:],
             "val": [r for r in rows if r["period"] == 7], "test": [r for r in rows if r["period"] >= 8]}
    for k, rs in parts.items():
        with open(out / f"{k}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "period", *COLS, "label"])
            w.writeheader()
            w.writerows(rs)
        print(k, len(rs), "positives", sum(r["label"] for r in rs))


def _read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def fit(train, rows, out, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr = _read(train)
    X = np.array([[float(r[c]) for c in COLS] for r in tr])
    y = np.array([int(float(r["label"])) for r in tr])
    m = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(X, y)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for p in rows.split(","):
        rs = _read(p)
        P = m.predict_proba(np.array([[float(r[c]) for c in COLS] for r in rs]))[:, 1]
        with open(out / Path(p).name, "w") as f:
            f.write("id,y,p\n")
            f.writelines(f"{r['id']},{int(float(r['label']))},{q:.6f}\n" for r, q in zip(rs, P))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "fit"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.out, seed=a.seed) if a.cmd == "make" else fit(a.train, a.rows, a.out, a.seed)
