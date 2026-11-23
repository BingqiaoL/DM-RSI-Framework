"""A small synthetic tabular task for the tests and the demo: no real data, no GPU. Not real data.

  python -m dgen.synthetic make --out runs/demo_data            # rows: {train,pool,val,test}.csv
  python -m dgen.synthetic score --train runs/demo_data/train.csv --data runs/demo_data --name BASE --out runs/demo_scores
      -> runs/demo_scores/BASE_{pool,val,test}.csv (id, y, p, step): stands in for "retrain the model and score it"

Steps 1-6 = training period (split into train and a held-out diagnosis pool), 7 = val, 8-10 = test.
Positives come from two patterns; the second one (few transactions and a high fee rate) is rare in the training
period, so a model trained on train misses it: the failures the skill should find and repair.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

COLS = ["n_in", "n_out", "n_total", "amt_min", "amt_mean", "amt_max", "age_days", "fee_rate"]


def make(out, n=12000, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        step = int(rng.integers(1, 11))
        n_in, n_out = int(rng.poisson(3)), int(rng.poisson(3))
        if n_in + n_out == 0:
            n_in = 1
        a = np.sort(rng.lognormal(0, 1.2, 3))
        age = int(rng.exponential(200))
        fee = float(rng.beta(2, 20))
        rare = (n_in + n_out) <= 2 and fee > 0.12
        score = 1.2 * (a[2] > 6) + 1.0 * (age < 30) + (3.0 if rare else 0.0) - 1.8 + rng.normal(0, 0.6)
        y = int(score > 0)
        if rare and y == 1 and step <= 6 and rng.random() < 0.85:     # the rare pattern is under-sampled in training
            continue
        rows.append({"id": f"r{i}", "step": step, "n_in": n_in, "n_out": n_out, "n_total": n_in + n_out,
                     "amt_min": round(a[0], 6), "amt_mean": round(float(np.clip(a.mean(), a[0], a[2])), 6),
                     "amt_max": round(a[2], 6), "age_days": age, "fee_rate": round(fee, 6), "label": y})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr = [r for r in rows if r["step"] <= 6]
    rng.shuffle(tr)
    parts = {"train": tr[: len(tr) // 2], "pool": tr[len(tr) // 2:],
             "val": [r for r in rows if r["step"] == 7], "test": [r for r in rows if r["step"] >= 8]}
    for k, rs in parts.items():
        with open(out / f"{k}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "step", *COLS, "label"])
            w.writeheader()
            w.writerows(rs)
    return out


def _read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def score(train, data, name, out, seed=0) -> Path:
    """Train a small model on `train` and write <out>/<name>_{pool,val,test}.csv in the score contract."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr = _read(train)
    X = np.array([[float(r[c]) for c in COLS] for r in tr])
    y = np.array([int(float(r["label"])) for r in tr])
    m = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(X, y)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("pool", "val", "test"):
        rs = _read(Path(data) / f"{split}.csv")
        P = m.predict_proba(np.array([[float(r[c]) for c in COLS] for r in rs]))[:, 1]
        with open(out / f"{name}_{split}.csv", "w") as f:
            f.write("id,y,p,step\n")
            f.writelines(f"{r['id']},{int(float(r['label']))},{q:.6f},{r['step']}\n" for r, q in zip(rs, P))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--name", default="BASE")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(make(a.out, seed=a.seed) if a.cmd == "make" else score(a.train, a.data, a.name, a.out, a.seed))
