"""Rule-based quality checks for address-feature records (shared by every arm), plus helpers for the
synthetic-vs-real discriminability check. The LLM judge (different vendor from the generator) lives in llm.py.
"""
import hashlib
import json

import numpy as np

from featurize import GROUPS, INT_FIELDS, STATS, is_finite_record


def _r(name, fn):
    return name, fn


RULES = [
    _r("finite", lambda f: is_finite_record(f)),
    _r("non_negative", lambda f: all(v >= 0 for v in f.values())),
    _r("integers", lambda f: all(float(f[k]).is_integer() for k in INT_FIELDS if k in f)),
    _r("total_txs=send+recv", lambda f: f["total_txs"] == f["num_txs_as_sender"] + f["num_txs_as_receiver"]),
    _r("total_txs>=1", lambda f: f["total_txs"] >= 1),
    _r("lifetime=last-first", lambda f: f["lifetime_in_blocks"] == f["last_block_appeared_in"] - f["first_block_appeared_in"]),
    _r("first<=last", lambda f: f["first_block_appeared_in"] <= f["last_block_appeared_in"]),
    _r("first_sent_block iff sends", lambda f: (f["first_sent_block"] == 0) == (f["num_txs_as_sender"] == 0)),
    _r("first_recv_block iff receives", lambda f: (f["first_received_block"] == 0) == (f["num_txs_as_receiver"] == 0)),
    _r("no sends -> btc_sent 0", lambda f: f["num_txs_as_sender"] > 0 or all(f[f"btc_sent_{s}"] == 0 for s in STATS)),
    _r("no receives -> btc_received 0", lambda f: f["num_txs_as_receiver"] > 0 or all(f[f"btc_received_{s}"] == 0 for s in STATS)),
    _r("timesteps<=total_txs", lambda f: 1 <= f["num_timesteps_appeared_in"] <= f["total_txs"]),
    _r("1 tx -> no gaps", lambda f: f["total_txs"] > 1 or all(f[f"{g}_{s}"] == 0 for g in ["blocks_btwn_txs", "blocks_btwn_input_txs", "blocks_btwn_output_txs"] for s in STATS)),
] + [
    _r(f"{g}: 1 tx -> stats equal", (lambda g: lambda f: f["total_txs"] != 1 or len({f[f"{g}_{s}"] for s in STATS}) == 1)(g))
    for g in GROUPS if g != "transacted_w_address"
] + [
    _r(f"{g}: min<=median<=max", (lambda g: lambda f: f[f"{g}_min"] <= f[f"{g}_median"] <= f[f"{g}_max"])(g)) for g in GROUPS
] + [
    _r(f"{g}: min<=mean<=max", (lambda g: lambda f: f[f"{g}_min"] <= f[f"{g}_mean"] <= f[f"{g}_max"])(g)) for g in GROUPS
] + [
    _r(f"{g}: max<=total", (lambda g: lambda f: f[f"{g}_max"] <= f[f"{g}_total"] + 1e-9)(g)) for g in GROUPS
]


def check(f, names):
    """Violated rule names ([] = pass). Also requires exactly the 55 real feature names."""
    if set(f) != set(names):
        return ["schema: feature names differ"]
    bad = []
    for n, fn in RULES:
        try:
            ok = fn(f)
        except Exception:   # noqa: BLE001 - a malformed record is a failure, not a crash
            ok = False
        if not ok:
            bad.append(n)
    return bad


def rule_pass_rate_on_real(rows, names):
    """Sanity check: every rule should hold on ~100% of real rows; returns {rule: rate}."""
    out = {}
    for n, fn in RULES:
        out[n] = float(np.mean([bool(fn(r["state"]["features"])) for r in rows]))
    return out


def feature_hash(f):
    return hashlib.md5(json.dumps({k: f[k] for k in sorted(f)}, sort_keys=True).encode()).hexdigest()


def discriminability_auc(X_real, X_syn, seed=0):
    """5-fold CV ROC-AUC of a gradient-boosting classifier telling synthetic from real (0.5 = indistinguishable)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    n = min(len(X_real), len(X_syn))
    rng = np.random.default_rng(seed)
    Xr = X_real[rng.choice(len(X_real), n, replace=False)]
    Xs = X_syn[rng.choice(len(X_syn), n, replace=False)]
    X = np.vstack([Xr, Xs])
    y = np.r_[np.zeros(n), np.ones(n)]
    return float(cross_val_score(HistGradientBoostingClassifier(random_state=seed), X, y, cv=5,
                                 scoring="roc_auc").mean())
