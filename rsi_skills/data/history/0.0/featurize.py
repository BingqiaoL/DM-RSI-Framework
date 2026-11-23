"""Address-feature records (addr_json_noul `state.features`, 55 numbers) <-> numeric vectors, plus constraint repair.

The constraints were checked on all 40,000 train_sub40k rows (2026-11-22): every rule in qc.RULES holds for 100% of
real rows, so repair() enforces them on synthetic rows and qc.check() rejects anything that still breaks one.
"""
import copy
import math

import numpy as np

GROUPS = ["btc_transacted", "btc_sent", "btc_received", "fees", "fees_as_share", "blocks_btwn_txs",
          "blocks_btwn_input_txs", "blocks_btwn_output_txs", "transacted_w_address"]
STATS = ["total", "min", "max", "mean", "median"]
# Integer-valued in every real row (checked on train_sub40k).
INT_FIELDS = {"num_txs_as_sender", "num_txs_as_receiver", "first_block_appeared_in", "last_block_appeared_in",
              "lifetime_in_blocks", "total_txs", "first_sent_block", "first_received_block",
              "num_timesteps_appeared_in", "num_addr_transacted_multiple",
              "blocks_btwn_txs_total", "blocks_btwn_txs_min", "blocks_btwn_txs_max",
              "blocks_btwn_input_txs_total", "blocks_btwn_input_txs_min", "blocks_btwn_input_txs_max",
              "blocks_btwn_output_txs_total", "blocks_btwn_output_txs_min", "blocks_btwn_output_txs_max",
              "transacted_w_address_total", "transacted_w_address_min", "transacted_w_address_max"}
BLOCK_FIELDS = ["first_block_appeared_in", "last_block_appeared_in", "first_sent_block", "first_received_block"]


def feature_names(row):
    return list(row["state"]["features"].keys())


def to_matrix(rows, names):
    """log1p of every feature (all are >= 0). Block numbers (~4e5) also go through log1p; fine for kNN after scaling."""
    return np.log1p(np.array([[float(r["state"]["features"][k]) for k in names] for r in rows], dtype=float))


def from_vector(v, names):
    return {k: float(np.expm1(x)) for k, x in zip(names, v)}


def _round(x, nd=8):
    return float(round(x, nd))


def repair(f):
    """Return a copy of feature dict f that satisfies every rule in qc.RULES (if possible)."""
    f = {k: max(0.0, float(v)) for k, v in f.items()}
    for k in INT_FIELDS:
        if k in f:
            f[k] = float(int(round(f[k])))
    s, r = f["num_txs_as_sender"], f["num_txs_as_receiver"]
    if s + r == 0:
        r = f["num_txs_as_receiver"] = 1.0
    f["total_txs"] = s + r
    first, last = sorted([f["first_block_appeared_in"], f["last_block_appeared_in"]])
    if first < 1:     # real block numbers are ~390000-420000, never 0
        first = last if last >= 1 else 400000.0
        last = max(last, first)
    f["first_block_appeared_in"], f["last_block_appeared_in"] = first, last
    f["lifetime_in_blocks"] = last - first
    for cnt, blk, grp in [(s, "first_sent_block", "btc_sent"), (r, "first_received_block", "btc_received")]:
        if cnt == 0:
            f[blk] = 0.0
            for st in STATS:
                f[f"{grp}_{st}"] = 0.0
        else:
            f[blk] = min(max(f[blk], first), last) if f[blk] > 0 else first
    if s == 0:   # an address that never sends pays no fees in our data? (holds for 50% only -> not enforced)
        pass
    f["num_timesteps_appeared_in"] = min(max(f["num_timesteps_appeared_in"], 1.0), f["total_txs"])
    if f["total_txs"] <= 1:
        for g in ["blocks_btwn_txs", "blocks_btwn_input_txs", "blocks_btwn_output_txs"]:
            for st in STATS:
                f[f"{g}_{st}"] = 0.0
    if f["total_txs"] == 1:   # one transaction: every stat of a group equals its total (100% of real rows,
        for g in GROUPS:        # except transacted_w_address)
            if g != "transacted_w_address":
                for st in ["min", "max", "mean", "median"]:
                    f[f"{g}_{st}"] = f[f"{g}_total"]
    else:                       # blocks between txs sum to the lifetime (99.95% of real rows)
        f["blocks_btwn_txs_total"] = f["lifetime_in_blocks"]
        f["blocks_btwn_txs_max"] = min(f["blocks_btwn_txs_max"], f["lifetime_in_blocks"])
    for g in GROUPS:   # integer stats are already rounded above, so clipping below keeps them integral
        lo, hi = sorted([f[f"{g}_min"], f[f"{g}_max"]])
        f[f"{g}_min"], f[f"{g}_max"] = lo, hi
        f[f"{g}_median"] = min(max(_round(f[f"{g}_median"]), lo), hi)
        f[f"{g}_mean"] = min(max(_round(f[f"{g}_mean"]), lo), hi)
        f[f"{g}_total"] = max(f[f"{g}_total"], hi)
    return {k: (int(v) if k in INT_FIELDS else _round(v)) for k, v in f.items()}


def make_row(seed_row, features, y, new_id):
    """A training row in the exact OneJev export format, built from a real seed row (same keys, same question)."""
    r = copy.deepcopy(seed_row)
    r["id"] = new_id
    r["split"] = "train"
    r["state"]["features"] = {k: features[k] for k in seed_row["state"]["features"]}
    r["target"] = {"yes": 1.0, "no": 0.0} if y == 1 else {"yes": 0.0, "no": 1.0}
    r["meta"] = {"state_id": new_id, "step": seed_row["meta"]["step"], "y": int(y), "post43": False,
                 "seen_in_train": False}
    return r


def is_finite_record(f):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in f.values())
