"""A generation recipe = which method, how many rows, aimed at which weakness types, with which parameters and filter.

Recipes are YAML files the agent writes into <out>/recipes/ (keys: reference/recipe_space.md). Missing keys take the
defaults below; an unknown key is an error, so a typo never silently does nothing. Two recipes with the same
content (name and note excluded) have the same hash and are generated only once.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

METHODS = ("hard", "noise", "interp", "smote", "borderline", "external")
CHECKS = ("rules", "dedup", "distance", "discriminability", "cllm", "cleanlab")

DEFAULT = {
    "name": "recipe",
    "method": "interp",
    "n": 1000,
    "target": {"kinds": ["FN", "FP"], "types": [], "alloc": "size", "skip_hard_share": None},
    "params": {"sigma": 0.1, "frac": 0.3, "lam_max": 0.5, "k": 5, "label": 1, "external": None},
    "filter": None,        # None = the run config's quality.filter
    "seed": 0,
}
TOP_KEYS = set(DEFAULT) | {"note", "parent"}


class RecipeError(ValueError):
    pass


def normalize(spec: dict) -> dict:
    unknown = set(spec) - TOP_KEYS
    if unknown:
        raise RecipeError(f"unknown recipe keys {sorted(unknown)}")
    out = copy.deepcopy(DEFAULT)
    for k, v in spec.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            bad = set(v) - set(out[k])
            if bad:
                raise RecipeError(f"unknown keys {sorted(bad)} under {k}")
            out[k].update(v)
        else:
            out[k] = v
    if out["method"] not in METHODS:
        raise RecipeError(f"method must be one of {METHODS}")
    if int(out["n"]) < 1 and out["method"] != "external":
        raise RecipeError("n must be >= 1")
    t = out["target"]
    if not set(t["kinds"]) <= {"FN", "FP"} or not t["kinds"]:
        raise RecipeError("target.kinds: a non-empty subset of [FN, FP]")
    if t["alloc"] not in ("size", "uniform"):
        raise RecipeError("target.alloc must be size | uniform")
    if out["method"] in ("smote", "borderline") and (t["types"] or t["kinds"] != ["FN", "FP"]):
        raise RecipeError(f"{out['method']} is not targeted: leave target.types / target.kinds at their defaults")
    if out["method"] == "external" and not out["params"]["external"]:
        raise RecipeError("method external needs params.external (a jsonl file of generated rows)")
    if out["filter"] is not None:
        bad = set(out["filter"]) - set(CHECKS)
        if bad:
            raise RecipeError(f"unknown filter checks {sorted(bad)}")
    return out


def spec_hash(spec: dict) -> str:
    core = {k: v for k, v in normalize(spec).items() if k not in ("name", "note", "parent")}
    ext = core["params"].get("external")
    if ext and Path(ext).exists():      # the content of an external file is part of the recipe
        core["params"] = {**core["params"], "external_md5": hashlib.md5(Path(ext).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]
