"""Adapter for Elliptic++ address features: the 55-field rules of Skill V0.1 (featurize.repair, qc.RULES).

Imports them read-only from ../../data_generation (V0.1 is not modified). Interface expected by schema.DataSpec:
  repair(features: dict) -> dict     check(features: dict) -> list of violated rule names
"""
import sys
from pathlib import Path

_V01 = Path(__file__).resolve().parents[2] / "data_generation"
sys.path.insert(0, str(_V01))
import featurize as _fz  # noqa: E402
import qc as _qc  # noqa: E402

sys.path.remove(str(_V01))


def repair(f):
    return {k: float(v) for k, v in _fz.repair(f).items()}


def check(f):
    return [f"elliptic:{n}" for n in _qc.check(f, list(f.keys()))]
