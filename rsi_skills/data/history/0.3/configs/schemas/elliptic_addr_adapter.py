"""Adapter for Elliptic++ address features: the 55-field rules (repair + check) of Skill V0.1, kept in
../../history/0.1/ (featurize.repair, qc.RULES; verified on 100% of real rows on 2026-11-22).

Interface expected by dgen.schema.DataSpec:  repair(features) -> features,  check(features) -> [violated rule names]
"""
import importlib.util
from pathlib import Path

_V01 = Path(__file__).resolve().parents[2] / "history" / "0.1"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"dgen_v01_{name}", _V01 / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_fz = _load("featurize")
import sys  # noqa: E402

sys.modules.setdefault("featurize", _fz)   # qc.py does `from featurize import ...`
_qc = _load("qc")


def repair(f):
    return {k: float(v) for k, v in _fz.repair(f).items()}


def check(f):
    return [f"elliptic:{n}" for n in _qc.check(f, list(f.keys()))]
