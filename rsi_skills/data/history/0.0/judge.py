"""LLM judge (OpenAI, a different vendor from the Claude generator; PaDA-Agent's separation).
Scores REALISM only (1-10) in batches of 10, with a one-line reason used as regeneration feedback.
Why realism only: a first version also scored "label fit"; the judge answered that the label of an Elliptic++ address
record is not assessable from its statistics and scored even real seeds 5-6, rejecting >90% of candidates. Labels of
generated rows are fixed by construction (the seed's label), so the judge checks plausibility only.
The keep-threshold is calibrated on REAL pool rows (calibrate()): the highest t with >= 90% of real rows scoring >= t.
"""
import json

import llm

SYSTEM = ("You are a strict quality checker for synthetic training data. Each record is the lifetime statistics of a "
          "Bitcoin address from the Elliptic++ dataset (BTC amounts, fees, block numbers between about 391000 and "
          "488000, counts). You judge whether a record looks like a plausible real address record.")

PROMPT = """Score each record's realism from 1 to 10: is it internally consistent and plausible for a real Bitcoin
address? Odd-but-possible values are fine; impossible or absurd combinations are not. Keep reasons under 20 words.
Return only JSON: [{{"i": <index>, "score": <int>, "reason": "<text>"}}, ...]

Records:
{records}"""


def judge(records, labels=None, pattern="", tag="judge"):
    """records: list of feature dicts. Returns list of (score, reason)."""
    out = [None] * len(records)
    for s in range(0, len(records), 10):
        chunk = records[s:s + 10]
        txt = "\n".join(json.dumps({"i": i, "features": r}, separators=(",", ":")) for i, r in enumerate(chunk))
        try:
            rep = llm.extract_json(llm.gpt(PROMPT.format(records=txt), system=SYSTEM, max_tokens=2000, tag=tag))
            for d in rep:
                i = int(d["i"])
                if 0 <= i < len(chunk):
                    out[s + i] = (int(d["score"]), str(d.get("reason", ""))[:200])
        except Exception as e:   # noqa: BLE001 - an unparsable judge reply scores the chunk as unknown
            for i in range(len(chunk)):
                out[s + i] = (None, f"judge_error: {str(e)[:80]}")
    return [o if o is not None else (None, "missing") for o in out]


def calibrate(real_records, target=0.9, tag="judge_calibration"):
    """Highest integer threshold t such that >= target of real records score >= t; also returns the score histogram."""
    sc = [x for x, _ in judge(real_records, tag=tag) if x is not None]
    hist = {t: sum(v == t for v in sc) for t in range(1, 11)}
    t_best = 1
    for t in range(1, 11):
        if sum(v >= t for v in sc) / len(sc) >= target:
            t_best = t
    return t_best, hist, len(sc)
