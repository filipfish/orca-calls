"""Which Southern Resident pods are probably present, from the call types heard in a bout.

Evidence uses each distinct call type once (repeating a shared call proves nothing new):
a type heard with confidence p supports each pod that uses it by p / (number of pods using it).
A pod's presence is 1 - prod(1 - support) over the types heard. Abstain when no pod reaches 0.6.
Repertoire: reference/repertoire.csv (Ford, Deecke & Pilkington 2026, SFU call library).
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PODS = ("J", "K", "L")
ABSTAIN_BELOW = 0.6


def load_repertoire(path: Path = ROOT / "reference" / "repertoire.csv") -> dict:
    with open(path) as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {r["call_type"]: set(r["pods"].split()) for r in rows}


def bouts(events: list, gap_s: float = 300) -> list:
    """Split time-sorted events (dicts with t seconds) wherever the silence exceeds gap_s."""
    out = []
    for e in sorted(events, key=lambda e: e["t"]):
        if out and e["t"] - out[-1][-1]["t"] <= gap_s:
            out[-1].append(e)
        else:
            out.append([e])
    return out


def pod_guess(bout: list, repertoire: dict) -> dict:
    best = {}
    for e in bout:
        t = e["call_type"]
        if t in repertoire and repertoire[t]:
            best[t] = max(best.get(t, 0.0), float(e["prob"]))
    presence = {}
    for pod in PODS:
        miss = 1.0
        for t, p in best.items():
            if pod in repertoire[t]:
                miss *= 1 - p / len(repertoire[t])
        presence[pod] = round(1 - miss, 4)
    presence["abstain"] = max(presence[p] for p in PODS) < ABSTAIN_BELOW
    presence["types"] = sorted(best)
    return presence
