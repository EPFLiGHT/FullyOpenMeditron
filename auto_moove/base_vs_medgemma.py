"""Table tab:wtl_base_medgemma: do the bases also tie MedGemma-27B on AutoMOOVE?

tab:wtl's statistics (iclr_clean_ci.wtl_fig: per judge with an order flip as a
tie, and the three-judge majority) for Gemma-3-27B-IT and Apertus-70B-Instruct
against MedGemma-27B, next to their MeditronFO finetunes against it. The base
runs come from auto_moove/launch_base_vs_medgemma.sh.

    .venv/bin/python auto_moove/base_vs_medgemma.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tech_reports" / "figures"))
from iclr_clean_ci import B, SCORE, auto_moove, interval  # noqa: E402

JUDGES = ("gemma-4-31B-it", "Qwen3.8-27B", "Muse-Glimmer-30B")
MG = "medgemma-27b-text-it"
PAIRS = (("Gemma-3-27B-MeditronFO", "gemma_3_27b_meditronFO_gptoss_v1"),
         ("Gemma-3-27B-IT", "gemma-3-27b-it"),
         ("Apertus-70B-MeditronFO", "apertus_70b_meditronFO_gptoss_v1_16n"),
         ("Apertus-70B-Instruct", "Apertus-70B-Instruct-2509"))


def flip_votes(m1, judge):
    """wtl_fig's per-judge verdict: an answer-order flip counts as a tie."""
    d = auto_moove(m1, MG, "winner_logprob", judge)
    return {p: "12" if r["verdict"]["winner_ab"] != r["verdict"]["winner_ba"]
            else r["verdict"]["averaged_judge_vote"]
            for p, r in d.items() if r["judge_vote"] in SCORE}


def majority(v):
    common = sorted(set.intersection(*(set(x) for x in v.values())))
    return {p: max(("1", "2", "12"), key=[x[p] for x in v.values()].count)
            if len({x[p] for x in v.values()}) < 3 else "12" for p in common}


def row(votes):
    vs = list(votes.values())
    xs = 100 * np.array([SCORE[v] for v in vs])
    idx = np.random.default_rng(0).integers(0, len(xs), (B, len(xs)))   # as in wtl_fig
    pt, lo, hi = interval(xs[idx].mean(1), xs.mean())
    return f"{vs.count('1'):4d} {vs.count('12'):4d} {vs.count('2'):4d}  {pt:5.1f} [{lo:.1f}-{hi:.1f}]"


print(f"vs {MG}: win tie loss  win rate (ties half) [95% bootstrap]")
for name, m1 in PAIRS:
    by_judge = {}
    for j in JUDGES:
        try:
            by_judge[j] = flip_votes(m1, j)
        except IndexError:
            print(f"{name:24s} {j:18s} (no run yet)")
    for j, v in by_judge.items():
        print(f"{name:24s} {j:18s} n={len(v)} {row(v)}")
    if len(by_judge) == len(JUDGES):
        v = majority(by_judge)
        print(f"{name:24s} {'majority':18s} n={len(v)} {row(v)}")
    print()
