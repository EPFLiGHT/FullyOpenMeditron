#!/usr/bin/env python3
# tech_reports/figures/curated_qa_only.py

"""
The "Curated QA only" rows of Table tab:corpus_ablations: Apertus-8B and -70B trained on Curated QA only,
next to the full-corpus model and the model without Curated QA ("synthetic only"). Same loaders, scores and
bootstrap as iclr_clean_ci.py; AutoMOOVE: Gemma-4, winner log-prob with an order flip a tie, and the mean of
the five moove_pref criteria, both against the Instruct model of the same size.

.venv/bin/python tech_reports/figures/curated_qa_only.py

Writes curated_qa_only.json next to this file and prints the rows. Differences are paired: both models
resampled on the same items (B = 2000).
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
from pathlib import Path

import numpy as np

import iclr_clean_ci as C
import iclr_pref as P

HERE = Path(__file__).resolve().parent
C.RUN |= {"only_curated_qa": "apertus_8b_meditronfo_gptoss_v1_only_curated_qa_3533613",
          "only_curated_qa_70b": "apertus_70b_meditronfo_gptoss_v1_only_curated_qa_3533615"}
C.HBNAME |= {"only_curated_qa": "meditronFO_gptoss_8b_only_curated_qa",
             "only_curated_qa_70b": "meditronFO_gptoss_70b_only_curated_qa"}

# size: (base key, full key, no-Curated-QA key, only-Curated-QA key, AutoMOOVE names, base AutoMOOVE name)
SIZES = {
    "8b": ("apertus8b", "apertus8b_gptoss", "no_curated_qa", "only_curated_qa",
           {"full": "apertus_8b_meditronFO_gptoss_v1",
            "no": "apertus_8b_meditronFO_gptoss_v1_no_curated_qa",
            "only": "apertus_8b_meditronFO_gptoss_v1_only_curated_qa"}, "Apertus-8B-Instruct-2509"),
    "70b": ("apertus70b", "apertus70b_gptoss", "no_curated_qa_70b", "only_curated_qa_70b",
            {"full": "apertus_70b_meditronFO_gptoss_v1_16n",
             "no": "apertus_70b_meditronFO_gptoss_v1_no_curated_qa",
             "only": "apertus_70b_meditronFO_gptoss_v1_only_curated_qa"}, "Apertus-70B-Instruct-2509"),
}
ROWS = ("base", "full", "no", "only")


def win(m1, m2):
    """{question: 0 / 50 / 100}, an answer-order flip a tie, as in ablations_am_fig."""
    d = C.auto_moove(m1, m2, "winner_logprob")
    return {p: 100 * C.SCORE["12" if r["verdict"]["winner_ab"] != r["verdict"]["winner_ba"]
                             else r["verdict"]["averaged_judge_vote"]]
            for p, r in d.items() if r["judge_vote"] in C.SCORE}


def pref(m1, m2):
    """{question: mean of the five criterion scores, in %}."""
    return {q: 100 * np.mean(list(v.values())) for q, v in P.load(m1, m2).items()}


def block(boot, point, keys):
    """Each key's level, and only - full / only - no, paired."""
    i = {k: n for n, k in enumerate(keys)}
    out = {k: C.pair_ci(boot, point, i[k]) for k in keys}
    out["only_minus_full"] = C.pair_ci(boot, point, i["only"], i["full"])
    if "no" in i:
        out["only_minus_no"] = C.pair_ci(boot, point, i["only"], i["no"])
    return out


def main():
    C.rng = np.random.default_rng(11)
    res = {}
    for size, (base, full, no, only, am, am_base) in SIZES.items():
        keys = dict(zip(ROWS, (base, full, no, only)))
        r = {}
        bs, pt = C.mcqa_boot([C.medbench(keys[k]) for k in ROWS])
        r["mcqa"] = block(bs, pt, ROWS)
        bs, pt = C.item_boot([C.ifeval(keys[k]) for k in ROWS])
        r["ifeval"] = block(bs, pt, ROWS)
        bs, pt = C.item_boot([C.healthbench(keys[k], "full_gemma4")[0] for k in ROWS], clip=True)
        r["hb"] = block(bs, pt, ROWS)
        am_rows = ("full", "no", "only")
        bs, pt = C.item_boot([win(am[k], am_base) for k in am_rows])
        r["automoove"] = block(bs / 100, pt / 100, am_rows)
        bs, pt = C.item_boot([pref(am[k], am_base) for k in am_rows])
        r["pref"] = block(bs / 100, pt / 100, am_rows)
        res[size] = r
    json.dump(res, open(HERE / "curated_qa_only.json", "w"), indent=1)

    f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    d = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    for size, r in res.items():
        print(f"\n== Apertus-{size.upper()}")
        for m in ("mcqa", "ifeval", "hb", "automoove", "pref"):
            print(f"{m:10s} " + "  ".join(f"{k}={f(r[m][k])}" for k in ROWS if k in r[m]))
            print(f"{'':10s} only-full={d(r[m]['only_minus_full'])}  only-no={d(r[m]['only_minus_no'])}")


if __name__ == "__main__":
    main()
