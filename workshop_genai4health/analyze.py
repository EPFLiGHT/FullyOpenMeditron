#!/usr/bin/env python3
"""Metrics and figures of the workshop AutoMOOVE rerun (see rerun.py).

Per pair: the legacy auto_moove.py metrics over the items whose judge
verdict parsed (the workshop's N): win / tie / loss of the second model of
the pair, net win rate, adjusted win rate (ties as half), mean Likert per
criterion and Delta Likert (per-item mean over criteria, second minus first).
Validation: the legacy check script's leave-one-out kappa test and the
chosen-minus-rejected Likert gaps, from its own functions.

    python analyze.py --plan plan.json --state-dir DIR --out DIR [--figures DIR]
"""
import argparse
import json
import math
import os
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "legacy"))
sys.path.insert(0, str(HERE))
# legacy moove_common imports vllm and torch at the top; only its pure
# functions are used here, so stub what the login venv lacks
for mod in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "torch"):
    if mod not in sys.modules:
        try:
            __import__(mod)
        except Exception:
            m = types.ModuleType(mod)
            m.LLM = m.SamplingParams = m.destroy_model_parallel = None
            m.Tensor = type("Tensor", (), {})   # scipy probes torch.Tensor
            sys.modules[mod] = m

import rerun  # noqa: E402
from moove_common import (CRITERIA, extract_judge_data, unswap_scores,  # noqa: E402
                          unswap_winner, winner_to_moove_vote, safe_int, bootstrap_ci)
import auto_moove_check_distinguishable as chk  # noqa: E402


def length_r(plan, state, task, judged, swaps, prompts):
    """Length effect: r between log((words1+1)/(words2+1)) and
    the first model's win score (1 / 0.5 / 0)."""
    m1, m2 = plan["pairs"][task]
    a1, a2 = rerun.answers_of(state, m1), rerun.answers_of(state, m2)
    lr, sc = [], []
    for i, (p, swap) in enumerate(zip(prompts, swaps)):
        r = judged.get(i)
        if r is None:
            continue
        win = unswap_winner(extract_judge_data(r["raw"])["winner"], swap)
        if win not in ("Model 1", "Model 2", "Tie"):
            continue
        h = rerun.phash(p)
        lr.append(math.log((len(a1[h].split()) + 1) / (len(a2[h].split()) + 1)))
        sc.append({"Model 1": 1.0, "Tie": 0.5, "Model 2": 0.0}[win])
    return float(np.corrcoef(lr, sc)[0, 1]) if len(sc) > 2 else None


def pair_metrics(plan, state, task):
    prompts, _, swaps = rerun.load_pair_prompts(plan["full_moove"])
    judged, stale = rerun.pair_verdicts(plan, state, task)   # verdicts on the current answers
    w1 = w2 = tie = fail = 0
    scores = {1: defaultdict(list), 2: defaultdict(list)}
    deltas = []
    for i, swap in enumerate(swaps):
        r = judged.get(i)
        if r is None:
            continue
        jd = extract_judge_data(r["raw"])
        win = unswap_winner(jd["winner"], swap)
        if win not in ("Model 1", "Model 2", "Tie"):
            fail += 1
            continue
        w1 += win == "Model 1"
        w2 += win == "Model 2"
        tie += win == "Tie"
        s1, s2 = unswap_scores(jd, swap)
        d = []
        for c in CRITERIA:
            if s1.get(c) is not None and s2.get(c) is not None:
                scores[1][c].append(s1[c])
                scores[2][c].append(s2[c])
                d.append(s2[c] - s1[c])
        if d:
            deltas.append(sum(d) / len(d))
    n = w1 + w2 + tie
    out = {"task": task, "models": plan["pairs"][task], "judged": len(judged), "stale": len(stale),
           "n": n, "parse_failures": fail}
    if n:
        out.update(win=w2 / n, tie=tie / n, loss=w1 / n, net=(w2 - w1) / n,
                   adjusted_win=(w2 + tie / 2) / n,
                   delta_likert=float(np.mean(deltas)) if deltas else None,
                   likert_first={c: float(np.mean(v)) for c, v in scores[1].items()},
                   likert_second={c: float(np.mean(v)) for c, v in scores[2].items()},
                   length_r=length_r(plan, state, task, judged, swaps, prompts))
    return out


def validation(plan, state):
    grouped, keys, swaps = rerun.load_val_pairs(plan["full_moove"])
    judged = rerun.judged_of(state, "val")
    votes, fails = {}, 0
    jd_tot, hd_tot = defaultdict(float), defaultdict(float)
    jn, hn = defaultdict(int), defaultdict(int)
    for i, (k, swap) in enumerate(zip(keys, swaps)):
        r = judged.get(i)
        if r is None:
            continue
        jd = extract_judge_data(r["raw"])
        v = winner_to_moove_vote(jd["winner"], swap)
        if v is None:
            fails += 1
            continue
        votes[k] = v
        j1, j2 = unswap_scores(jd, swap)
        for row in grouped[k]:
            hv = str(row["vote"])
            if hv not in ("1", "2"):
                continue
            ev = row.get("evaluations") or {}
            jc, jr = chk._chosen_rejected(j1, j2, hv)
            hc, hr = chk._chosen_rejected(ev.get("first") or {}, ev.get("second") or {}, hv)
            for c in CRITERIA:
                if jc.get(c) is not None and jr.get(c) is not None:
                    jd_tot[c] += jc[c] - jr[c]
                    jn[c] += 1
                a, b = safe_int(hc.get(c)), safe_int(hr.get(c))
                if a is not None and b is not None:
                    hd_tot[c] += a - b
                    hn[c] += 1
    sub = {k: grouped[k] for k in keys}
    t = chk.compute_triplet_test(sub, votes, min_items=10)
    out = {"judged": len(judged), "parse_failures": fails,
           "likert_gap_judge": {c: jd_tot[c] / jn[c] for c in CRITERIA if jn[c]},
           "likert_gap_human": {c: hd_tot[c] / hn[c] for c in CRITERIA if hn[c]}}
    for tag in ("wt", "nt"):
        ks = np.array([k for k, _ in t[f"human_kappas_{tag}"].values()])
        jk = t[f"judge_kappa_{tag}"]
        lo, hi = bootstrap_ci((ks,), np.mean, n_resamples=2000)
        sd = ks.std(ddof=1)
        out[tag] = {"n_raters": len(ks), "human_mean": ks.mean(), "human_std": sd,
                    "human_median": float(np.median(ks)), "human_mean_ci": [lo, hi],
                    "judge_kappa": jk, "judge_kappa_ci": list(t[f"judge_kappa_{tag}_ci"]),
                    "judge_items": t[f"n_judge_items_{tag}"],
                    "judge_percentile": float((ks < jk).mean() * 100),
                    "judge_z": float((jk - ks.mean()) / sd)}
    return out


# ---------------------------------------------------------------------------
# Figures, in the style of the workshop's win_tie_loss_*.pdf and
# its radar figure (likerts_radar_plot_lib.py)
# ---------------------------------------------------------------------------

GREEN, GREY, RED = "#5fa65d", "#bdbdbd", "#d95f5f"


def wtl_figure(rows, path, comparators=None, logo=None, n_fo=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.3, 3.6))
    ys = np.arange(len(rows))[::-1]
    for y, (label, m) in zip(ys, rows):
        left = 0
        for val, col in ((m["win"], GREEN), (m["tie"], GREY), (m["loss"], RED)):
            ax.barh(y, val * 100, left=left, color=col, height=0.62)
            if val >= 0.07:
                ax.text(left + val * 50, y, f"{val * 100:.1f}%", ha="center", va="center",
                        color="white", fontsize=12, fontweight="bold")
            left += val * 100
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=12, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, GREY, RED)]
    ax.legend(handles, ["Win", "Tie", "Loss"], loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, frameon=False, prop={"weight": "bold", "size": 12})
    # the bracket spans the MeditronFO rows only (the first n_fo)
    lo = 1 - (n_fo or len(rows)) / len(rows)
    ax.annotate("", xy=(-0.26, lo), xytext=(-0.26, 1.0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-", lw=1.5))
    ax.text(-0.31, (lo + 1) / 2, "Meditron-FO", rotation=90, ha="center", va="center",
            transform=ax.transAxes, fontsize=15, fontweight="bold")
    if comparators is None:
        ax.annotate("", xy=(1.03, 0.0), xytext=(1.03, 1.0), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", lw=1.5))
        ax.text(1.07, 0.5, "Base comparator", rotation=-90, ha="center", va="center",
                transform=ax.transAxes, fontsize=12, fontweight="bold")
    else:
        for y, c in zip(ys, comparators):
            ax.text(101.5, y, c, ha="left", va="center", color="#888888",
                    fontsize=12, fontweight="bold")
        ax.text(101.5, len(rows) - 0.35, "Base comparator", ha="left", va="bottom",
                fontsize=12, fontweight="bold")
    if logo is not None:
        img = plt.imread(logo)
        ia = fig.add_axes([0.11, 0.84, 0.09, 0.18])
        ia.imshow(img)
        ia.axis("off")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def radar_figure(first_label, second_label, m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import likerts_radar_plot_lib as rp
    order = rp.CRITERIA_ORDER
    s1 = [m["likert_first"][c] for c in order]
    s2 = [m["likert_second"][c] for c in order]
    # floors that give round ticks (make_radar draws 6 rings): 0.2 / 0.4 / 0.6
    rmin = max(r for r in (4.0, 3.0, 2.0) if r <= min(s1 + s2))
    rp.make_radar({"model1_label": first_label, "model2_label": second_label,
                   "model1_scores": s1, "model2_scores": s2, "filename": str(path)},
                  rmin=rmin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figures")
    ap.add_argument("--logo")
    args = ap.parse_args()
    plan = json.loads(os.path.expandvars(open(args.plan).read()))   # $SCRATCH in the model paths
    rerun.LIMIT = plan.get("limit", 0)
    state, out = Path(args.state_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"pairs": {t: pair_metrics(plan, state, t) for t in plan["pairs"]
                     if rerun.judged_of(state, t)}}
    if rerun.judged_of(state, "val"):
        res["validation"] = validation(plan, state)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    for t, m in res["pairs"].items():
        if m["n"]:
            print(f"{t:20} n={m['n']:5} fail={m['parse_failures']:4} win={m['win']*100:5.1f} "
                  f"tie={m['tie']*100:5.1f} loss={m['loss']*100:5.1f} net={m['net']*100:+5.1f} "
                  f"adj={m['adjusted_win']*100:5.1f} dLik={m['delta_likert']:+.2f} lenR={m['length_r']:+.2f}")
    if "validation" in res:
        v = res["validation"]
        for tag in ("wt", "nt"):
            x = v[tag]
            print(f"val {tag}: raters={x['n_raters']} human mean={x['human_mean']:.3f} "
                  f"(sd {x['human_std']:.3f}) median={x['human_median']:.3f} "
                  f"judge={x['judge_kappa']:.3f} {x['judge_kappa_ci']} pct={x['judge_percentile']:.1f} "
                  f"z={x['judge_z']:+.2f}")
    if args.figures:
        fd = Path(args.figures)
        P = res["pairs"]
        need_left = ["p_a70", "p_a8", "p_olmo", "p_e22"]
        if all(P.get(k, {}).get("n") for k in need_left):
            wtl_figure([("Apertus-70B", P["p_a70"]), ("Apertus-8B", P["p_a8"]),
                        ("OLMo-2-32B", P["p_olmo"]), ("EuroLLM-22B", P["p_e22"])],
                       fd / "win_tie_loss_fully_open.pdf", logo=args.logo)
        need_right = ["p_gemma_base", "p_medgemma", "p_a70_medgemma", "p_gemmait_medgemma"]
        if all(P.get(k, {}).get("n") for k in need_right):
            wtl_figure([("Gemma-3-27B", P["p_gemma_base"]), ("Gemma-3-27B", P["p_medgemma"]),
                        ("Apertus-70B", P["p_a70_medgemma"]), ("Gemma-3-27B-IT", P["p_gemmait_medgemma"])],
                       fd / "win_tie_loss_medgemma.pdf",
                       comparators=["Gemma-3-27B-IT", "MedGemma", "MedGemma", "MedGemma"], logo=args.logo,
                       n_fo=3)
        if P.get("p_medgemma", {}).get("n"):
            radar_figure("MedGemma-27B (baseline)", "Gemma-3-27B-MeditronFO", P["p_medgemma"],
                         fd / "radar_gemma27b.pdf")
        if P.get("p_a70", {}).get("n"):
            radar_figure("Apertus-70B (baseline)", "Apertus-70B-MeditronFO", P["p_a70"],
                         fd / "radar_apertus70b.pdf")


if __name__ == "__main__":
    main()
