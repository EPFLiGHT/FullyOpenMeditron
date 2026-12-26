#!/usr/bin/env python3
# auto_moove/multirater_agreement.py

"""Table tab:multirater: clinician-clinician and judge-clinician agreement on the overall verdict
over every MOOVE pair two or more physicians reviewed, not only the unanimous
ones.

The unanimous-576 set keeps the pairs whose raters all agree, so its
rater-rater kappa is 1 by construction. This rebuilds the triplets with the
same rule as scripts/build_unanimous_eval_set.py (same canonical triplet,
latest review per physician, at least two physicians, no Amharic or Oromo)
but keeps the pairs the raters disagree on.

1. write the pairs (one row per pair, the unanimous-576 format, so
   auto_moove_check.py judges it as it does the 576; "label" is the raters'
   plurality, Equal on a tie at the top, and "rater_labels" every rater's):

   python3.12 auto_moove/multirater_agreement.py --write data/moove/moove_eval_multirater.jsonl

2. judge it, as for the paper's 576 (winner rubric, log-prob scoring, both orders):

   bash new_launch.sh --requirements none auto_moove/auto_moove_check.py \
       --input data/moove/moove_eval_multirater.jsonl \
       --output auto_moove/judge_outputs/judged_multirater_winner_logprob_bidir_gemma4_31b.jsonl \
       --judge google/gemma-4-31B-it --rubric winner --scoring logprob --bidirectional

3. agreement (without --judged: the clinicians only):

   python3.12 auto_moove/multirater_agreement.py --pairs data/moove/moove_eval_multirater.jsonl \
       --judged auto_moove/judge_outputs/judged_multirater_winner_logprob_bidir_gemma4_31b.jsonl

   With --table: the paper's table instead, each review and the judge against
   the plurality of the pair's other reviews (the one other review when there
   are two), all pairs and per model in the pair (model names from --input).

A judge verdict that changes with the answer order counts as Equal, as in
the paper (this reproduces its unanimous-576 kappa, 0.583 / 0.715 log-prob).
Rater-rater kappa pools every two raters of one pair in both orders, as
moove_criteria_agreement.human_human does. "Per review" repeats the judge's
pair verdict against every review; "plurality" compares it with the raters'
plurality, pairs tied at the top left out. The "_ordinal_" entries score the
majority comparisons with the verdicts ordered Model 1 < Equal < Model 2, so
an Equal against a model is a smaller disagreement than Model 1 against
Model 2 (weighted_kappa). The "_alpha_" and "_icc" entries score the same
comparisons with Krippendorff's alpha (kripp_alpha) and the intraclass
correlation (icc); "rater_all_reviews_" scores clinicians against each other
with every review of a pair at once (alpha, one-way ICC(1)).
"""
import argparse, collections, itertools, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_unanimous_eval_set import (CLASSES, canonicalize, language, normalize_text,  # noqa: E402
                                      parse_timestamp, physician_id, stable_gold_id)

VOTE = {"1": "Model 1", "2": "Model 2", "12": "Equal"}


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


ORDER = {"Model 1": 0, "Equal": 1, "Model 2": 2}


def weighted_kappa(a, b, power=1):
    """Cohen's kappa with the verdicts ordered Model 1 < Equal < Model 2: an
    Equal against either model is half a disagreement (power=1, linear
    weights) or a quarter (power=2, quadratic); Model 1 against Model 2 is a
    full one."""
    n = len(a)
    if not n:
        return float("nan")
    w = lambda x, y: (abs(ORDER[x] - ORDER[y]) / 2) ** power
    do = sum(w(x, y) for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    de = sum(ca[x] * cb[y] * w(x, y) for x in ca for y in cb) / (n * n)
    return 1 - do / de if de > 0 else 1.0


def kripp_alpha(units, metric="ordinal"):
    """Krippendorff's alpha over units (one list of verdicts per unit, any
    number of raters, units with fewer than two left out), from the
    coincidence matrix. nominal: every disagreement costs 1; interval: Model 1,
    Equal, Model 2 at -1, 0, +1; ordinal: the distance between two verdicts is
    the number of verdicts ranked between them, from the pooled frequencies."""
    o = collections.Counter()
    for u in units:
        m = len(u)
        if m < 2:
            continue
        for i, x in enumerate(u):
            for k, y in enumerate(u):
                if i != k:
                    o[x, y] += 1 / (m - 1)
    nc = collections.Counter()
    for (x, _), v in o.items():
        nc[x] += v
    n = sum(nc.values())
    cats = sorted(nc, key=ORDER.get)

    def d2(x, y):
        if metric == "nominal":
            return float(x != y)
        if metric == "interval":
            return (ORDER[x] - ORDER[y]) ** 2
        lo, hi = sorted((ORDER[x], ORDER[y]))
        return (sum(nc[c] for c in cats if lo <= ORDER[c] <= hi) - (nc[x] + nc[y]) / 2) ** 2
    do = sum(v * d2(x, y) for (x, y), v in o.items())
    de = sum(nc[x] * nc[y] * d2(x, y) for x in cats for y in cats) / (n - 1) if n > 1 else 0
    return 1 - do / de if de > 0 else 1.0


def icc(a, b, form="2,1"):
    """Two-rater ICC on Model 1, Equal, Model 2 = -1, 0, +1, one row per
    comparison. 2,1: two-way random, absolute agreement, single rater (a
    judge that leans to one side is penalised); 3,1: two-way mixed,
    consistency (it is not)."""
    n = len(a)
    if n < 2:
        return float("nan")
    x = [(ORDER[p] - 1, ORDER[q] - 1) for p, q in zip(a, b)]
    gm = sum(p + q for p, q in x) / (2 * n)
    ssr = 2 * sum(((p + q) / 2 - gm) ** 2 for p, q in x)
    ssc = n * sum((sum(r[c] for r in x) / n - gm) ** 2 for c in (0, 1))
    sse = sum((v - gm) ** 2 for r in x for v in r) - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc, sse / (n - 1)
    den = msr + mse + (2 * (msc - mse) / n if form == "2,1" else 0)
    return (msr - mse) / den if den else 1.0


def icc1(units):
    """One-way random ICC(1), single rater, on -1, 0, +1, for units with
    different numbers of raters (units with fewer than two left out)."""
    units = [[ORDER[v] - 1 for v in u] for u in units if len(u) >= 2]
    s, N = len(units), sum(len(u) for u in units)
    if s < 2:
        return float("nan")
    gm = sum(map(sum, units)) / N
    msb = sum(len(u) * (sum(u) / len(u) - gm) ** 2 for u in units) / (s - 1)
    msw = sum((v - sum(u) / len(u)) ** 2 for u in units for v in u) / (N - s)
    k0 = (N - sum(len(u) ** 2 for u in units) / N) / (s - 1)
    den = msb + (k0 - 1) * msw
    return (msb - msw) / den if den else 1.0


def build(path):
    """{triplet: {rater: (timestamp, label, annotation id)}} and its metadata,
    as the builder groups them."""
    grouped = collections.defaultdict(dict)
    meta = collections.defaultdict(lambda: {"prefix": set(), "care_level": set(), "working_group": set()})
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        canonical, rater = canonicalize(row), physician_id(row)
        if canonical is None or not rater:
            continue
        key, label = canonical
        ts = parse_timestamp(row.get("Creation timestamp"))
        prev = grouped[key].get(rater)
        if prev is None or ts >= prev[0]:
            grouped[key][rater] = (ts, label, normalize_text(row.get("ID")))
        for field, source in (("prefix", "prefix"), ("care_level", "care_level"),
                              ("working_group", "Working group name")):
            v = normalize_text(row.get(source))
            if v:
                meta[key][field].add(v)
    return grouped, meta


def write(args):
    grouped, meta = build(args.input)
    rows, dropped = [], collections.Counter()
    for key in sorted(grouped):
        reviews = grouped[key]
        if len(reviews) < 2:
            continue
        q, a, b = key
        m = meta[key]
        if language({"question": q, "model_1_answer": a, "model_2_answer": b,
                     "prefixes": sorted(m["prefix"])}) != "other":
            dropped["language"] += 1
            continue
        labels = [r[1] for r in reviews.values()]
        counts = collections.Counter(labels)
        top = max(counts.values())
        leaders = [c for c in CLASSES if counts[c] == top]
        rows.append({
            "gold_id": stable_gold_id(key), "question": q, "model_1_answer": a, "model_2_answer": b,
            "label": leaders[0] if len(leaders) == 1 else "Equal",
            "plurality_tied": len(leaders) > 1,
            "n_raters": len(reviews), "unanimous": len(counts) == 1,
            "rater_labels": labels,
            "vote_counts": {c: counts[c] for c in CLASSES},
            "annotation_ids": sorted(r[2] for r in reviews.values()),
            "prefixes": sorted(m["prefix"]), "care_levels": sorted(m["care_level"]),
            "working_groups": sorted(m["working_group"]),
        })
    out = Path(args.write)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} pairs with 2+ raters ({sum(r['unanimous'] for r in rows)} unanimous), "
          f"dropped {dict(dropped)} -> {out}")


def boot(fn, units, n=1000):
    rng = random.Random(0)
    vals = sorted(fn([units[rng.randrange(len(units))] for _ in units]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def rater_rater(pairs, ties=True):
    a, b = [], []
    for p in pairs:
        for x, y in itertools.combinations(p["rater_labels"], 2):
            if not ties and "Equal" in (x, y):
                continue
            a += [x, y]
            b += [y, x]
    return a, b


def per_review(pairs, judge, ties=True):
    h, j = [], []
    for p in pairs:
        v = judge.get(p["gold_id"])
        if v is None:
            continue
        for x in p["rater_labels"]:
            if not ties and "Equal" in (x, v):
                continue
            h.append(x)
            j.append(v)
    return h, j


def plurality(pairs, judge, ties=True):
    h, j = [], []
    for p in pairs:
        v = judge.get(p["gold_id"])
        if v is None or p["plurality_tied"] or (not ties and "Equal" in (p["label"], v)):
            continue
        h.append(p["label"])
        j.append(v)
    return h, j


def loo_majority(pairs, judge=None, ties=True, min_raters=3):
    """Leave-one-out majority, pairs with 3+ raters (min_raters): each review against the
    plurality of the pair's other reviews (skipped when those tie at the top).
    With a judge, the judge's verdict takes the review's place, so both sides
    are scored on the same comparisons. The clinician counterpart of plurality()."""
    h, j = [], []
    for p in pairs:
        labels = p["rater_labels"]
        v = judge.get(p["gold_id"]) if judge is not None else None
        if len(labels) < min_raters or (judge is not None and v is None):
            continue
        for i, x in enumerate(labels):
            counts = collections.Counter(labels[:i] + labels[i + 1:])
            top = max(counts.values())
            leaders = [c for c in CLASSES if counts[c] == top]
            if len(leaders) > 1:
                continue
            y = v if judge is not None else x
            if not ties and "Equal" in (leaders[0], y):
                continue
            h.append(leaders[0])
            j.append(y)
    return h, j


def load_judge(path):
    """{pair: verdict} of an auto_moove_check.py output."""
    judge = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v = r.get("judge_vote")
            # the paper's rule: a verdict that changes with the answer order
            # is Equal (log-prob judge_vote averages the orders instead)
            if r.get("winner_ab") and r.get("winner_ba") and r["winner_ab"] != r["winner_ba"]:
                v = "12"
            if v in VOTE:
                judge[r["pair_key"]] = VOTE[v]
    return judge


# end of the model id in the reviews export -> name in the table: the models of 100 pairs or more
TABLE_MODELS = {"OpenMeditron/Meditron3-70B": "Meditron3-70B",
                "-dpo-bfloat16": "Meditron-DPO", "gpt-4o": "GPT-4o",
                "google/gemini-2.0-flash": "Gemini-2.0-Flash", "google/medgemma-27b-text-it": "MedGemma-27B",
                "deepseek-chat": "DeepSeek-V3", "us.meta.llama3-3-70b-instruct-v1:0": "Llama-3.3-70B",
                "us.anthropic.claude-3-7-sonnet-20250219-v1:0": "Claude-3.7-Sonnet"}


def table(args):
    """tab:multirater: kappa (agreement) of a clinician and of the judge against the plurality of the
    pair's other reviews, ties kept, over all pairs, the unanimous ones and per model in the pair."""
    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    judge = load_judge(args.judged)
    models = collections.defaultdict(set)
    for line in open(args.input, encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            canonical = canonicalize(row)
            if canonical:
                models[stable_gold_id(canonical[0])] |= {row.get("left_Model"), row.get("right_Model")}

    def cell(g, j):
        fn = lambda s: loo_majority(s, j, min_raters=2)
        a, b = fn(g)
        lo, hi = boot(lambda s: kappa(*fn(s)), g)
        return {"kappa": round(kappa(a, b), 3), "ci95": [round(lo, 3), round(hi, 3)],
                "agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 3), "n": len(a)}

    result = {}
    for mid, name in [(None, "All")] + list(TABLE_MODELS.items()):
        g = [p for p in pairs if mid is None or any(str(m).endswith(mid) for m in models[p["gold_id"]])]
        una = [p for p in g if p["unanimous"]]
        r = result[name] = {"pairs": len(g), "unanimous": len(una), "clinician": cell(g, None),
                            "judge": cell(g, judge), "judge_unanimous": cell(una, judge)}
        print(f"{name:18s} {len(g):5d} / {len(una):3d}  " + "  ".join(
            f"{k} {r[k]['kappa']:.3f} ({100 * r[k]['agreement']:.1f}%) {r[k]['ci95']}"
            for k in ("clinician", "judge", "judge_unanimous")))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


def report(args):
    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    judge = load_judge(args.judged) if args.judged else {}
    groups = {"all 2+ raters": pairs,
              "unanimous": [p for p in pairs if p["unanimous"]],
              "not unanimous": [p for p in pairs if not p["unanimous"]]}
    result = {}
    for name, g in groups.items():
        res = {"pairs": len(g)}
        for ties in (True, False):
            tag = "with_ties" if ties else "no_ties"
            measures = [("rater_rater", rater_rater),
                        ("rater_loo_majority", lambda gg, t: loo_majority(gg, None, t))]
            if judge:
                measures += [("judge_per_review", lambda gg, t: per_review(gg, judge, t)),
                             ("judge_plurality", lambda gg, t: plurality(gg, judge, t)),
                             ("judge_loo_majority", lambda gg, t: loo_majority(gg, judge, t))]
            for mname, f in measures:
                fn = (lambda gg, f=f, ties=ties: f(gg, ties)) if mname != "rater_rater" else \
                     (lambda gg, ties=ties: rater_rater(gg, ties))
                a, b = fn(g)
                lo, hi = boot(lambda s: kappa(*fn(s)), g) if g else (None, None)
                res[f"{mname}_{tag}"] = {
                    "kappa": round(kappa(a, b), 3), "ci95": [round(lo, 3), round(hi, 3)] if g else None,
                    "agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 3) if a else None,
                    "n": len(a) // 2 if mname == "rater_rater" else len(a)}
        # ordinal kappa, ties kept (without them it is the plain kappa): against the
        # majority only, the clinician ceiling being the leave-one-out majority
        measures = [("rater_loo_majority", lambda gg: loo_majority(gg, None, True))]
        if judge:
            measures += [("judge_plurality", lambda gg: plurality(gg, judge, True)),
                         ("judge_loo_majority", lambda gg: loo_majority(gg, judge, True))]
        for mname, fn in measures:
            for wname, power in (("linear", 1), ("quadratic", 2)):
                a, b = fn(g)
                lo, hi = boot(lambda s: weighted_kappa(*fn(s), power), g) if g else (None, None)
                res[f"{mname}_ordinal_{wname}"] = {
                    "kappa": round(weighted_kappa(a, b, power), 3),
                    "ci95": [round(lo, 3), round(hi, 3)] if g else None, "n": len(a)}
        # the same comparisons scored by Krippendorff's alpha and the ICC
        stats = [(f"alpha_{m}", lambda a, b, m=m: kripp_alpha(list(zip(a, b)), m))
                 for m in ("nominal", "ordinal", "interval")]
        stats += [(f"icc{f.replace(',', '_')}", lambda a, b, f=f: icc(a, b, f)) for f in ("2,1", "3,1")]
        for mname, fn in measures:
            a, b = fn(g)
            for sname, st in stats:
                lo, hi = boot(lambda s: st(*fn(s)), g) if g else (None, None)
                res[f"{mname}_{sname}"] = {"value": round(st(a, b), 3),
                                           "ci95": [round(lo, 3), round(hi, 3)] if g else None, "n": len(a)}
        # clinicians against each other with every review of a pair at once, which
        # alpha and the one-way ICC allow (kappa needs the pooled rater pairs)
        units = lambda gg: [p["rater_labels"] for p in gg]
        for sname, st in [(f"alpha_{m}", lambda u, m=m: kripp_alpha(u, m)) for m in ("nominal", "ordinal", "interval")] \
                + [("icc1", icc1)]:
            lo, hi = boot(lambda s: st(units(s)), g) if g else (None, None)
            res[f"rater_all_reviews_{sname}"] = {"value": round(st(units(g)), 3),
                                                  "ci95": [round(lo, 3), round(hi, 3)] if g else None,
                                                  "n": sum(len(u) for u in units(g))}
        result[name] = res
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(ROOT / "moove/all_reviews.jsonl"))
    p.add_argument("--write", help="write the pairs here and stop")
    p.add_argument("--pairs", help="the --write output")
    p.add_argument("--judged", help="auto_moove_check.py output on --pairs")
    p.add_argument("--table", action="store_true", help="tab:multirater (needs --judged)")
    p.add_argument("--out", help="also write the agreement JSON here")
    args = p.parse_args()
    write(args) if args.write else table(args) if args.table else report(args)


if __name__ == "__main__":
    main()
