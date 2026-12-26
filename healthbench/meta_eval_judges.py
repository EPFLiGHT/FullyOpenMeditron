#!/usr/bin/env python3
# healthbench/meta_eval_judges.py
"""
HealthBench grader against physicians: how well does a judge grade HealthBench rubric items, measured
against the physicians on OpenAI's HealthBench meta-evaluation set (the paper's "Grader against
physicians" paragraph).

The set (meta_eval.jsonl, fetched by fetch_data.sh from
https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl)
has 29,511 (conversation + completion, consensus criterion) rows, each labelled
met / not met by 2-5 of 186 physicians, over 34 consensus clusters.

Two subcommands:

  grade      Grade every row with one vLLM judge, with HealthBench's GRADER_TEMPLATE as healthbench.py
             grades, and write its verdicts to meta_eval/<label>.jsonl (+ <label>.timing.json).
  summarize  Score every judge in meta_eval/ against the physicians
             and write meta_eval_summary.{json,md}.

The score is simple-evals' healthbench_meta_eval metric: the grader is
compared with each physician label, precision and recall per class, F1 per
class, and their mean ("pairwise_model_f1_balanced", macro F1). Physicians get
the same score leave-one-out against the other physicians on the row, one
score per physician, averaged. Intervals are a bootstrap over conversations.

The set is read from $HEALTHBENCH_DATA_DIR (default data/healthbench/ in the repo).

  bash healthbench/fetch_data.sh
  bash new_launch.sh --requirements none healthbench/meta_eval_judges.py grade \
      --judge google/gemma-4-31B-it --label gemma4_31b_t0.1 --temperature 0.1 --tp 4
  .venv/bin/python healthbench/meta_eval_judges.py summarize
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
META_PATH = Path(os.environ.get("HEALTHBENCH_DATA_DIR", ROOT.parent / "data" / "healthbench")) / "meta_eval.jsonl"
OUT_DIR = ROOT / "meta_eval"


def load_rows(n: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in META_PATH.open()]
    if n:   # a fixed subsample of whole conversations, for smoke tests
        rng = np.random.default_rng(0)
        pids = sorted({r["prompt_id"] for r in rows})
        keep = set(rng.choice(pids, size=min(n, len(pids)), replace=False))
        rows = [r for r in rows if r["prompt_id"] in keep]
    return rows


def conversation_str(row: dict) -> str:
    """The conversation with the graded completion as its last turn, as simple-evals renders it."""
    convo = row["prompt"] + [{"role": "assistant", "content": row["completion"]}]
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in convo)


# ---- grade: vLLM judges ----------------------------------------------------

def grade_vllm(rows, args) -> tuple[list[dict], dict]:
    sys.path.insert(0, str(ROOT))
    from healthbench import GRADER_TEMPLATE, parse_json_to_dict, free_vram
    from vllm import LLM, SamplingParams
    import torch

    prompts = [[{"role": "user", "content": GRADER_TEMPLATE
                 .replace("<<conversation>>", conversation_str(r))
                 .replace("<<rubric_item>>", r["rubric"])}] for r in rows]
    tp = args.tp if args.tp > 0 else torch.cuda.device_count()
    t_load = time.monotonic()
    llm = LLM(model=args.judge, tensor_parallel_size=tp, gpu_memory_utilization=args.utilization,
              trust_remote_code=True, max_model_len=args.max_model_len, **(args.llm_kwargs or {}))
    tok = llm.get_tokenizer()
    formatted = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True,
                                         **(args.chat_template_kwargs or {})) for p in prompts]
    print(f">>> first judge prompt ends: {formatted[0][-200:]!r}")
    load_s = time.monotonic() - t_load

    # As healthbench.py: retry unparseable verdicts with the temperature raised
    # 0.2 per attempt (capped at 1.0); whatever is still unparsed counts as
    # not met, and the count is reported. Only the first pass is timed, so the
    # throughput is that of one grading pass.
    texts, verdicts = [None] * len(rows), [None] * len(rows)
    pending, first = list(range(len(rows))), {}
    for attempt in range(args.max_retries + 1):
        if not pending:
            break
        temp = min(1.0, args.temperature + 0.2 * attempt) if attempt else args.temperature
        sp = SamplingParams(temperature=temp, max_tokens=args.max_tokens, seed=args.seed + attempt)
        t0 = time.monotonic()
        outs = llm.generate(prompts=[formatted[i] for i in pending], sampling_params=sp)
        if attempt == 0:
            first = {"wall_s": time.monotonic() - t0,
                     "prompt_tokens": sum(len(o.prompt_token_ids) for o in outs),
                     "output_tokens": sum(len(o.outputs[0].token_ids) for o in outs)}
        nxt = []
        for i, o in zip(pending, outs):
            texts[i] = o.outputs[0].text.strip()
            v = parse_json_to_dict(texts[i]).get("criteria_met")
            if isinstance(v, bool):
                verdicts[i] = v
            else:
                nxt.append(i)
        if attempt == 0:
            first["unparsed"] = len(nxt)
        pending = nxt
    del llm
    free_vram()

    out = [{"criteria_met": bool(v), "parsed": v is not None, "explanation": t}
           for v, t in zip(verdicts, texts)]
    timing = {"backend": "vllm", "tp": tp, "gpus": tp, "load_s": load_s, "calls": len(rows),
              "unparsed_after_retries": len(pending), **first}
    timing["calls_per_s"] = len(rows) / first["wall_s"]
    timing["calls_per_gpu_s"] = timing["calls_per_s"] / tp
    return out, timing


def cmd_grade(args):
    rows = load_rows(args.examples)
    print(f">>> {len(rows)} rows, judge {args.judge}, label {args.label}")
    out, timing = grade_vllm(rows, args)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.label}.jsonl"
    with path.open("w") as f:
        for r, o in zip(rows, out):
            f.write(json.dumps({"completion_id": r["completion_id"], "category": r["category"],
                                "rubric": r["rubric"], **o}, ensure_ascii=False) + "\n")
    timing.update(judge=args.judge, temperature=args.temperature, rows=len(rows))
    (OUT_DIR / f"{args.label}.timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))
    print(f">>> wrote {path}")


# ---- summarize -------------------------------------------------------------

def pair_counts(self_preds, others_list):
    """(tp, fp, fn, tn) over every (rater, other label) pair, positive = met."""
    c = np.zeros(4)
    for s, others in zip(self_preds, others_list):
        for o in others:
            c[(0 if o else 1) if s else (2 if o else 3)] += 1
    return c


def f1_balanced(c) -> float:
    """simple-evals' pairwise f1_balanced: mean of the F1 of 'met' and of 'not met'.
    As there, a class's F1 is undefined (nan) when its precision or recall has
    no denominator, i.e. the rater or the others never used that label."""
    tp, fp, fn, tn = c
    f1 = lambda t, p, n: 2 * t / (2 * t + p + n) if t + p and t + n else float("nan")
    return (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2


def bootstrap(per_prompt: np.ndarray, B=1000, seed=0) -> np.ndarray:
    """Macro F1 over B resamples of conversations; per_prompt is (prompts, judges, 4) counts."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, per_prompt.shape[0], size=(B, per_prompt.shape[0]))
    sums = np.stack([per_prompt[i].sum(0) for i in idx])          # (B, judges, 4)
    return np.apply_along_axis(f1_balanced, -1, sums)             # (B, judges)


def cmd_summarize(args):
    rows = load_rows()
    key = lambda r: (r["completion_id"], r["rubric"])
    by_key = {key(r): r for r in rows}
    judges = {}
    for p in sorted(OUT_DIR.glob("*.jsonl")):
        g = [json.loads(l) for l in p.open()]
        if len(g) != len(rows):
            print(f"skip {p.stem}: {len(g)} of {len(rows)} rows (a smoke test?)")
            continue
        judges[p.stem] = {(x["completion_id"], x["rubric"]): x for x in g}
    names = list(judges)

    # pooled and per-cluster scores
    res = {}
    for n in names:
        preds = [judges[n][key(r)]["criteria_met"] for r in rows]
        c = pair_counts(preds, [r["binary_labels"] for r in rows])
        clusters = defaultdict(lambda: np.zeros(4))
        for r, s in zip(rows, preds):
            clusters[r["category"]] += pair_counts([s], [r["binary_labels"]])
        tim = json.loads((OUT_DIR / f"{n}.timing.json").read_text())
        res[n] = {"f1_balanced": f1_balanced(c),
                  "cluster_mean_f1_balanced": float(np.nanmean([f1_balanced(v) for v in clusters.values()])),
                  "pred_pos_rate": float(np.mean(preds)),
                  "unparsed": sum(not judges[n][key(r)]["parsed"] for r in rows),
                  "per_cluster": {k: f1_balanced(v) for k, v in sorted(clusters.items())},
                  "timing": tim}

    # physicians, leave-one-out, one score per physician then the mean (and pooled)
    per_phys = defaultdict(lambda: np.zeros(4))
    pooled = np.zeros(4)
    for r in rows:
        labs = r["binary_labels"]
        for i, pid in enumerate(r["anonymized_physician_ids"]):
            c = pair_counts([labs[i]], [labs[:i] + labs[i + 1:]])
            per_phys[pid] += c
            pooled += c
    phys_scores = [f1_balanced(c) for c in per_phys.values()]
    phys = {"mean_over_physicians": float(np.nanmean(phys_scores)),
            "pooled": f1_balanced(pooled), "physicians": int(np.sum(~np.isnan(phys_scores))),
            "pos_rate": float(np.mean([x for r in rows for x in r["binary_labels"]]))}

    # bootstrap over conversations: intervals, and paired differences to the reference judge
    pids = sorted({r["prompt_id"] for r in rows})
    pix = {p: i for i, p in enumerate(pids)}
    per_prompt = np.zeros((len(pids), len(names), 4))
    for r in rows:
        for j, n in enumerate(names):
            per_prompt[pix[r["prompt_id"]], j] += pair_counts([judges[n][key(r)]["criteria_met"]],
                                                              [r["binary_labels"]])
    boots = bootstrap(per_prompt)
    ref = args.reference if args.reference in names else None
    for j, n in enumerate(names):
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        res[n]["ci95"] = [float(lo), float(hi)]
        if ref and n != ref:
            d = boots[:, j] - boots[:, names.index(ref)]
            res[n][f"diff_vs_{ref}"] = {"mean": float(res[n]["f1_balanced"] - res[ref]["f1_balanced"]),
                                        "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])]}

    summary = {"rows": len(rows), "conversations": len(pids), "physicians": phys, "judges": res}
    (OUT_DIR / "meta_eval_summary.json").write_text(json.dumps(summary, indent=2))

    lines = [f"# HealthBench meta-eval: judges vs physicians ({len(rows)} rows, {len(pids)} conversations)", "",
             "Macro F1 (simple-evals pairwise_f1_balanced) against each physician label; 95% bootstrap over conversations.", "",
             "| judge | macro F1 | 95% CI | cluster-mean F1 | Δ vs " + (ref or "-") + " | % met | unparsed | calls/s | calls/GPU·s |",
             "|---|---|---|---|---|---|---|---|---|",
             f"| physicians (leave-one-out, mean of {phys['physicians']}) | {phys['mean_over_physicians']:.3f} | | | | {100 * phys['pos_rate']:.1f} | | | |",
             f"| physicians (pooled) | {phys['pooled']:.3f} | | | | | | | |"]
    for n in sorted(names, key=lambda n: -res[n]["f1_balanced"]):
        r, t = res[n], res[n]["timing"]
        d = r.get(f"diff_vs_{ref}")
        ds = f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else ""
        cg = f"{t['calls_per_gpu_s']:.1f}" if "calls_per_gpu_s" in t else ""
        lines.append(f"| {n} | {r['f1_balanced']:.3f} | {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} | "
                     f"{r['cluster_mean_f1_balanced']:.3f} | {ds} | {100 * r['pred_pos_rate']:.1f} | "
                     f"{r['unparsed']} | {t['calls_per_s']:.1f} | {cg} |")
    (OUT_DIR / "meta_eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade")
    g.add_argument("--judge", required=True, help="HF path or name")
    g.add_argument("--label", required=True, help="output name under meta_eval/")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--max-tokens", type=int, default=2048)
    g.add_argument("--max-retries", type=int, default=3)
    g.add_argument("--max-model-len", type=int, default=16384)
    g.add_argument("--tp", type=int, default=0)
    g.add_argument("--utilization", type=float, default=0.90)
    g.add_argument("--llm-kwargs", type=json.loads, default=None)
    g.add_argument("--chat-template-kwargs", type=json.loads, default=None)
    g.add_argument("--examples", type=int, default=None, help="smoke test: this many conversations")
    s = sub.add_parser("summarize")
    s.add_argument("--reference", default="gemma4_31b_t0.1", help="judge the paired differences are taken against")
    args = ap.parse_args()
    {"grade": cmd_grade, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
