#!/usr/bin/env python3
# workshop_genai4health/legacy/length_analysis.py
"""
Verbosity confound analysis, run entirely off an existing auto_moove output
.jsonl -- no GPU, no regeneration. The answers scored here are exactly the ones
the judge saw, so the length table and the win-rate join cannot disagree.

Prints:
  1. Response length comparison (chars / words / tokens, paired 95% CI)
  2. Win rate vs response length (matched subset, bins, correlation)

usage
  python workshop_genai4health/legacy/length_analysis.py \
    --input auto_moove_apertus_vs_medgemma.jsonl \
    --tokenizer EPFLiGHT/Apertus-70B-MeditronFO \
    --cap 4096
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from moove_common import compute_ci

WIN_SCORE = {"Model 1": 1.0, "Tie": 0.5, "Model 2": 0.0}


def parse_args():
    p = argparse.ArgumentParser(description="Auto MOOVE - length + win rate analysis")
    p.add_argument("--input", required=True, help="auto_moove.py output .jsonl")
    p.add_argument("--tokenizer", default=None,
                   help="Enables token counts. The SAME tokenizer is used for both "
                        "models so the counts are comparable.")
    p.add_argument("--cap", type=int, default=0,
                   help="--max-new-tokens used in the run; reports truncated answers")
    p.add_argument("--bins", type=int, default=5, help="Equal-size bins over log length ratio")
    p.add_argument("--match-tol", type=float, default=0.10,
                   help="Length-matched subset: |log(L1/L2)| <= tol (0.10 = within ~10%%)")
    return p.parse_args()


def _lengths(text, tok):
    text = text or ""
    out = {"chars": len(text), "words": len(text.split())}
    if tok is not None:
        out["tokens"] = len(tok.encode(text, add_special_tokens=False))
    return out


def _rate(scores, label):
    if len(scores) == 0:
        print(f"  {label:<30} n=0")
        return
    pt, ci = compute_ci(list(scores))
    print(f"  {label:<30} n={len(scores):<5} M1 adj. win rate {pt*100:5.1f}% "
          f"(95% CI {ci[0]*100:.1f}% - {ci[1]*100:.1f}%)")


def main():
    args = parse_args()
    if not Path(args.input).exists():
        sys.exit(f"no such file: {args.input}")

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    m1_name = m2_name = "?"
    scores, len1, len2, nl1, nl2 = [], [], [], [], []
    skipped = 0
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            w = (r.get("judge_parsed") or {}).get("actual_winner")
            if w not in WIN_SCORE:
                skipped += 1
                continue
            m1_name, m2_name = r.get("model_1", "?"), r.get("model_2", "?")
            a1 = r.get("model_1_answer") or ""
            a2 = r.get("model_2_answer") or ""
            scores.append(WIN_SCORE[w])
            len1.append(_lengths(a1, tok))
            len2.append(_lengths(a2, tok))
            # crude layout proxy: separates denser formatting from more content
            nl1.append(a1.count("\n") / max(len(a1), 1) * 1000)
            nl2.append(a2.count("\n") / max(len(a2), 1) * 1000)

    if not scores:
        sys.exit(f"no rows with a parsed actual_winner in {args.input}")

    scores = np.array(scores)
    metrics = ["chars", "words"] + (["tokens"] if tok else [])
    primary = "tokens" if tok else "words"

    print("\n" + "=" * 92)
    print(" " * 30 + "RESPONSE LENGTH COMPARISON")
    print("=" * 92)
    print(f"Model 1: {m1_name}")
    print(f"Model 2: {m2_name}")
    print(f"n = {len(scores)} (skipped {skipped} unparsed)   "
          f"tokenizer = {args.tokenizer or 'none, token counts disabled'}\n")
    print(f"{'Metric':<8} | {'M1 mean':>9} | {'M2 mean':>9} | {'M1 med':>8} | {'M2 med':>8} | "
          f"{'Delta (M1-M2), 95% CI':<32} | {'Ratio':>6}")
    print("-" * 100)

    for m in metrics:
        v1 = np.array([d[m] for d in len1], dtype=float)
        v2 = np.array([d[m] for d in len2], dtype=float)
        m1_pt, _ = compute_ci(list(v1))
        m2_pt, _ = compute_ci(list(v2))
        d_pt, d_ci = compute_ci(list(v1 - v2))
        ratio = m1_pt / m2_pt if m2_pt else float("nan")
        delta = f"{d_pt:+.1f} ({d_ci[0]:+.1f} to {d_ci[1]:+.1f})"
        print(f"{m:<8} | {m1_pt:9.1f} | {m2_pt:9.1f} | {np.median(v1):8.1f} | {np.median(v2):8.1f} | "
              f"{delta:<32} | {ratio:5.2f}x")

    p1 = np.array([d[primary] for d in len1], dtype=float)
    p2 = np.array([d[primary] for d in len2], dtype=float)
    lr = np.log((p1 + 1) / (p2 + 1))

    print(f"\nModel 1 longer ({primary}) on {np.mean(p1 > p2)*100:.1f}% of prompts.")
    print(f"Newlines per 1k chars: M1 {np.mean(nl1):.1f}, M2 {np.mean(nl2):.1f}")
    if tok:
        print(f"Chars per token: M1 {np.sum([d['chars'] for d in len1]) / max(np.sum(p1), 1):.2f}, "
              f"M2 {np.sum([d['chars'] for d in len2]) / max(np.sum(p2), 1):.2f} "
              f"(lower = denser formatting, not more content)")
    if args.cap and tok:
        near = args.cap - 5
        print(f"Answers at the {args.cap}-token cap: M1 {np.mean(p1 >= near)*100:.1f}%, "
              f"M2 {np.mean(p2 >= near)*100:.1f}%  (>0 means lengths are right-censored)")

    print("\n" + "=" * 92)
    print(" " * 30 + "WIN RATE vs RESPONSE LENGTH")
    print("=" * 92)
    print(f"Ties counted as 0.5. Length measured in {primary}.\n")

    _rate(scores, "Overall")
    _rate(scores[lr < 0], "Pairs where M1 is SHORTER")
    _rate(scores[np.abs(lr) <= args.match_tol], f"Length-matched (+-{args.match_tol:.0%})")

    print(f"\n  Correlation(log length ratio, win score): r = {np.corrcoef(lr, scores)[0, 1]:+.3f}")

    print(f"\n--- Win rate by length ratio, {args.bins} equal-size bins ---")
    print(f"  {'bin':<5} | {'n':>4} | {'median L1/L2':>13} | {'M1 adj. win rate (95% CI)':<30}")
    print("  " + "-" * 62)
    for i, chunk in enumerate(np.array_split(np.argsort(lr), args.bins), 1):
        pt, ci = compute_ci(list(scores[chunk]))
        print(f"  {i:<5} | {len(chunk):>4} | {float(np.exp(np.median(lr[chunk]))):>12.2f}x | "
              f"{pt*100:5.1f}% ({ci[0]*100:.1f}% - {ci[1]*100:.1f}%)")
    print("=" * 92)


def _self_check():
    pt, ci = compute_ci([1.0, 0.0, 0.5, 1.0])
    assert abs(pt - 0.625) < 1e-9, pt
    assert _lengths("a bb", None) == {"chars": 4, "words": 2}
    assert _lengths(None, None)["chars"] == 0
    assert WIN_SCORE["Tie"] == 0.5
    print("self-check OK")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        main()