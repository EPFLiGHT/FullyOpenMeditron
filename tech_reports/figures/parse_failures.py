#!/usr/bin/env python3
# tech_reports/figures/parse_failures.py
"""
Table tab:parse_failures: answer-parsing failure rates on the medical MCQA
benchmarks, and whether the paper's conclusions hold under another extractor.

For every model of the paper's MCQA table (eval-gen runs of iclr_clean_ci.py's
RUN map) and each of medqa_g, medmcqa_g, pubmedqa_g, medxpertqa_g:

  strict    the paper's filter (strict-final-answer, the rescored samples):
            accuracy and the share of answers it could not read ([invalid])
  lenient   the strict answer where there is one; otherwise a fallback on the
            raw response: the last "answer/option/choice ... X", a bold or
            parenthesised lone letter, a lone letter on the last line, or the
            option whose text the last 400 characters name last
  oracle    unparsed answers counted as correct: the upper bound of what any
            extractor could add

and the finetune-minus-base delta of the four-task mean under each.

    .venv/bin/python tech_reports/figures/parse_failures.py
writes tech_reports/figures/parse_failures.json and prints a table.
"""

import ast
import glob
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from iclr_clean_ci import EVAL, RUN, TASKS, interval, mcqa_boot  # noqa: E402

LETTERS = {"medqa_g": "ABCD", "medmcqa_g": "ABCD", "pubmedqa_g": "ABC", "medxpertqa_g": "ABCDEFGHIJ"}
PAIRS = [  # (base, finetune) as in the paper's MCQA table
    ("apertus8b", "apertus8b_gptoss"), ("apertus70b", "apertus70b_gptoss"),
    ("olmo32b", "olmo32b_ft"), ("euro22b", "euro22b_ft"), ("euro9b", "euro9b_ft"),
    ("gemma27b", "gemma27b_ft"),
]
EXTRA = ["apertus70b_gptoss_rep", "apertus8b_qwen", "apertus70b_qwen", "medgemma"]


def samples(key, task):
    d = EVAL / f"eval-gen_{RUN[key]}" / "*"
    f = sorted(glob.glob(str(d / f"samples_{task}_*_rescored.jsonl")) or glob.glob(str(d / f"samples_{task}_*.jsonl")))[-1]
    return [json.loads(l) for l in open(f, encoding="utf-8")]


def first(x):
    while isinstance(x, list):
        x = x[0] if x else ""
    return x


def options(doc, task):
    """Option letter -> option text, from the harness doc (dict or its repr)."""
    if isinstance(doc, str):
        try:
            doc = ast.literal_eval(doc)
        except Exception:
            return {}
    if task == "medqa_g":
        return {L: str(doc.get(f"ending{i}", "")) for i, L in enumerate("ABCD")}
    if task == "medmcqa_g":
        return {L: str(doc.get(k, "")) for L, k in zip("ABCD", ("opa", "opb", "opc", "opd"))}
    if task == "pubmedqa_g":
        return {"A": "yes", "B": "no", "C": "maybe"}
    opts = doc.get("options")
    if isinstance(opts, dict):
        return {str(k): str(v) for k, v in opts.items()}
    return {}


def lenient(resp, letters, opts):
    L = f"[{letters}]"
    pats = [
        rf"(?i:answer|option|choice)(?:\s+(?i:is|would be|:))?[\s:*(\[{{$\\]*({L})(?![A-Za-z0-9])",
        rf"\*\*\(?({L})\)?[.)]?\*\*",
        rf"\(({L})\)",
    ]
    for p in pats:
        m = re.findall(p, resp)
        if m:
            return m[-1]
    last = resp.strip().splitlines()[-1].strip() if resp.strip() else ""
    m = re.fullmatch(rf"[\s*(\[]*({L})[\s*.)\]]*", last)
    if m:
        return m.group(1)
    tail = resp[-400:].lower()
    best, pos = None, -1
    for k, v in opts.items():
        v = v.strip().lower()
        if len(v) >= 3:
            i = tail.rfind(v)
            if i > pos:
                best, pos = k, i
    return best


ITEMS = {}   # (key, extractor) -> {task: {doc_id: 0/1}}, for the paired intervals


def score(key):
    out = {}
    for t in TASKS:
        n = bad = strict = len_ok = 0
        for r in samples(key, t):
            len_item = None
            n += 1
            pred, gold = str(first(r["filtered_resps"])), r["target"]
            ok = float(r["exact_match"]) == 1.0
            strict += ok
            if pred not in LETTERS[t]:
                bad += 1
                alt = lenient(str(first(r["resps"])), LETTERS[t], options(r["doc"], t))
                len_ok += alt == gold
                len_item = float(alt == gold)
            else:
                len_ok += ok
                len_item = float(ok)
            ITEMS.setdefault((key, "strict"), {}).setdefault(t, {})[r["doc_id"]] = float(ok)
            ITEMS.setdefault((key, "lenient"), {}).setdefault(t, {})[r["doc_id"]] = len_item
        out[t] = {"n": n, "unparsed": bad / n, "strict": strict / n, "lenient": len_ok / n,
                  "oracle": (strict + bad) / n}
    for m in ("unparsed", "strict", "lenient", "oracle"):
        out.setdefault("mean", {})[m] = sum(out[t][m] for t in TASKS) / len(TASKS)
    return out


def main():
    res = {k: score(k) for k in [k for p in PAIRS for k in p] + EXTRA}
    deltas = {}
    for b, f in PAIRS:
        deltas[f"{f}-{b}"] = {m: res[f]["mean"][m] - res[b]["mean"][m] for m in ("strict", "lenient", "oracle")}
        for m in ("strict", "lenient"):   # paired 95% interval, points; each task resampled once for both
            boot, point = mcqa_boot([ITEMS[(f, m)], ITEMS[(b, m)]])
            deltas[f"{f}-{b}"][f"{m}_ci"] = interval(boot[:, 0] - boot[:, 1], point[0] - point[1])
    Path(HERE / "parse_failures.json").write_text(json.dumps({"models": res, "deltas": deltas}, indent=1))
    short = {"medqa_g": "MedQA", "medmcqa_g": "MedMCQA", "pubmedqa_g": "PubMedQA", "medxpertqa_g": "MXQA"}
    print(f"{'model':24s} " + " ".join(f"{short[t]:>8s}" for t in TASKS) + "   unparsed% mean | strict lenient oracle")
    for k, r in res.items():
        print(f"{k:24s} " + " ".join(f"{100 * r[t]['unparsed']:8.1f}" for t in TASKS)
              + f"   {100 * r['mean']['unparsed']:8.1f}      | {100 * r['mean']['strict']:6.2f} {100 * r['mean']['lenient']:6.2f} {100 * r['mean']['oracle']:6.2f}")
    print("\nfinetune - base, four-task mean (points)")
    for k, d in deltas.items():
        print(f"{k:30s} strict {100 * d['strict']:+6.2f} {d['strict_ci']}  lenient {100 * d['lenient']:+6.2f} {d['lenient_ci']}  oracle {100 * d['oracle']:+6.2f}")


if __name__ == "__main__":
    main()
