#!/usr/bin/env python3
"""Workshop (GenAI4Health) AutoMOOVE rerun on the clean MeditronFO models.

The method is the workshop pipeline, unchanged in legacy/: same prompts
(full_moove.jsonl, legacy pair key), same order swaps (random.seed(2001)),
same answer sampling (T0.7, 2048 tokens, chat template, no system prompt),
same judge prompt, parsing and retries (T0.1, +0.2 per retry, 3 retries).
Only the judge changes, to Gemma-4-31B.

What is new is how the work is run, so that it fits in back-to-back 1:29
debug jobs: answers and judge outputs are appended in chunks to files under
--state-dir, every job resumes from what is there, and each node runs one
vLLM process per GPU (per two GPUs for 70B models). Each unique question is
answered once (the legacy run sampled repeated questions separately and
cached the last answer).

    python rerun.py --plan plan.json --state-dir DIR [--budget-min 76]
    python rerun.py --plan plan.json --state-dir DIR --status
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

LEGACY = Path(__file__).resolve().parent / "legacy"
sys.path.insert(0, str(LEGACY))

# The workshop ran with --max-new-tokens 4096 ("No response reached the
# 4,096-token generation limit", main.tex); this rerun first used the script's
# 2048 default, which cut 23-45% of the clean MeditronFO answers. Answers that
# hit 2048 are continued from where they stopped up to 4096 (an "ext" task),
# which is what a 4096-cap sample would have been.
GEN_TEMP, GEN_MAX = 0.7, 4096
FIRST_CAP = 2048
EXT_FROM = FIRST_CAP - 8             # stored answers are stripped
JUDGE_TEMP, JUDGE_RETRIES = 0.1, 3   # legacy --judge-temp / --max-retries
JUDGE_MAX = {"pair": 2048, "val": 1024}  # auto_moove.py / check script defaults
CHUNK = 256
SEED = 2001
LIMIT = 0   # plan["limit"]: first N prompts only, for smoke tests


# ---------------------------------------------------------------------------
# Inputs, exactly as the legacy scripts build them
# ---------------------------------------------------------------------------

def pair_key(row):
    # legacy moove_common.compute_pair_key, without importing vllm
    parent = row.get("parentContribution")
    if isinstance(parent, dict) and parent.get("value"):
        return parent["value"]
    payload = (row.get("question") or row.get("prompt") or "") \
        + (row.get("firstAnswer") or "") + (row.get("secondAnswer") or "")
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def phash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_pair_prompts(path):
    """legacy auto_moove.py main(): dedup by pair key, then one swap per prompt."""
    seen, prompts, keys = set(), [], []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        text = row.get("prompt") or row.get("question")
        if not text:
            continue
        k = pair_key(row)
        if k in seen:
            continue
        seen.add(k)
        prompts.append(text)
        keys.append(k)
    random.seed(SEED)
    swaps = [random.choice([True, False]) for _ in prompts]
    n = LIMIT or len(prompts)
    return prompts[:n], keys[:n], swaps[:n]


def load_val_pairs(path):
    """legacy auto_moove_check_distinguishable.py main(): rows with a vote and
    both answers, grouped by pair key; the first row gives the triplet. The
    legacy script never seeded its swaps; this run seeds them."""
    grouped = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        a1, a2 = row.get("firstAnswer") or "", row.get("secondAnswer") or ""
        if str(row.get("vote", "")) not in ("1", "2", "12") or not a1 or not a2:
            continue
        grouped.setdefault(pair_key(row), []).append(row)
    rng = random.Random(SEED)
    keys = list(grouped)
    swaps = [rng.choice([True, False]) for _ in keys]
    n = LIMIT or len(keys)
    return grouped, keys[:n], swaps[:n]


# ---------------------------------------------------------------------------
# Append-only state
# ---------------------------------------------------------------------------

def read_jsonl(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:   # a line cut by the walltime kill
                    continue


def answers_of(state, name, with_ext=False):
    """Extended answers ({name}.x<shard>.jsonl, sorted after the digit
    shards) replace the 2048-token ones they continue."""
    ans, ext = {}, set()
    for r in read_jsonl(sorted((state / "answers").glob(f"{name}.*.jsonl"))):
        ans[r["key"]] = r["answer"]
        if r.get("ext"):
            ext.add(r["key"])
    return (ans, ext) if with_ext else ans


def judged_of(state, task):
    """Re-judged records ({task}.r<shard>.jsonl) sort after, and replace,
    the first ones."""
    return {r["idx"]: r for r in
            read_jsonl(sorted((state / "judge").glob(f"{task}.*.jsonl")))}


def pair_hash(a1, a2):
    return hashlib.sha256((a1 + "\x00" + a2).encode("utf-8")).hexdigest()


def ext_left(state, name):
    """Answers still to continue; None until a worker has listed the
    candidates (which needs the model's tokenizer)."""
    cand = state / "ext" / f"{name}.json"
    if not cand.exists():
        return None
    _, ext = answers_of(state, name, with_ext=True)
    return len(set(json.loads(cand.read_text())) - ext)


# ---------------------------------------------------------------------------
# Work lists
# ---------------------------------------------------------------------------

def unique_questions(plan):
    prompts, _, _ = load_pair_prompts(plan["full_moove"])
    return list(dict.fromkeys(prompts))


def gen_todo(plan, state, name):
    done = answers_of(state, name)
    return [q for q in unique_questions(plan) if phash(q) not in done]


def judge_items(plan, state, task):
    """(idx, messages, max_tokens, answer-pair hash) for every item of a task
    that has no valid verdict yet. A pair verdict is valid when it was made
    on the answers there are now: records carry the hash of the two answers,
    and the first records (no hash, all on 2048-token answers) stay valid
    when neither answer has been continued since."""
    from moove_common import build_judge_messages
    judged = judged_of(state, task)
    if task == "val":
        grouped, keys, swaps = load_val_pairs(plan["full_moove"])
        out = []
        for i, (k, s) in enumerate(zip(keys, swaps)):
            if i in judged:
                continue
            r = grouped[k][0]
            out.append((i, build_judge_messages(r.get("question") or "",
                                                r["firstAnswer"], r["secondAnswer"], s),
                        JUDGE_MAX["val"], None))
        return out
    return [(i, build_judge_messages(p, b1, b2, s), JUDGE_MAX["pair"], h)
            for i, p, b1, b2, s, h in pair_todo(plan, state, task, judged)]


def pair_verdicts(plan, state, task):
    """({idx: verdict made on the current answers}, [(idx, prompt, a1, a2,
    swap, hash) of the items without one]). An item can hold several
    verdicts in different shard files, and file order is not time order (a
    hashed verdict on the 2048-token answers, written before the answers
    were continued, can sort after the re-judged one), so the verdict that
    counts is the one whose hash matches the current answers -- or, for a
    first-pass verdict without a hash, one where neither answer has been
    continued since."""
    recs = {}
    for r in read_jsonl(sorted((state / "judge").glob(f"{task}.*.jsonl"))):
        recs.setdefault(r["idx"], []).append(r)
    m1, m2 = plan["pairs"][task]
    (a1, x1), (a2, x2) = answers_of(state, m1, True), answers_of(state, m2, True)
    prompts, _, swaps = load_pair_prompts(plan["full_moove"])
    valid, todo = {}, []
    for i, (p, s) in enumerate(zip(prompts, swaps)):
        k = phash(p)
        h = pair_hash(a1[k], a2[k])
        ok = [r for r in recs.get(i, ())
              if r.get("h") == h or ("h" not in r and k not in x1 and k not in x2)]
        if ok:
            valid[i] = ok[-1]
        else:
            todo.append((i, p, a1[k], a2[k], s, h))
    return valid, todo


def pair_todo(plan, state, task, judged=None):
    """(idx, prompt, a1, a2, swap, hash) of pair items without a valid verdict."""
    return pair_verdicts(plan, state, task)[1]


def judge_todo_count(plan, state, task):
    if task == "val":
        return len(load_val_pairs(plan["full_moove"])[1]) - len(judged_of(state, task))
    return len(pair_todo(plan, state, task))


def stage_left(plan, state, stage):
    (kind, names), = stage.items()
    return {n: task_left(plan, state, kind, n) for n in names}


# ---------------------------------------------------------------------------
# Workers (one per GPU group)
# ---------------------------------------------------------------------------

def make_llm(model, tp, max_len=None):
    """max_len None keeps the model's own context, as the legacy run did
    (OLMo-2 has 4096, below the 8192 asked for at first)."""
    from vllm import LLM
    kw = {"max_model_len": max_len} if max_len else {}
    return LLM(model=model, tensor_parallel_size=tp, gpu_memory_utilization=0.90,
               trust_remote_code=True, seed=SEED, **kw)


def sampling(tok, temp, max_tokens):
    from vllm import SamplingParams
    return SamplingParams(temperature=temp, max_tokens=max_tokens, seed=SEED,
                          skip_special_tokens=False,
                          stop_token_ids=[tok.eos_token_id] if tok.eos_token_id else None)


def chat(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def worker_gen(plan, state, name, shard, nshards, deadline):
    todo = gen_todo(plan, state, name)[shard::nshards]
    if not todo:
        return
    m = plan["models"][name]
    llm = make_llm(m["path"], m.get("tp", 1))
    tok = llm.get_tokenizer()
    ctx = llm.llm_engine.model_config.max_model_len
    out = state / "answers" / f"{name}.{shard}.jsonl"
    for c in range(0, len(todo), CHUNK):
        if time.time() > deadline:
            break
        qs = todo[c:c + CHUNK]
        texts = [chat(tok, [{"role": "user", "content": q}]) for q in qs]
        # a prompt plus 2048 answer tokens past the model's context gets the
        # room that is left (vLLM rejects the whole batch otherwise)
        sps = [sampling(tok, GEN_TEMP, max(1, min(GEN_MAX, ctx - len(tok(t, add_special_tokens=False).input_ids))))
               for t in texts]
        res = llm.generate(texts, sps)
        with open(out, "a", encoding="utf-8") as f:
            for q, r in zip(qs, res):
                f.write(json.dumps({"key": phash(q), "answer": r.outputs[0].text.strip()},
                                   ensure_ascii=False) + "\n")
        print(f"[gen {name} {shard}] {min(c + CHUNK, len(todo))}/{len(todo)}", flush=True)


def worker_ext(plan, state, name, shard, nshards, deadline):
    """Continue the answers that stopped at FIRST_CAP tokens, up to GEN_MAX:
    the prompt is the chat prompt plus the answer so far."""
    if ext_left(state, name) == 0:   # finished elsewhere since the claim
        return
    m = plan["models"][name]
    ans, ext = answers_of(state, name, with_ext=True)
    qs = {phash(q): q for q in unique_questions(plan)}
    llm = make_llm(m["path"], m.get("tp", 1))
    tok = llm.get_tokenizer()
    ctx = llm.llm_engine.model_config.max_model_len
    ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    cand = sorted(k for k in qs if ntok(ans[k]) >= EXT_FROM)
    (state / "ext").mkdir(exist_ok=True)
    tmp = state / "ext" / f".{name}.{shard}.json"
    tmp.write_text(json.dumps(cand))
    tmp.replace(state / "ext" / f"{name}.json")
    todo = [k for k in cand if k not in ext][shard::nshards]
    out = state / "answers" / f"{name}.x{shard}.jsonl"
    for c in range(0, len(todo), CHUNK):
        if time.time() > deadline:
            break
        ks = todo[c:c + CHUNK]
        texts = [chat(tok, [{"role": "user", "content": qs[k]}]) + ans[k] for k in ks]
        sps = [sampling(tok, GEN_TEMP, max(1, min(GEN_MAX - ntok(ans[k]), ctx - ntok(t))))
               for k, t in zip(ks, texts)]
        res = llm.generate(texts, sps)
        with open(out, "a", encoding="utf-8") as f:
            for k, r in zip(ks, res):
                f.write(json.dumps({"key": k, "answer": (ans[k] + r.outputs[0].text).strip(),
                                    "ext": True}, ensure_ascii=False) + "\n")
        print(f"[ext {name} {shard}] {min(c + CHUNK, len(todo))}/{len(todo)}", flush=True)


def worker_judge(plan, state, tasks, shard, nshards, deadline):
    from moove_common import extract_judge_data
    todo = []
    for t in tasks:
        todo += [(t, i, msgs, mx, h) for i, msgs, mx, h in judge_items(plan, state, t)]
    todo = todo[shard::nshards]
    if not todo:
        return
    max_len = 32768
    llm = make_llm(plan["judge"], 1, max_len)
    tok = llm.get_tokenizer()
    valid = lambda s: extract_judge_data(s)["winner"] in ("Model 1", "Model 2", "Tie")
    for c in range(0, len(todo), CHUNK):
        if time.time() > deadline:
            break
        batch = todo[c:c + CHUNK]
        texts = [chat(tok, msgs) for _, _, msgs, _, _ in batch]
        raw = [""] * len(batch)
        attempts = [0] * len(batch)
        # prompts the judge cannot take whole count as parse failures, like
        # an output that never parses
        pending = [j for j, t in enumerate(texts)
                   if len(tok(t, add_special_tokens=False).input_ids) + batch[j][3] <= max_len]
        for a in range(JUDGE_RETRIES + 1):
            if not pending:
                break
            temp = min(1.0, JUDGE_TEMP + 0.2 * a)
            by_max = {}
            for j in pending:
                by_max.setdefault(batch[j][3], []).append(j)
            for mx, js in by_max.items():
                res = llm.generate([texts[j] for j in js], sampling(tok, temp, mx))
                for j, r in zip(js, res):
                    raw[j], attempts[j] = r.outputs[0].text.strip(), a + 1
            pending = [j for j in pending if not valid(raw[j])]
        files = {}
        for (t, i, _, _, h), r, a in zip(batch, raw, attempts):
            fh = files.get(t) or files.setdefault(
                t, open(state / "judge" / f"{t}.r{shard}.jsonl", "a", encoding="utf-8"))
            fh.write(json.dumps({"idx": i, "raw": r, "attempts": a, "h": h},
                                ensure_ascii=False) + "\n")
        for fh in files.values():
            fh.close()
        print(f"[judge {shard}] {min(c + CHUNK, len(todo))}/{len(todo)}", flush=True)


# ---------------------------------------------------------------------------
# Driver inside one job
# ---------------------------------------------------------------------------

def spawn(args, kind, target, ngpu_per, deadline):
    procs = []
    n = 4 // ngpu_per
    for s in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(
            str(g) for g in range(s * ngpu_per, (s + 1) * ngpu_per)))
        cmd = [sys.executable, __file__, "--plan", args.plan, "--state-dir", args.state_dir,
               "--worker", kind, "--target", json.dumps(target),
               "--shard", str(s), "--nshards", str(n), "--deadline", str(deadline)]
        procs.append(subprocess.Popen(cmd, env=env))
        time.sleep(10)   # engines starting at once can pick the same port (EADDRINUSE)
    codes = [p.wait() for p in procs]
    if any(codes):
        print(f"worker exit codes {codes}", flush=True)


LOCK_STALE_S = 600


def tasks_in_order(plan):
    return [(kind, name) for st in plan["stages"] for kind, names in st.items() for name in names]


def task_left(plan, state, kind, name):
    if kind == "gen":
        return len(gen_todo(plan, state, name))
    if kind == "ext":
        left = ext_left(state, name)
        return 1 if left is None else left   # not listed yet: work to do
    return judge_todo_count(plan, state, name)


def task_ready(plan, state, kind, name):
    if kind == "gen" or name == "val":
        return True
    if kind == "ext":
        return not gen_todo(plan, state, name)
    return all(not gen_todo(plan, state, m) and ext_left(state, m) == 0
               for m in plan["pairs"][name])


def claim(state, key):
    """Atomic lock file per task; one whose owner stopped refreshing it for
    LOCK_STALE_S is taken over (all work is append-and-resume)."""
    path = state / "locks" / key
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, os.environ.get("SLURM_JOB_ID", "?").encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime < LOCK_STALE_S:
                    return False
                path.unlink()
            except FileNotFoundError:
                pass
    return False


def heartbeat(paths, stop):
    while not stop.wait(60):
        for p in paths:
            try:
                os.utime(p)
            except FileNotFoundError:
                pass


def run_claimed(args, state, kind, names, plan, deadline):
    import threading
    locks = [state / "locks" / f"{kind}.{n}" for n in names]
    stop = threading.Event()
    hb = threading.Thread(target=heartbeat, args=(locks, stop), daemon=True)
    hb.start()
    try:
        if kind in ("gen", "ext"):
            spawn(args, kind, names[0], plan["models"][names[0]].get("tp", 1), deadline)
        else:
            spawn(args, "judge", names, 1, deadline)
    finally:
        stop.set()
        for p in locks:
            p.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--budget-min", type=float, default=76)
    ap.add_argument("--max-idle-min", type=int, default=10)
    ap.add_argument("--judge-group", type=int, default=1)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--worker")
    ap.add_argument("--target")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int)
    ap.add_argument("--deadline", type=float)
    args = ap.parse_args()
    plan = json.loads(os.path.expandvars(open(args.plan).read()))   # $SCRATCH in the model paths
    global LIMIT
    LIMIT = plan.get("limit", 0)
    state = Path(args.state_dir)
    (state / "answers").mkdir(parents=True, exist_ok=True)
    (state / "judge").mkdir(parents=True, exist_ok=True)

    if args.worker == "gen":
        return worker_gen(plan, state, json.loads(args.target), args.shard, args.nshards, args.deadline)
    if args.worker == "judge":
        return worker_judge(plan, state, json.loads(args.target), args.shard, args.nshards, args.deadline)
    if args.worker == "ext":
        return worker_ext(plan, state, json.loads(args.target), args.shard, args.nshards, args.deadline)

    if args.status:
        for st in plan["stages"]:
            print(stage_left(plan, state, st))
        return

    # Any number of jobs (debug chain or parallel normal nodes) can run this
    # loop on the same state dir: each claims the first unfinished task in
    # plan order whose inputs are complete -- one model's answers, or
    # --judge-group judge tasks sharing one judge load (1 by default: a node
    # holding three pairs, ~55 min each, kept the others idle) -- and waits
    # when everything left is claimed elsewhere or waits on answers still
    # being generated.
    (state / "locks").mkdir(exist_ok=True)
    deadline = time.time() + args.budget_min * 60
    stuck = set()   # tasks that made no progress in this job: not retried by it
    idle = 0        # minutes in a row with nothing claimable
    while time.time() < deadline - 300:
        todo = {(k, n): task_left(plan, state, k, n) for k, n in tasks_in_order(plan)}
        left = [t for t, c in todo.items() if c]
        if not left:
            (state / "DONE").write_text(time.strftime("%F %T\n"))
            print("all tasks done", flush=True)
            return
        ready = [(k, n) for k, n in left if (k, n) not in stuck and task_ready(plan, state, k, n)]
        got = []
        for k, n in ready:
            if got and (k != "judge" or got[0][0] != "judge" or len(got) >= args.judge_group):
                break
            if claim(state, f"{k}.{n}"):
                got.append((k, n))
        if not got:
            # the jobs holding the rest pick up what becomes ready; a node
            # that only waits would burn allocation
            idle += 1
            if idle > args.max_idle_min:
                print(f"{time.strftime('%T')} idle {args.max_idle_min} min; exiting", flush=True)
                return
            print(f"{time.strftime('%T')} waiting: {len(left)} tasks left, none claimable", flush=True)
            time.sleep(60)
            continue
        idle = 0
        print(f"{time.strftime('%T')} running {got}", flush=True)
        run_claimed(args, state, got[0][0], [n for _, n in got], plan, deadline)
        for k, n in got:
            if task_left(plan, state, k, n) == todo[(k, n)] and time.time() < deadline - 300:
                print(f"{time.strftime('%T')} no progress on {k} {n}; this job skips it", flush=True)
                stuck.add((k, n))
    print("time budget reached; a later job resumes", flush=True)


if __name__ == "__main__":
    main()
