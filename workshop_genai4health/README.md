# GenAI4Health workshop paper: AutoMOOVE and corpus labels

Code of the MeditronFO paper at the GenAI4Health workshop (NeurIPS 2026) that differs from the arXiv paper: the
first version of AutoMOOVE, rerun on the MeditronFO models of the arXiv paper, and the labels behind the corpus
figures of its appendix. The four 70B corpus ablations it also compares are not published: retrain them with
`axolotl_config/teacher_ablation/launch.sh`.

**The per-question outputs (answers, judge outputs) were not kept**, and neither was `metrics.json`, the summary
`analyze.py` writes. The results are in the paper only; checking them means rerunning the pipeline, and the MOOVE
prompts it reads are not public (see [Data](../README.md#data)).

## AutoMOOVE, as in the workshop

`legacy/` is the workshop pipeline, unchanged except for paths and comments: the prompts of `data/moove/full_moove.jsonl`
(13,209 pairs), its order swaps (seed 2001), answer sampling (temperature 0.7, chat template, no system prompt),
the 9-criterion Likert judge prompt, parsing and retries. `rerun.py` runs it with two changes:

- the judge is Gemma-4-31B;
- answers go up to 4,096 tokens, as in the paper (the script's default is 2,048; answers that stopped there are
  continued from where they stopped).

Some appendix tables of the paper still report the first release's runs, judged by Qwen3-30B-A3B and Qwen3-235B-A22B.

It is not the AutoMOOVE of the arXiv paper (`auto_moove/`), which uses other prompts, both answer orders and the
unanimous-576 test set.

| File | What it does |
|---|---|
| `plan.json` | the 15 models and 12 pairs (`plan_smoke.json`: a small test plan); models are read from `$SCRATCH/meditronfo/models/` |
| `rerun.py` | answers and judge verdicts in resumable chunks under `--state-dir`, so the work fits back-to-back 1:29 debug jobs; one vLLM process per GPU (per two for 70B) |
| `driver.sh` | keeps `rerun.py` jobs chained on the debug partition until the state directory holds `DONE` |
| `analyze.py` | win / tie / loss, net and adjusted win rates, Likert deltas, the validation kappa test, and the figures |
| `likerts_radar_plot_lib.py` | the radar figure |
| `legacy/` | `moove_common.py` (judge prompt, parsing), `auto_moove.py` (one pair of models), `auto_moove_check_distinguishable.py` (judge against the raters), `length_analysis.py` (response-length table) |

From the repository root:

```bash
export STATE=$SCRATCH/meditronfo/workshop_rerun; mkdir -p $STATE
setsid nohup bash workshop_genai4health/driver.sh > $STATE/driver.log 2>&1 &
.venv/bin/python workshop_genai4health/analyze.py --plan workshop_genai4health/plan.json \
    --state-dir $STATE --out $STATE/analysis --figures $STATE/analysis
```

## Corpus labels

`corpus_analysis/data_analysis.py` labels each question of a corpus file with an LLM (Qwen3-32B in the paper):
specialty, urgency, difficulty, level of care, setting, patient group. `neurips_dataset_analysis.py` and
`neurips_dataset_analysis_2.py` plot the label distributions of several files side by side with a chi-square test.

The script that drew the appendix's final source-against-synthetic figures and computed their Jensen-Shannon and
Wasserstein distances is not in this repository.
