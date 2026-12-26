# HealthBench meta-eval: judges vs physicians (29511 rows, 3671 conversations)

Macro F1 (simple-evals pairwise_f1_balanced) against each physician label; 95% bootstrap over conversations.

| judge | macro F1 | 95% CI | cluster-mean F1 | Δ vs gemma4_31b_t0.1 | % met | unparsed | calls/s | calls/GPU·s |
|---|---|---|---|---|---|---|---|---|
| physicians (leave-one-out, mean of 181) | 0.672 | | | | 77.0 | | | |
| physicians (pooled) | 0.696 | | | | | | | |
| gemma4_31b_t0.1 | 0.698 | 0.692–0.705 | 0.664 |  | 78.0 | 0 | 13.6 | 3.4 |
