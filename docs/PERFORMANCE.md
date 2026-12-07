# Performance

Written by `scripts/quant_study.py` (Stage 7). Synthetic eval data only. Timings are
informational and never gate (R48); quality metrics are compared with
`evals/baseline.json`.

## Machine

- CPU: Intel(R) Core(TM) i5-10500T CPU @ 2.30GHz (12 logical cores)
- RAM: 15 GB
- GPU: Intel Corporation CometLake-S GT2 [UHD Graphics 630] (rev 03) (Ollama runs on the CPU here)

## Results

| Tag | Quant | Label agreement | Recall@5 | Answer mapping | Schema errors | s per JD | Prompt-eval s | Prompt tok/s | Output tok/s | Model memory GB | Runner peak GB | Gates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `gemma4:e4b` | Q4_K_M | 0.922 | 0.974 | 1 | 0 | 25.8 | 4.53 | 115 | 16.7 | 1.97 | 6.88 | pass |
| `gemma4:e4b-it-q8_0` | Q8_0 | 0.922 | 0.975 | 1 | 0 | 87.7 | 5.45 | 94.4 | 3.7 | 8.33 | 8.3 | pass |

## Recommendation

`gemma4:e4b`: No other tag passed the eval gates and was faster or smaller.

Changing the default model is a separate step: update `core/config.py` and
DECISIONS.md, then accept the new baseline with `evals/accept.py`.

## OpenVINO

Model `OpenVINO__gemma-4-E4B-it-int4-ov` on CPU (load 5 s), same eval as above.

| Backend | Label agreement | Recall@5 | Answer mapping | s per JD | Output tok/s |
|---|---|---|---|---|---|
| Ollama `gemma4:e4b` | 0.922 | 0.974 | 1.00 | 25.8 | |
| OpenVINO | 0.000 | 0.000 | 0.60 | 11.1 | 5.3 |

**Decision: not adopted.** answer_mapping: baseline 0.8, now 0.6 (tolerance 0.05); label_agreement: baseline 0.9122, now 0 (tolerance 0.02); label_agreement/cv_data_tables: baseline 0.8878, now 0 (tolerance 0.02); label_agreement/cv_layout_table: baseline 0.898, now 0 (tolerance 0.02); label_agreement/cv_single_column: baseline 0.9286, now 0 (tolerance 0.02); label_agreement/cv_textbox_sidebar: baseline 0.9082, now 0 (tolerance 0.02); label_agreement/cv_word_template_sdt: baseline 0.9388, now 0 (tolerance 0.02); recall_at_5: baseline 0.9652, now missing (tolerance 0.02).
