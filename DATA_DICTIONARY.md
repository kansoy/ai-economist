# Data Dictionary

All files in `data/` are UTF-8 JSON Lines (`.jsonl`) records containing no third-party manuscript text, no personal identifiers, and no IP addresses.

## `test_metadata.jsonl` (191 rows)
Structural metadata for the 191 test records (137 paragraphs from 59 working papers dated 2026; 54 records representing 53 distinct paragraphs from 53 papers dated 1999–2022, where `W3121758494_1996` duplicates `W2787075150_1775` under paper cluster `W2787075150`, giving 190 distinct paragraphs across 112 papers).
- `id` (string): Paragraph record identifier.
- `paper` (string): Paper cluster identifier used for paper-clustered bootstrap resampling.
- `set` (string): Benchmark cohort (`clean2026` or `pre2023`).
- `in_pilot` (bool): `true` for the 98 records examined during pilot development (51 from 2026, 47 older), `false` for the 93 non-pilot records added for the main benchmark (86 from 2026, 7 older, across 57 papers). Of those 93 non-pilot records, 73 share a `paper` identifier with the pilot and 20 come from 15 papers absent from the pilot (`non_pilot_new_papers_20` in `code/01_main_results.py`).
- `draft_words` (int): Word count of the GPT-6.1 Sol input draft.
- `run1_words`, `run2_words` (object): Word counts of revised paragraphs keyed by training step (`0`, `50`, `72` for Run 1; `0`, `50`, `69` for Run 2). The equal-length check in `code/01_main_results.py` (Table 2, Panel C) keeps records with final-to-Step-0 word-count ratio in `[1/1.05, 1.05]` (`|log(final / step_0)| <= log(1.05)`: 124 records in Run 1, 135 in Run 2).
- `run1_numbers_kept`, `run2_numbers_kept` (object): Boolean indicator of whether every number in the draft is preserved in the revision, keyed by training step.

## `run1_verdicts.jsonl`, `run2_verdicts.jsonl` (2,292 rows each) & `baseline_verdicts.jsonl` (1,528 rows)
Pairwise outside-judge verdicts across both display orders (191 paragraphs × 2 orders × 2 judges per condition/step).
- `step` (int, runs only): Training step (`0`, `50`, `72` in Run 1; `0`, `50`, `69` in Run 2).
- `cond` (string): Condition code (`T` trained revision; `D` raw GPT draft; `R` prompted Claude Opus 5.5 with writing guide).
- `judge` (string): Outside judge model (`gpt-6.1-sol` or `claude-opus-5-5`).
- `id` (string): Paragraph record identifier matching `test_metadata.jsonl`.
- `shown` (string): Presentation order (`HT` = authors first, model second; `TH` = model first, authors second).
- `pick` (string): Judge selection mapped back to source (`H` = authors, `T` = machine version, `?` = unanswered or unparseable response). Rows with `pick == "?"` are excluded from attribution rates and counted in `unanswered`; all 6,112 released verdicts have `pick` in `{"H", "T"}` (`unanswered = 0`).
- `raw` (string): Truncated raw model response (`raw[:30]`), normally the single letter `A` or `B`.

## `run1_summary.jsonl`, `run2_summary.jsonl` (12 rows each) & `baseline_summary.jsonl` (8 rows)
Cohort-level summary statistics per judge and step/condition used directly by Figure 1 and for the archived 2,000-draw final-level bootstrap intervals quoted in the manuscript text.
- `step` / `cond`, `judge`, `set`: Group identifiers.
- `fooled`, `n`, `rate`, `ci95`: Count taken for authors, total showings, percentage rate (`0–100`), and 95% paper-clustered bootstrap interval (percentage scale, 2,000 paper-clustered draws).
- `numbers_kept`, `paragraphs`, `papers`, `len_ratio`, `unanswered`: Number retention count, paragraph count, unique paper count, mean revision-to-draft word ratio (fractional ratio around `1.0`), and unanswered count.

## `fidelity_annotations.jsonl` (1,910 rows)
Blind content-fidelity ratings across 191 paragraphs × 5 versions × 2 annotators (`gpt-6.1-sol`, `claude-opus-5-5`).
- `id` (string): Paragraph record identifier.
- `version` (string): Version code (`A` authors' paragraph, `B` supervised writer, run 1, `C` adversarial Run 1, `D` adversarial Run 2, `E` prompted Opus with writing guide). Run 2's supervised output was not separately annotated, so both `C-B` and `D-B` in Table A2 compare against Run 1's supervised writer (`B`).
- `annotator` (string): Blind annotator model.
- `verdict` (string): Overall fidelity call (`same`, `minor`, or `major`).
- `dropped`, `added`, `hedge`, `entity`, `meaning` (int): Count of flagged differences in each category.

## `reading_test.jsonl` (95 rows)
Anonymised answers from 23 human readers evaluating pairs drawn from 24 of the 2026 paragraphs.
- `reader_id` (string): Anonymised reader identifier (`r01` through `r23`) used for reader-clustered bootstrap intervals.
- `degree` (string): Self-reported master's or doctoral degree status (`yes` or `no`).
- `paragraph_id` (string): Anonymised test paragraph identifier.
- `field_group` (string): Journal group of the paragraph.
- `condition` (string): Machine version paired with the authors' paragraph (`draft`, `v1` supervised writer, `ral` Run 1 adversarial writer).
- `correct` (int): `1` if the reader identified the authors' paragraph, `0` otherwise.
- `position` (int): Pair display position (`1` through `5`).
- `completed` (int): `1` if the reader completed all five pairs, `0` otherwise.

## `training_log_run1.jsonl` (72 rows) & `training_log_run2.jsonl` (69 rows)
Per-step training diagnostics from both adversarial runs used in Figure A2.
- `step` (int): Adversarial training step.
- `warmup`, `paused`, `judge_trained`, `writer_updated` (bool): Step control flags.
- `judge_acc`, `judge_ema`, `judge_loss` (float): Step accuracy (fraction `0–1`), exponential moving mean accuracy (weight 0.9, fraction `0–1`), and judge training loss.
- `reward_p`, `reward_logodds`, `gate_pass`, `kl`, `words`, `len_ratio`, `len_slope`, `len_slope_step`, `groups_used`, `skip`, `sec`: Step reward (`reward_p` and `gate_pass` are fractions `0–1`), length adjustment, KL divergence, and runtime diagnostics (`sec` in seconds).

## Units in Generated Outputs (`output/tables/`)
- `main_results.json`, `baselines.csv`, `table2_main.csv`: Attribution levels, paired gains, confidence intervals, and number-preservation shares are stored on a **percentage scale (`0–100`)**; `length_ratio` (`step_0`, `final`) is a **word-count ratio** around `1.0`, while `pct_change` is a percentage. Note that `main_results.json` recomputes `final_ci95` with 4,000 paper-clustered draws, whereas the prose quotes the archived 2,000-draw `ci95` values from `run1_summary.jsonl` and `run2_summary.jsonl`; Table 2 displays the 4,000-draw paired-gain intervals.
- `content_fidelity.json`, `tableA2_fidelity.csv`, `tableA2_joint.csv`: Major-flag shares, category shares, differences, joint outcomes, and 95% intervals are stored on a **percentage scale (`0–100`)**.
- `reading_test.json`: `lo`, `hi`, and `pooled_diff` (`point`, `lo`, `hi`) are stored as **fractions (`0–1`)** (multiplied by 100 in the paper and Figure A3); `k` and `n` are integer counts.

## Non-Redistributable Inputs Expected by `training/` Scripts
The scripts under `training/` operate on third-party paper paragraphs that cannot be redistributed in this repository. Users running those scripts on their own corpus should supply UTF-8 JSONL (or JSON map) files matching the schemas below:

| CLI Flag | Script(s) | Format | Required Fields | Join Key | Availability |
|---|---|---|---|---|---|
| `--train`, `--val` (`writer`) | `training/train_supervised.py` | JSONL | `prompt` (string: formatted `WRITER_USER` prompt), `target` (string: authors' paragraph) | None (sequential) | Not redistributed (derived from pre-2023 published economics PDFs) |
| `--train` (`judge`) | `training/train_supervised.py` | JSONL | `where` (string: venue/context), `revision` (string: Stage 1 revision), `human` (string: authors' paragraph) | None (sequential) | Not redistributed (1,225 clean held-out pre-2023 pairs) |
| `--inputs` | `training/evaluate_judges.py`, `training/evaluate_fidelity.py` | JSONL | `id`, `paper`, `set` (`clean2026` or `pre2023`), `title`, `human`, `draft` (all strings) | `id` | Not redistributed (source working-paper and journal paragraphs) |
| `--revisions` | `training/evaluate_judges.py` | JSONL | `id` (string), `T` (string: revised paragraph) | `id` (joins `--inputs`) | Not redistributed (model outputs paired to copyrighted paragraphs) |
| `--version-map` | `training/evaluate_fidelity.py` | JSON object | Mapping of version code (`B`, `C`, `D`, `E`) to JSONL file path; each target JSONL requires `id` and `T` (or `R`) | `id` (joins `--inputs`) | Not redistributed (model outputs paired to copyrighted paragraphs) |
