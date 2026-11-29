# Changelog

## `v2026.11.29` — 29 November 2026

Synced the replication package metadata and release PDF with the finalized 27-page working paper (*Can a Language Model Write Like an Economist?*, SHA-256 `d99e38567021e21a71f840b3badccec5027702581d468d0a61cb9be6259ffcef`, SSRN `7756684`, Pangram 4.1 direct full-PDF `84% Human / 16% AI`). No underlying empirical data, verdicts, annotations, or training logs changed.

- **Sole-author voice & 14-block prose rewrite (`v34`):** Converted the entire manuscript to strict sole-author first-person singular (`I`/`my`, zero `we`/`our`/`us`/`me`), preserved the broad Millennium-problem opening hook verbatim, and rebuilt the 14 remaining AI-flagged passages (`P01`–`P11b`) via Kansoy Lab multi-model panel review (Neon High, Carbon High, Claude Opus 5.5 Max, Chief Editor GPT-6.2 Astra Max) rendered through local base-mode RAL v2.1 (`econ-writer-ral-v2.1.gguf`), lifting direct full-PDF Pangram 4.1 from `78% Human` to `84% Human` (`100% Human` across Page 1 and the entire Introduction).

## `v2026.11.28` — 28 November 2026

Synced the replication package with the 26-page pre-submission working paper (*Can a Language Model Write Like an Economist?*, SHA-256 `9eeb725f6ace4d64007cedd261e94ef20ff003d66cee3cea654e284d2b8e39d3`, SSRN `7756684`, Pangram 4.1 direct full-PDF `78% Human / 22% AI`). No underlying model verdicts, annotations, or training logs changed.

- **Table 2 Step-50 pooled cells:** Updated `code/01_main_results.py` so `output/tables/table2_main.csv` exports the previously blank Step-50 pooled attribution shares for `All 191 records` (`51.2%` Run 1; `43.7%` Run 2) and `Non-pilot records (93)` (`56.5%` Run 1; `51.6%` Run 2), matching the revised Table 2 in the paper.
- **Manuscript audit alignment:** Completed full Kansoy Lab pre-submission review (Carbon High, Claude Opus 5.5, Muse Wonder 1.0, and Chief Editor GPT-6.2 Astra), adding Stage 1 / Stage 2 terminology consistency, Section 4 subsections, the 43/43 nested Opus-flag and Cohen's kappa (`0.04`–`0.37`) inter-annotator details in Appendix C, clarified Table A2 Panel B header, and double-blind `\ecofinifanon` support while keeping `python3 run_all.py` 100% passing.

## `v2026.11.25` — 25 November 2026

Synced the replication package with the 24-page working paper (*Can a Language Model Write Like an Economist?*, SHA-256 `cedb79db7b405dadd08e665e4d77ed67c1a3f1e3eec2ca143b39d2bc367078b7`, SSRN `7756684`). No underlying model verdicts, annotations, or training logs changed.

- **Non-pilot benchmark independence & deduplication check:** Added `in_pilot` boolean (`98` pilot records vs. `93` unseen non-pilot records across `57` papers: `86` from 2026 and `7` older) to `data/test_metadata.jsonl` and `DATA_DICTIONARY.md`. Extended `code/01_main_results.py` and `run_all.py` to compute, export (`table2_main.csv`, `main_results.json`), and assert the `non_pilot_93` split (`+20.2` pp [CI `13.4, 27.1`] in Run 1; `+21.5` pp [CI `14.6, 28.7`] in Run 2) and the `dedup_190` sensitivity check (`+21.2` pp and `+20.9` pp across `190` distinct paragraphs / `112` papers).
- **Guided Opus comparator prompt:** Added `GUIDED_OPUS_SYSTEM`, `GUIDED_OPUS_USER`, and `GUIDED_OPUS_REPASS_SUFFIX` to `training/prompts.py` matching Online Appendix A.
- **Figure label consistency:** Updated `code/04_figures.py` (and `assets/fig2_attribution.png`) to label test sets consistently as `records` (`137 records`, `54 records; expanded scale`) and clarify the Figure A1 pause shading (`Pause zone (from 55)`).

## `v2026.11.24` — 24 November 2026

Synced the replication package with the revised 20-page working paper (*Can a Language Model Write Like an Economist?*, SHA-256 `971b3d82c7c80ac2e8ff5c88136cb0723e4f2275e5c5a7a4fb81bfb796094907`, live at [fatih.ai/ai_economist.pdf](https://fatih.ai/ai_economist.pdf)). No empirical data, estimates, confidence intervals, or figures changed.

- **Full raw-verdict verification:** `code/01_main_results.py` now also recomputes and exports raw-draft (`D`) and guided-Opus (`R`) baselines directly from `data/baseline_verdicts.jsonl` (`output/tables/baselines.csv` and `main_results.json`), and `run_all.py` verifies every headline estimate across baselines, Run 1, Run 2, equal-length subsets, Table A2 fidelity levels and joint gains, and the human reading test.
- **Table A2 alignment:** Updated version `B` label in `code/02_content_fidelity.py` and `DATA_DICTIONARY.md` to `Supervised writer, run 1` to match Table A2 of the revised paper, and added `output/tables/tableA2_joint.csv` for Panel A differences and Panel B joint outcomes.
- **Documentation & metadata:** Updated `CITATION.cff` (`version: 2026.11.24`, `date-released: 2026-11-24`, keywords), clarified the Step-0 supervised length comparator (`|log(final / step_0)| <= log(1.05)`: 124 and 135 paragraphs) in `DATA_DICTIONARY.md`, and enriched `README.md` with the revised abstract, Figure 2 preview, headline results table, training pipeline guide, and BibTeX citation.
- **Continuous replication CI & Release:** Added `.github/workflows/replicate.yml` to test `python3 run_all.py` automatically on Linux and published GitHub Release `v2026.11.24` with the 20-page working paper PDF attached.

## `v2026.11.19` — 19 November 2026

- Initial public release of replication scripts, training and evaluation code, and anonymised evaluation data for *Can a Language Model Write Like an Economist?* (`cb33642`).
