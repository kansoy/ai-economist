# Changelog

## `v2026.12.04` — 4 December 2026

Synced the replication package with the 35-page V2 working paper (*Can a Language Model Write Like an Economist?*, `ecofin.sty`, SHA-256 `5452d9ab924717e298e208641bf4d837dbf8831693a2410b392728693204dd25`, SSRN `7756684`, JEL `A14, C45, C88, D82`). No underlying empirical data, verdicts, annotations, or training logs changed.

- **V2 manuscript restructure, Table 3 promotion & editorial audit:** Promoted the 35-page V2 manuscript (`17` pp. main text + references in the combined working paper; `19` pp. 11pt / `27` pp. 12pt double-spaced *REStat* Short Paper submission PDF; `18` pp. Online Appendix; `6,159`-word body under the `6,200`-word 4-exhibit *REStat* Short Paper cap), featuring a tightened 99-word Abstract, promoted Content Fidelity **Table 3** into the main paper alongside `Table 1`, `Figure 1`, and `Table 2`, clarified mechanism and claim-verification discussion across Sections 1–4, and completed two independent editorial/statistical audit passes.

## `v2026.12.01` — 1 December 2026

Synced the replication package with the 31-page revised working paper (*Can a Language Model Write Like an Economist?*, `v40`, `ecofin.sty`, SHA-256 `1ecd32525a6ca15251120be35492110c6f07768cef9e03d60842a241f7e65473`, SSRN `7756684`, JEL `A14, C45, C88, D82`). No underlying empirical data, verdicts, annotations, or training logs changed.

- **Full-manuscript prose revision & editorial quality pass (`v40`):** Promoted the revised 31-page manuscript (`18` pp. main text + references and `13` pp. Online Appendix; *REStat* Short Paper body word count `6,227` words under the `6,400`-word cap) featuring the author's verbatim Abstract and Introduction paragraphs 1–3, added Results subsections for readability, expanded five primary-verified literature references with URL-free inline bibliography formatting, reconciled fidelity-protocol wording against `code/fidelity_analysis.py`, and revised the remaining sections with the local trained prose model.

## `v2026.11.29` — 29 November 2026

Synced the replication package, code, documentation, and release PDF with the finalized 29-page working paper (`v38`, *Can a Language Model Write Like an Economist?*, SHA-256 `8cf51f2b5493d5ec2b9f949bf385bcca79342ee1799ecfae8a8c694b0453c1f0`, SSRN `7756684`, JEL `A14, C45, C88, D82`). No underlying empirical data, verdicts, annotations, or training logs changed.

- **Tight plain Abstract, clean cover footnote, flat sections & peer-review framing (`v36`–`v38`):** Restored the verbatim Millennium opening sentence in a concise 152-word plain Abstract (what I asked, data/model/method, and what I found), simplified the cover-page Data and code note to a single sentence pointing to `github.com/kansoy/ai-economist`, removed unnecessary Section 4 subsection headings for clean top-level structure throughout, engaged Caldara and Fernández-Villaverde (2026), Akerlof (1970), Gartenberg et al. (2026), Jabarian and Imas (2025), and Dhingra and Pruthi (2026), and disclosed the 6 Stage 1 preceding-paragraph context overlap records (leaving `+21.4` and `+19.6` pp across 185 records), 51 guide-trial papers, verified 143-word mean test draft length and ~20.5 logged A100 GPU training hours, and exact pre-specified Rule 3 and Rule 5 wording.
- **Low-effort API parity & expanded verification (`v35`):** I restored the archived low-effort settings (`reasoning={"effort": "low"}` for OpenAI and `output_config={"effort": "low"}` for Anthropic) in `training/evaluate_judges.py` and `training/evaluate_fidelity.py`, added `training/requirements.txt`, documented non-redistributable training/evaluation input schemas and output units in `DATA_DICTIONARY.md`, added the AEA-style replication scope table and `evaluate_judges.py` append warning in `README.md`, and extended `code/01_main_results.py` and `run_all.py` to compute and assert the 20-record paper-disjoint non-pilot split (`15` papers: `+12.5` pp in Run 1, `+30.0` pp in Run 2), pre-2023 number preservation, and training-log stopping steps.
- **Manuscript audit & sole-author prose revision (`v34`–`v35`):** Converted the manuscript to strict sole-author first-person singular (`I`/`my`), clarified the sources of the reported bootstrap intervals (2,000 archived draws for prose final levels; 4,000 draws for Table 2 paired gains), dated the pre-specification records (`15 November 2026` and `17 November 2026`), tightened bounded attribution and content-fidelity statements across Sections 1–5 and Online Appendix C, and removed private-path comments from `references.bib`. I used Pangram 4.1 to identify passages for prose revision.

## `v2026.11.28` — 28 November 2026

Synced the replication package with the 26-page pre-submission working paper (*Can a Language Model Write Like an Economist?*, SHA-256 `9eeb725f6ace4d64007cedd261e94ef20ff003d66cee3cea654e284d2b8e39d3`, SSRN `7756684`). No underlying model verdicts, annotations, or training logs changed.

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
