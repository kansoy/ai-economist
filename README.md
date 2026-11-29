# Can a Language Model Write Like an Economist? — Replication Package

[![Verify Replication](https://github.com/kansoy/ai-economist/actions/workflows/replicate.yml/badge.svg)](https://github.com/kansoy/ai-economist/actions/workflows/replicate.yml)
[![Paper PDF](https://img.shields.io/badge/Working%20Paper-PDF%20(28%20pp)-111111)](https://fatih.ai/ai_economist.pdf)
[![Release](https://img.shields.io/badge/Release-v2026.11.29-4A4A4A)](https://github.com/kansoy/ai-economist/releases/tag/v2026.11.29)
[![License: MIT](https://img.shields.io/badge/License-MIT-828282)](LICENSE)

Replication code, training and evaluation scripts, and anonymised evaluation data for *Can a Language Model Write Like an Economist?* (Fatih Kansoy, University of Oxford, November 2026; revised 28-page working paper, 29 November 2026).

- **Working Paper (28 pages):** [fatih.ai/ai_economist.pdf](https://fatih.ai/ai_economist.pdf) · [SSRN `7756684`](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7756684)
- **Research Summary:** [fatih.ai/research/ai_economist/](https://fatih.ai/research/ai_economist/)
- **Project Page:** [fatih.ai/projects/ai-economist/](https://fatih.ai/projects/ai-economist/)
- **Release Note:** [fatih.ai/news/2026-11-19-ai-economist/](https://fatih.ai/news/2026-11-19-ai-economist/)

## Abstract

Frontier large language models now can solve Millennium mathematical problems, write thousand-line code without mistakes, and draft fluent prose in seconds. However, even though the writing is smooth, it rarely passed as an economist's own in my preliminary test. When I asked GPT-6.1 Sol to choose between a paragraph from an original economics paper and Claude Opus 5.5's revision of it (after showing it detailed rules for economic writing plus examples from published papers) in 120 instances, the blind judge chose the original in 119 showings. Instead of giving it rules about written style, I fine-tune an open 31B language model on one GPU using 5,267 draft-author pairs from pre-2023 papers and train it adversarially against a co-trained judge using a length-adjusted reward. Across two runs of Stage 2 on my full 191-record set, this adversarial training raises the share of blind comparisons attributed to the authors by 21.1 and 20.8 percentage points over supervised fine-tuning, with comparable improvements on the 93 non-pilot records and a length-matched subset in each run. On 2026 working-paper introductions, final revisions are chosen as the authors' in 70.8 and 68.2 per cent under GPT-6.1 Sol, which wrote the test drafts, and 55.8 and 54.4 per cent (with both intervals including 50 per cent) under Claude Opus 5.5. On the other hand, no version yields more than 50 per cent outside attribution for pre-2023 papers. I also find that the proportion of major content changes flagged by blind annotators is higher for trained writers than for Claude Opus 5.5 given a writing guide, so authors should verify that revisions preserve meaning. Run 1, however, fails my fidelity rule.

## Headline Results

![Figure 2: Share of showings in which outside frontier judges take each version for the authors' paragraph across 2026 working papers and 1999–2022 papers](assets/fig2_attribution.png)

All estimates below are reproduced verbatim by `python3 run_all.py` from `data/`:

| Benchmark / Metric | GPT-6.1 Sol | Claude Opus 5.5 | Notes |
|---|---:|---:|---|
| Raw GPT draft — 2026 papers (`N = 137`) | 6.9% | 8.4% | 0.0% / 0.0% on 1999–2022 (`N = 54`) |
| Guided Opus + writing guide — 2026 papers (`N = 137`) | 21.2% | 7.7% | 1.9% / 0.9% on 1999–2022 (`N = 54`) |
| Supervised 31B writer, Step 0 (Run 1) — 2026 papers | 40.1% | 40.5% | 11.1% / 13.9% on 1999–2022 |
| Adversarial 31B writer, Final (Run 1) — 2026 papers | **70.8%** | **55.8%** | 31.5% / 25.9% on 1999–2022 |
| Adversarial 31B writer, Final (Run 2) — 2026 papers | **68.2%** | **54.4%** | 25.9% / 25.0% on 1999–2022 |
| Pooled adversarial gain (all 191 records, both judges) | **+21.1 pp** (Run 1) | **+20.8 pp** (Run 2) | 95% CIs `(15.4, 26.6)` and `(15.6, 26.0)`; 5/5 rules met |
| Unseen non-pilot records (`N = 93`, 57 papers) | **+20.2 pp** (Run 1) | **+21.5 pp** (Run 2) | 95% CIs `(13.4, 27.1)` and `(14.6, 28.7)`; paper-disjoint `20` (15 papers): `+12.5` / `+30.0`; dedup `190`: `+21.2` / `+20.9` |
| Equal-length subset (ratio in `[1/1.05, 1.05]` of Step 0) | **+21.4 pp** (`n = 124`) | **+19.3 pp** (`n = 135`) | 95% CIs `(14.8, 28.1)` and `(13.4, 25.2)` |
| Fidelity-adjusted Run 1 gain (major flag = failure) | **+14.1 pp** | **+19.1 pp** | 95% CIs `(8.7, 20.1)` and `(13.0, 25.3)`; Run 1 fails fidelity rule |
| Human reading test (23 readers, 95 answers, pooled) | 41.0% vs. trained | 61.8% vs. raw draft | Difference `20.8 pp`, 95% CI `(6.9, 35.1)` (exploratory) |

## Replication Scope & Data Availability

`run_all.py` reproduces the reported analyses from the released verdicts, annotations, metadata, reading responses, and training logs. Training and fresh API evaluation require source paragraphs and model inputs that are not included in this package.

| Component | Source & Access Route | Included Here? | Reproducibility Scope |
|---|---|---|---|
| Evaluation verdicts, fidelity annotations, test metadata, training logs, and anonymised reading-test responses (`data/*.jsonl`) | Generated by the author's November 2026 experiment runs and reading test | **Yes** (`11` JSONL files) | Full offline reproduction of every table, figure, CI, and rule via `python3 run_all.py` |
| 2026 benchmark working papers (`59` papers, `137` records) | Publicly posted working papers from NBER, CEPR, Federal Reserve series, ECB, BIS, IMF, and arXiv (March–October 2026) | **No** (third-party copyrights; paper cluster IDs in `data/test_metadata.jsonl`) | Downloadable from source archives; paragraphs extracted from introductions per Section 2 |
| Pre-2023 training & test papers (`1999–2022`; `2,120` training papers, `53` test papers) | Open-access copies (`arXiv`, `NBER`, `RePEc`, institutional repositories) plus publisher-held articles requiring library/publisher access | **No** (third-party copyrights; paper cluster IDs for test papers in `data/test_metadata.jsonl`) | Downloadable where open access; publisher-restricted articles require institutional access or author permission |
| Commercial API judgements & content annotations | OpenAI (`gpt-6.1-sol`, `reasoning={"effort": "low"}`) and Anthropic (`claude-opus-5-5`, `output_config={"effort": "low"}`), evaluated 15–18 November 2026 | Verdicts & annotations **Yes**; model weights **No** (closed APIs) | Re-scoring own texts requires `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`; live API model behaviour may drift over time |
| Base language model (`google/gemma-4-31B-it`) | Hugging Face Hub (subject to Google Gemma Terms of Use) | **No** (download from Hugging Face) | Re-training uses `training/train_supervised.py` and `training/adversarial_trainer.py` on one 80 GB CUDA GPU |

## Quickstart: One-Command Reproduction

Requires **Python 3.10+**. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run_all.py
```

`run_all.py` runs `code/01_main_results.py` through `code/04_figures.py` sequentially, writes all tables to `output/tables/` and figures to `output/figures/`, and asserts every headline estimate, baseline, confidence-interval rule, content-fidelity check, and reading-test count against the working paper.

- **Typography fallback:** When LuaLaTeX with Source Serif Pro is installed, `code/04_figures.py` embeds exact manuscript typography via Matplotlib's `pgf` backend; otherwise it falls back automatically to embedded TrueType vector PDF and 300-DPI PNG output (verified in GitHub Actions on Ubuntu).

## Training & Evaluation Pipeline (`training/`)

Re-running GPU training requires a single 80 GB CUDA GPU (`google/gemma-4-31B-it` in 4-bit NF4) and the optional dependencies in `training/requirements.txt` (`torch`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `datasets`, `safetensors`, `openai`, `anthropic`). Outside evaluation scripts require `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` in the environment and invoke both providers at low reasoning effort (`reasoning={"effort": "low"}` for OpenAI; `output_config={"effort": "low"}` for Anthropic).

> **Important (`evaluate_judges.py` append mode):** `training/evaluate_judges.py` opens `--out-verdicts` and `--out-summary` in append (`"a"`) mode so multi-step checkpoints can write into one log. Always pass **new output paths** for a fresh evaluation run to avoid duplicating rows into existing verdict files.

| Stage | Script | Purpose |
|---|---|---|
| Dependencies | `training/requirements.txt` | Optional GPU training and API evaluation dependency manifest (archived Colab floors) |
| Prompts | `training/prompts.py` | Exact draft, writer, internal-judge, outside-judge, and content-fidelity prompts (Online Appendix A; guided Opus style guide abbreviated) |
| Stage 1 & Judge Pre-Training | `training/train_supervised.py` | Supervised fine-tuning of the writer LoRA on 5,267 pairs (`writer`) and solo pre-training of the internal judge on 1,225 clean pairs (`judge`) |
| Stage 2 Adversarial GRPO | `training/adversarial_trainer.py` | Single-GPU 3-adapter trainer (writer, frozen Stage 1 KL anchor, co-trained judge) with order-balanced log-odds reward, within-group log-length debiasing, replay buffer, and accuracy-floor pausing |
| Outside Judge Scoring | `training/evaluate_judges.py` | Order-balanced blind authorship evaluation under GPT-6.1 Sol and Claude Opus 5.5 at low reasoning effort (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) with paper-clustered bootstrap CIs |
| Content-Fidelity Audit | `training/evaluate_fidelity.py` | Blind category-level content audit (`dropped`, `added`, `hedge`, `entity`, `meaning`, overall verdict) at low reasoning effort against each input draft (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) |

## Repository Structure

```text
.
├── run_all.py                  # One-command reproduction and assertion suite
├── requirements.txt            # Minimal replication dependencies (matplotlib, numpy)
├── DATA_DICTIONARY.md          # Complete field-level schema for data/*.jsonl
├── CHANGELOG.md                # Release history
├── CITATION.cff                # Machine-readable citation metadata
├── LICENSE                     # MIT Licence
├── .github/workflows/
│   └── replicate.yml           # Continuous replication CI on Ubuntu / Python 3.12
├── assets/
│   └── fig2_attribution.png    # Preview of Figure 2 rendered from code/04_figures.py
├── code/
│   ├── 01_main_results.py      # Baselines, Table 2, equal-length subset, 5 decision rules
│   ├── 02_content_fidelity.py  # Table A2 (Panel A, differences, Panel B joint outcomes)
│   ├── 03_reading_test.py      # Human reading-test estimates and reader-clustered CIs
│   └── 04_figures.py           # Figures 2, A1, and A2 (vector PDF + 300-DPI PNG)
├── data/
│   ├── test_metadata.jsonl
│   ├── run1_verdicts.jsonl
│   ├── run2_verdicts.jsonl
│   ├── baseline_verdicts.jsonl
│   ├── run1_summary.jsonl
│   ├── run2_summary.jsonl
│   ├── baseline_summary.jsonl
│   ├── fidelity_annotations.jsonl
│   ├── reading_test.jsonl
│   ├── training_log_run1.jsonl
│   └── training_log_run2.jsonl
├── training/
│   ├── requirements.txt
│   ├── prompts.py
│   ├── train_supervised.py
│   ├── adversarial_trainer.py
│   ├── evaluate_judges.py
│   └── evaluate_fidelity.py
└── output/                     # Generated by run_all.py (gitignored)
    ├── tables/
    └── figures/
```

## Exhibit Map

| Paper Exhibit | Script | Output File |
|---|---|---|
| Baselines (Section 4 & Figure 2: GPT draft and guided Opus) | `code/01_main_results.py` | `output/tables/baselines.csv`, `output/tables/main_results.json` |
| Table 2 (Outside judges before and after adversarial training, including Panel C equal-length subset within 5% of Step 0 supervised revision length) | `code/01_main_results.py` | `output/tables/table2_main.csv`, `output/tables/main_results.json` |
| Table A2 (Content fidelity of each version against its draft, Panel A differences, and Panel B joint outcomes using Run 1 supervised writer as baseline) | `code/02_content_fidelity.py` | `output/tables/tableA2_fidelity.csv`, `output/tables/tableA2_joint.csv`, `output/tables/content_fidelity.json` |
| Reading test statistics (Section 4 & Figure A2; 23 readers, 95 answers as of 17 November 2026) | `code/03_reading_test.py` | `output/tables/reading_test.json` |
| Figure 2 (How often each version is taken for the authors' paragraph) | `code/04_figures.py` | `output/figures/fig2_attribution.pdf`, `.png` |
| Figure A1 (Training dynamics in the two runs) | `code/04_figures.py` | `output/figures/figA1_training.pdf`, `.png` |
| Figure A2 (Readers choosing the human paragraph) | `code/04_figures.py` | `output/figures/figA2_readers.pdf`, `.png` |

## Data Availability Note

The original corpus paragraphs come from other researchers' papers and cannot be redistributed in full. The Online Appendix gives the main prompts for drafting, training, and judging (`training/prompts.py`), abbreviating the writing guide and published examples used for guided Opus. Every anonymised verdict, content-fidelity rating, training log, word count, number-retention indicator, and reading-test answer required to reproduce every table, figure, confidence interval, and decision rule in the paper is provided directly in `data/`. See `DATA_DICTIONARY.md` for both shipped and non-redistributable training/evaluation input schemas.

## Citation

```bibtex
@unpublished{kansoy2026aieconomist,
  title  = {Can a Language Model Write Like an Economist?},
  author = {Fatih Kansoy},
  note   = {University of Oxford Working Paper},
  month  = nov,
  year   = {2026},
  url    = {https://fatih.ai/ai_economist.pdf}
}
```

## Licence & Reuse Terms

- **Code (`run_all.py`, `code/*.py`, `training/*.py`):** Released under the MIT Licence (`LICENSE`).
- **Released evaluation data (`data/*.jsonl`):** Provided by the author for academic replication and verification of the results in *Can a Language Model Write Like an Economist?*. The anonymised reading-test records (`data/reading_test.jsonl`) contain no personal identifiers and are released solely for reproducing and auditing the exploratory reading-test estimates reported in the paper; please contact the author for any secondary reuse outside replication. Third-party manuscript texts are not included and remain subject to their respective authors' and publishers' copyrights.
