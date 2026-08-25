# SCHEDBench Dataset Generator

[![arXiv](https://img.shields.io/badge/arXiv-2608.00991-b31b1b.svg)](https://arxiv.org/abs/2608.00991)
[![version](https://img.shields.io/badge/version-1.0-blue.svg)](https://github.com/SCHEDBench/SCHEDBench_Datagen)
[![GitHub](https://img.shields.io/badge/GitHub-Code-black.svg?logo=github)](https://github.com/SCHEDBench/SCHEDBench_Datagen)
[![Dataset](https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-yellow.svg)](https://huggingface.co/datasets/SCHEDBench/SCHEDBench)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)



### SCHEDBench: A Benchmark for Evaluating LLM Constraint Faithfulness in Natural-Language Combinatorial Scheduling


Generator for the SCHEDBench scheduling-benchmark
dataset variants (v1 plain, v2 constraint-shuffle, v3A themed, v3B paraphrased, v4 full-variation). SCHEDBench is a natural-language benchmark for evaluating combinatorial scheduling constraint faithfulness. Grounded in canonical scheduling instances, SCHEDBench assesses whether large language models (LLMs) can generate feasible, and optimal schedules. 


**To Appear in the Proceedings of the The 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026)**


## Install

```bash
pip install -r requirements.txt
```

Python 3.10+. Tested on Linux and macOS.

## Source data layout

To respect original provenance, we do not directly redistribute the canonical source matrices; they can instead be obtained from the public repositories listed in the SCHEDBench paper (Appendix A). Place raw problem instances under `data/`:

```
data/
├── jssp/           # JSSP (.json instances, JSPLib format)
├── inrc-1/         # INRC nurse rostering
├── itc/            # ITC course timetabling
├── nsplib/         # NSPLib nurse scheduling
└── psplib/         # RCPSP single- and multi-mode (PSPLib .sm/.mm files)
```

Exact subdirectories each domain reads are defined at the top of
`src/domains/<domain>/translate.py`.

## Compute BKS (once)

The compile step joins translations with canonical best-known-solution values
read from `outputs/bks/`. Populate that directory once before generating any
variants. Step 2 picks its targets from step 1's output, so run a translation
pass first:

```bash
python step1_translate.py
python step2_solutions.py --bks
```

`--bks` looks up the canonical BKS value for every translated instance from
the reference tables under `data/` and writes one `<domain>_solutions.json`
per family to `outputs/bks/`. (To solve locally with OR-Tools CP-SAT instead,
use `--solve`; results land in `outputs/solutions/`.) Re-use the same
`outputs/bks/` across all variants.

## Generate all 5 variants

```bash
bash generate_all_variants.sh
```

Per variant the script:
1. Toggles `theming` / `paraphrasing` / `shuffle` in
   `config/translation_config.yaml`.
2. Runs `python step1_translate.py` → `outputs/raw-translations-<variant>/`.
3. Runs `python step3_compile.py --sample_random` → one compiled JSON in
   `outputs/compiled/`.

After all variants are built, `step3b_subsample.py` runs once to emit the
aligned 470-instance subsets with suffix `_subsampled_all_and_some_100`.

Subset of variants:
```bash
VARIANTS="v1 v4" bash generate_all_variants.sh
```

Skip the final subsample pass:
```bash
SKIP_SUBSAMPLE=1 bash generate_all_variants.sh
```

## Outputs

```
outputs/compiled/
├── full_compiled_v1_plain_randomized.json
├── full_compiled_v2_plain_shuffled_randomized.json
├── full_compiled_v3A_themed_randomized.json
├── full_compiled_v3B_paraphrased_randomized.json
├── full_compiled_v4_templated_shuffled_randomized.json
└── full_compiled_*_subsampled_all_and_some_100.json   # 470-instance aligned subsets
```

## Reproducibility

The global seed (default `42`) lives in `config/translation_config.yaml` under
`seed`. To override without editing the file, export `DATASET_SEED_OVERRIDE`:

```bash
DATASET_SEED_OVERRIDE=123 bash generate_all_variants.sh
```

Per-axis seeds in the same config rotate one axis at a time:
- `shuffle_seed` — v2 constraint reordering
- `theme_seed` — v3A entity-theme assignment
- `paraphrase_seed` — v3B template selection

Each defaults to `0`, which keeps v2↔v4, v3A↔v4, v3B↔v4 axis-aligned in
`generate_all_variants.sh`. Set to any non-zero integer to re-randomize that
axis only.
