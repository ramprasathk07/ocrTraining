<div align="center">

# HindiDoc-OCR

**Hindi + English document OCR on DeepSeek-OCR 2: printed and handwritten text, grounded layout blocks, English translation**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](pyproject.toml)
[![Base model](https://img.shields.io/badge/base-DeepSeek--OCR%202%20%283B%20MoE%29-4d6bfe)](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
[![Fine-tuning](https://img.shields.io/badge/fine--tuning-LoRA%20%28PEFT%29-f47230)](training/README.md)
[![Stage](https://img.shields.io/badge/stage%201A-done-2ea44f)](#results)

[Results](#results) · [Recipe](#training-recipe) · [Roadmap](#roadmap) · [Quickstart](#quickstart) · [Evaluation](#evaluation) · [Docs](#documentation) · [Reports](#training-reports)

</div>

## News

- **2026-11-28** · Stage 1A (printed Hindi) finished: 2,500 steps on one L4. On held-out printed words, CER fell from 1,442% (untrained) to **4.0%**, WER to **9.0%**, and exact match rose from 0.5% to **91.0%**.
- **2026-11-19** · Untrained baseline measured on the test data.

## Introduction

HindiDoc-OCR fine-tunes [DeepSeek-OCR 2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) (3B MoE) to read Hindi and English documents, printed and handwritten. For each page the model returns **grounded bilingual blocks**: box, layout label, reading order, source text and English translation. A separate renderer rebuilds the translated PDF from them.

- **Staged LoRA training:** words, then lines and handwriting, then whole pages, then translation. Each stage trains a fresh adapter on the previous merged checkpoint.
- **Indic-aware evaluation:** every checkpoint is scored against the untrained model with CER, akshara error rate (AER), WER, matra error rate, 1 − NED, exact match and latency, with pass/fail gates per stage.
- **Reproducible from 1 to N GPUs:** the config fixes the global batch and the whole sample plan, so 1 GPU and 8 GPUs train the same recipe.

## Results

### Stage 1A: printed Hindi words

Scored on the official dev splits of two public datasets, never trained on: 200 [Mozhi-Hindi](https://ilocr.iiit.ac.in/dataset/7/) printed words and 200 [IIIT-HW-Dev](https://ilocr.iiit.ac.in/dataset/18/) handwritten words. One 768 px view, greedy decoding, batch 1 on an RTX 3060.

| Mozhi printed words (dev), % | Base | 500 | 1000 | 1500 | 2000 | **2500** |
|---|---:|---:|---:|---:|---:|---:|
| CER ↓ | 1442.2 | 22.5 | 11.0 | 5.8 | 4.3 | **4.0** |
| AER ↓ | 2383.6 | 25.3 | 13.5 | 7.8 | 5.5 | **5.3** |
| WER ↓ | 659.5 | 28.5 | 17.0 | 11.5 | 9.0 | **9.0** |
| Matra error rate ↓ | 100.0 | 30.1 | 12.8 | 7.1 | 4.9 | **4.1** |
| 1 − NED ↑ | 0.8 | 85.4 | 92.2 | 95.9 | 96.9 | **96.9** |
| Exact match ↑ | 0.5 | 71.5 | 83.0 | 88.5 | 91.0 | **91.0** |

| IIIT-HW handwritten words (dev), % | Base | 500 | 1000 | 1500 | 2000 | **2500** |
|---|---:|---:|---:|---:|---:|---:|
| CER ↓ | 388.8 | 85.8 | 79.9 | 78.2 | 76.4 | **78.0** |
| WER ↓ | 376.5 | 98.5 | 98.0 | 97.5 | 97.0 | **97.0** |
| 1 − NED ↑ | 0.1 | 21.0 | 26.9 | 28.6 | 31.0 | **29.5** |
| Exact match ↑ | 0.0 | 1.5 | 2.0 | 2.5 | 3.5 | **3.5** |

**Training curves.** Loss is logged every 10 steps; dev loss is measured every 500 steps on 2,000 held-out Mozhi words. The dashed line marks the start of epoch 2.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training-dark.png">
  <img alt="Stage 1A training: loss falls from 6.4 to about 0.12 over 2,500 steps; dev loss 0.443, 0.244, 0.166, 0.142 and 0.138 at steps 500 to 2500 stays just above the training loss, so there is no overfitting; the learning rate warms up to 1e-4 and decays on a cosine to zero" src="assets/training.png">
</picture>

**CER, WER and exact match for every checkpoint** (100 to 2,500; the untrained model is in the table above, far off the chart):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eval-dark.png">
  <img alt="Printed-word CER falls from 82.5% at step 100 to 4.0% at step 2500 and WER from 82.5% to 9.0%; exact match rises from 17.5% to 91.0%. Handwritten words improve slowly: CER from 93.7% to 78.0%, exact match stays below 5%" src="assets/eval.png">
</picture>

- **No overfitting.** Dev loss falls with the training loss to the end: 0.443 → 0.244 → 0.166 → 0.142 → 0.138, a final gap of +0.011. Gains flatten in epoch 2, so 1A is saturated on words.
- **The untrained model hallucinates** (long HTML tables for a single word), so its error rates are far above 100%. 1 − NED and exact match are bounded and easier to compare.
- **Matra errors fell fastest**, from 30.1% at step 500 to 4.1% at step 2500.
- **Handwriting moves little** (CER 93.7% at step 100 → 76–78% from step 1800). 1A trains on printed text only; handwriting is Stage 1B.
- **Words are not enough for paragraphs.** Single-word crops do not teach multi-line reading, so the next run adds lines, paragraphs and English replay.
- **Latency:** 0.4–0.5 s per word for every fine-tuned checkpoint.
- **Gate:** 1A passes at printed CER ≤ 3% on the full dev suite (2,000 words per source). That run is still to come.

Charts and numbers come from [`assets/make_charts.py`](assets/make_charts.py) (scores for every checkpoint in [`assets/stage1a_dev_eval.json`](assets/stage1a_dev_eval.json)).

## Training recipe

| Stage 1A | |
|---|---|
| Base model | `deepseek-ai/DeepSeek-OCR-2`, pinned revision `aaa02f3` |
| Trainable | LoRA, **3.05M parameters (0.09% of 3.39B)**: DeepEncoder V2 attention r8/α16 at LR 5e-5, decoder attention r16/α32 at LR 1e-4, dropout 0.05 |
| Frozen | SAM, conv downsampler, projector, MoE router and experts, embeddings, LM head |
| Data | Mozhi-Hindi printed word crops (79,762 train words, sampled as 80K per epoch) × 2 epochs = 160K samples |
| Image | one 768 × 768 view, no tiling |
| Optimisation | global batch 64, cosine schedule, 3% warmup, weight decay 0.01, gradient clip 1.0, gradient checkpointing |
| Hardware | 1 × NVIDIA L4 (24 GB), about 29 s per step, about 20 GPU-hours |

Config: [`configs/stage1/1a_printed.toml`](configs/stage1/1a_printed.toml). The L4 run overrode four values: `epoch_size = 80000`, `per_device_batch_size = 32` (2 accumulation steps), `save_steps = 100`, `eval_steps = 500`.

## Roadmap

| Stage | What the model learns | Status |
|---|---|---|
| 0 | Nothing: data, splits, baseline, smoke tests | ✅ Done |
| 1A | Printed Hindi | ✅ Done (2026-11-28) |
| 1B | Handwritten Hindi + English, lines and paragraphs | ⏭️ Next |
| 1C | Joint printed + handwritten replay with golden regions | ⏳ Planned |
| 2 | Whole pages: boxes, labels, reading order, text | ⏳ Planned |
| 3 | Hindi → English translation, text only (decoder branch) | ⏳ Planned |
| 4 | Reading + translation in one model | ⏳ Planned |
| 5 | Final test, compression, renderer hand-off | ⏳ Planned |

| Milestone | Date | Deliverable |
|---|---|---|
| M1 | 2026-12-20 | Hindi document reader: reading + layout, compared with the untrained model |
| M2 | 2027-01-17 | Reader + translator in one model, final report |

The detailed plan (decisions, datasets, gates, timeline) is kept in internal docs.

## Quickstart

**Install** (Python 3.12):

```bash
# CPU / data machine
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .[dev]

# GPU machine (CUDA 11.8)
pip install -r requirements.txt                            # pyproject.toml [train,dev] + the CUDA 11.8 torch index
pip install flash-attn==2.7.3 --no-build-isolation        # or set attn_implementation = "eager"
cp .env.example .env                                      # optional: W&B / MLflow keys (tracking/)
```

The model's own code needs transformers **4.46.3**, which is pinned. Do not upgrade it.

**Data, train, evaluate:**

```bash
# 1. Data engine (add --workers N to use N CPU processes)
python -m dataEngine --config configs/data/training_data.toml download                        # official public archives
python -m dataEngine --config configs/data/training_data.toml golden                          # validate golden pages
python -m dataEngine --config configs/data/training_data.toml split                           # lock train/dev/test
python -m dataEngine --config configs/data/training_data.toml crops --source golden_regions   # region crops
python -m dataEngine --config configs/data/training_data.toml crops --source mozhi_hi         # downloads/mozhi_hi
python -m dataEngine --config configs/data/training_data.toml crops --source iiit_hw_dev      # downloads/iiit_hw_dev

# 2. Check what a config will train (builds the model without weights)
python -m training.inventory --config configs/stage1/1a_printed.toml

# 3. Smoke tests on one GPU (needs only the golden crops); --profile 20 writes Chrome traces
torchrun --nproc_per_node=1 -m training --config configs/stage1/1a_printed.toml --smoke

# 4. Train: the same command on 1 or N GPUs; --resume continues from the last checkpoint
torchrun --nproc_per_node=N -m training --config configs/stage1/1a_printed.toml

# 5. Evaluate: the untrained start vs a checkpoint, with gates
torchrun --nproc_per_node=N -m evaluation --config configs/stage1/1a_printed.toml \
    --checkpoint start --checkpoint outputs/runs/stage1a_printed/checkpoint-2500

# 6. Merge the best checkpoint; the next sub-stage starts from it
python -m training --config configs/stage1/1a_printed.toml --merge outputs/runs/stage1a_printed/checkpoint-2500
```

**New GPU server, Stage 1B** (Linux, one GPU; branch `stage1b-setup`):

```bash
git clone https://github.com/ramprasathk07/ocrTraining.git && cd ocrTraining && git checkout stage1b-setup
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pip install flash-attn==2.7.3 --no-build-isolation
cp .env.example .env && nano .env                          # WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT
set -a && source .env && set +a                            # the same keys in this shell, for the wandb CLI

# 1. Dataset files -> downloads/<set>/ (+ provenance.json); GNHK prints its manual step
python -m dataEngine --config configs/data/training_data.toml download
python -m dataEngine --config configs/data/training_data.toml --workers $(nproc) crops --source mozhi_hi
python -m dataEngine --config configs/data/training_data.toml --workers $(nproc) crops --source iiit_hw_dev
python -m dataEngine --config configs/data/training_data.toml --workers $(nproc) crops --source icdar24_hw_words
python -m dataEngine --config configs/data/training_data.toml --workers $(nproc) crops --source icdar24_hw_lines
python -m dataEngine --config configs/data/training_data.toml --workers $(nproc) crops --source icdar24_hw_pages
python -m dataEngine --config configs/data/training_data.toml --workers $(nproc) crops --source iam_lines

# 2. Start checkpoint: 1A step 2500 from W&B (or copy the folder), merged into the base model
wandb artifact get "$WANDB_ENTITY/$WANDB_PROJECT/model-stage1a_printed:v25" --root outputs/runs/stage1a_printed/checkpoint-2500
python -m training --config configs/stage1/1a_printed.toml --merge outputs/runs/stage1a_printed/checkpoint-2500

# 3. 1B logs to its own W&B project (training + evals); MLFLOW_TRACKING_URI stays empty without a server
sed -i 's/^WANDB_PROJECT=.*/WANDB_PROJECT=hindi-doc-ocr-stage1b/' .env && set -a && source .env && set +a

# 4. Check, smoke test, baseline, train
python -m training.inventory --config configs/stage1/1b_handwritten.toml   # 10,764,288 trainable
torchrun --nproc_per_node=1 -m training --config configs/stage1/1b_handwritten.toml --smoke        # S9: peak memory
torchrun --nproc_per_node=1 -m training --config configs/stage1/1b_handwritten.toml --profile 20   # real samples/s
torchrun --nproc_per_node=1 -m evaluation --config configs/stage1/1b_handwritten.toml --checkpoint start
# a fixed run id keeps one W&B run across restarts; after a stop, rerun with --resume added
WANDB_RUN_ID=stage1b-handwritten-ada-20261201 WANDB_RESUME=allow nohup torchrun --nproc_per_node=1 -m training --config configs/stage1/1b_handwritten.toml > stage1b_train.log 2>&1 &
```

Checkpoints every 250 steps (~19 in all, ~130 MB each, all kept and uploaded to W&B when `WANDB_LOG_MODEL=checkpoint`); dev loss every 500.

| Output | Where |
|---|---|
| Data | `outputs/data/` |
| Training | `outputs/runs/<run>/`: checkpoints, TensorBoard logs, `run_manifest.json`, `smoke.json`, `adapter/`, `merged/` |
| Predictions | `<checkpoint>/eval/<config name>/<split>/` (`start` and hub ids under `[eval].output_dir`) |
| Reports | `report/<run>/report_<split>.md` + `.json`, git-ignored because comparisons quote private text |

## Evaluation

- **Before vs after.** The first `--checkpoint` is "before" and every later one is compared with it. `start` is the config's starting model; a folder or hub id also works.
- **Crop metrics,** per source, script and language: CER, AER, WER, matra/diacritic error rate, 1 − NED, exact match and mean latency, plus the change against "before", gates and the most improved and regressed items.
- **Page metrics:** page CER, layout AP / mAP@50, box IoU, block F1, reading order, valid output.
- **Caching.** Predictions are reused while items, image mode, generation settings and weights are unchanged.

```bash
python -m dataEngine --config configs/data/test_data.toml golden
python -m dataEngine --config configs/data/test_data.toml split
python -m dataEngine --config configs/data/test_data.toml --workers 8 crops --source golden_regions
torchrun --nproc_per_node=N -m evaluation --config configs/eval/test_data.toml --split test --checkpoint start
```

The test data is the golden test pages plus the Mozhi and IIIT-HW test splits. Flags, metric definitions, output paths and caching: [evaluation/README.md](evaluation/README.md).

## How it works

<details>
<summary><b>Stages and training types</b></summary>

**A training type is a task in `dataEngine/tasks.py`.** Each task defines its prompt, the record kind it reads, and how a record becomes (prompt, target, image).

| Task | Records | Used in |
|---|---|---|
| `crop_ocr` | crop folders (`python -m dataEngine … crops`) | Stage 1A / 1B / 1C |
| `page_parse` | `pages.jsonl` + locked splits + image root | Stage 2, page evaluation |

**A stage or sub-stage is one run config in `configs/stage<N>/`.** Its `[stage]` section names it and links it to the stage it starts from:

```toml
[stage]
id = "1B"
description = "handwritten Hindi + English crops, separate adapter on 1A"
starts_from = "1A"   # [model].name_or_path is 1A's merged output; "base" = original OCR-2
```

`python -m training.stages` prints the tree, with each stage's tasks, data mix and status:

```
base  (original model)
    └─ 1A: printed Hindi crops (public data only)
        └─ 1B: handwritten Hindi + English crops, separate adapter on 1A
            └─ 1C: joint printed + handwritten replay with golden regions
```

Data sources can mix tasks and record kinds, and each source can set its own `image` mode (for example, tiles for pages).

</details>

<details>
<summary><b>Configuration and extending</b></summary>

Every run is one TOML file in `configs/`: the data engine (`configs/data/`), one training config per stage or sub-stage (`configs/stage<N>/`), and evaluation-only suites (`configs/eval/`). A misspelled key fails loudly; nothing falls back to a hidden default. Reference: [configs/README.md](configs/README.md).

| To add | Do |
|---|---|
| A public dataset as "images + label file" | Add a `[[sources]]` block with `converter = "labelled_folder"` in `configs/data/training_data.toml` |
| A dataset in a new format | Write `convert(source, out_dir, workers)` in `dataEngine/sources/` and register it in `CONVERTERS` |
| A new task (prompt / target) | Write one function in `dataEngine/tasks.py` and register it in `TASKS` |
| A sub-stage | Add a config to its stage folder |
| A new stage | Add a `configs/stage<N>/` folder |
| A run variant (data mix, LoRA targets, image mode) | Copy a run TOML and change values. No code |

</details>

<details>
<summary><b>Multi-GPU</b></summary>

- The GPU count comes only from the launch command (`torchrun --nproc_per_node=N`).
- The config sets the **global** batch; gradient accumulation is derived from the GPU count.
- The whole sample plan (shuffle, shares, curriculum, epochs) is built once from the seed. Each rank reads its own slice, so every GPU count sees identical data.
- Only rank 0 writes checkpoints and reports. Evaluation splits items across ranks and gathers them on rank 0.
- CUDA and ROCm machines never share one job.


</details>

<details>
<summary><b>Prompt versions and experiment tracking</b></summary>

- **Prompts** are defined once, in `dataEngine/tasks.py`; a version is a hash of the exact text. Training runs register theirs in `report/prompts/training/`, evaluations in `report/prompts/eval/` (`leaderboard.md`). A report flags any checkpoint evaluated with a prompt it was not trained on. Details: [report/README.md](report/README.md).
- **Tracking:** `cp .env.example .env` and fill in the keys. A tracker is on when its key (`WANDB_API_KEY`) or server (`MLFLOW_TRACKING_URI`) is set.
  - **Training** logs loss, learning rate, dev loss and every saved checkpoint, through the HF Trainer integrations.
  - **Evaluation** logs one run per checkpoint, with scores, gates and `report_<split>.json`, including the untrained baseline.
  - **Never sent:** predictions and markdown reports, because they quote private text. Details: [tracking/README.md](tracking/README.md).

</details>

<details>
<summary><b>Repository layout</b></summary>

```
dataEngine/           raw data → validated records
  golden.py             golden pages → page records + validation
  splits.py             train/dev/test by writer group, locked once written
  tasks.py              training types: task registry (prompt, record kind) + shared record reader
  document_ir.py        grounded block format: serialize / parse
  prompt_registry.py    prompt registry files (training and evaluation each keep one folder)
  sources/              converter registry: one dataset → crop records
models/deepseek_ocr/  model input encoding, loading, generation (shared by training + evaluation)
training/             config → deterministic data plan → LoRA training (1..N GPUs)
evaluation/           before/after runner (sharded), Indic + page metrics, report with gates
tracking/             W&B + MLflow logging, switched on by keys in .env
configs/              data/, stage1/ (1a_printed, 1b_handwritten, 1c_joint), eval/
tests/                pytest, CPU only, no model download
assets/               README charts + make_charts.py (public dev scores only)
outputs/              data, checkpoints, predictions (git-ignored)
report/               evaluation reports (git-ignored); report/prompts/ tracked
```

</details>

## Documentation

| Folder | Guide |
|---|---|
| `configs/` | [Run configs: sections, image modes, how to add a run](configs/README.md) |
| `dataEngine/` | [Raw data → validated records, converters, splits](dataEngine/README.md) |
| `models/` | [Model input encoding, loading, generation](models/README.md) |
| `training/` | [LoRA training, smoke tests, profiling, merging](training/README.md) |
| `evaluation/` | [Metrics, gates, reports, caching](evaluation/README.md) |
| `tracking/` | [W&B and MLflow logging](tracking/README.md) |
| `report/` | [Reports and prompt versions](report/README.md) |
| `tests/` | [Test suite](tests/README.md) |

## Data and privacy

- **Golden data never enters git.** `dataEngine/data/` and `outputs/` are git-ignored because the documents contain personal information. Checkpoints trained on it stay private too.
- **Public data comes only from official publishers:** AI4Bharat, IIIT-Hyderabad CVIT / `ilocr.iiit.ac.in` (MeitY–Bhashini), or the dataset authors' own release. No third-party re-uploads. Record each archive's URL, licence and SHA-256 at download.
- Several datasets are licensed for research use only, and this project is for **research and internal use**.

## Development

```bash
ruff check . && ruff format --check . && pytest
```

Code rules for this repo live in [.claude/skills/ocr-pipeline/SKILL.md](.claude/skills/ocr-pipeline/SKILL.md): no duplicated logic, no hidden defaults, simple code, 1→N GPU scaling, and a Decisions log. Read them before changing code.

## Training reports

Live training dashboards (loss, learning rate, every checkpoint's scores) are W&B reports private to the team. Ask a maintainer for access.

## Acknowledgements

- [DeepSeek-OCR 2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) by DeepSeek-AI, the base model.
- [Mozhi](https://ilocr.iiit.ac.in/dataset/7/) and [IIIT-HW](https://ilocr.iiit.ac.in/dataset/18/) from IIIT-Hyderabad CVIT (via `ilocr.iiit.ac.in`), and [AI4Bharat](https://ai4bharat.iitm.ac.in/), for the public Indic OCR data.
- Hugging Face [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft).
