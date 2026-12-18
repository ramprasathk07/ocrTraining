<div align="center">

# HindiDoc-OCR

**Hindi + English document OCR on DeepSeek-OCR 2: printed and handwritten text, grounded layout blocks, English translation**

[![CI](https://github.com/ramprasathk07/ocrTraining/actions/workflows/ci.yml/badge.svg)](https://github.com/ramprasathk07/ocrTraining/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](pyproject.toml)
[![Base model](https://img.shields.io/badge/base-DeepSeek--OCR%202%20%283B%20MoE%29-4d6bfe)](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
[![Fine-tuning](https://img.shields.io/badge/fine--tuning-LoRA%20%28PEFT%29-f47230)](training/README.md)
[![Stage](https://img.shields.io/badge/stage%201M-done-2ea44f)](#results)
[![Hindi adapter](https://img.shields.io/badge/Hugging_Face-Hindi_adapter-yellow?logo=huggingface)](https://huggingface.co/Ramkan7/DeepSeek-OCR-2-Hindi)
[![Indic multilingual adapter (gated)](https://img.shields.io/badge/Hugging_Face-Indic_multilingual_gated-yellow?logo=huggingface)](https://huggingface.co/Ramkan7/DeepSeek-OCR-2-Indic)

[Results](#results) · [Recipe](#training-recipe) · [Roadmap](#roadmap) · [Quickstart](#quickstart) · [Evaluation](#evaluation) · [Docs](#documentation) · [Reports](#training-reports)

</div>

**Stage 1A** · printed Hindi + English word and full-page pilot · [Training and release workflow](WORKFLOW.md) (dataset inventory and pilot notes live in the local, git-ignored `data_src/`)

The pilot uses [NayanaOCR Corpus 2025](https://huggingface.co/datasets/Cognitive-Lab/NayanaOCR_Corpus_2025) by Cognitive Lab (Kolavi et al., 2025), CC BY-NC 4.0 with supplemental terms. The existing Hindi adapter predates this experiment.

## News

- **2026-12-02** · Stage 1M (multilingual) finished: 6,250 steps on one AMD MI300X in about 7 hours. The model now reads printed Bengali, Gujarati, Punjabi, Odia, Tamil and Telugu words and handwritten Bengali, Gujarati, Punjabi and Tamil words. On held-out dev words, mean CER fell from 119% to **3.9%** (new printed) and from 136% to **11.1%** (new handwritten). Hindi, Marathi and English did not get worse: their mean CER went from 7.9% to **5.4%**.
- **2026-12-02** · Stage 1B (handwritten Hindi + English) on the MI300X was stopped at step 2,162 of 13,594 so that 1M could run while the server was available. 1M starts from 1B checkpoint-2000 (dev loss 0.474).
- **2026-11-28** · Stage 1A (printed Hindi) finished: 2,500 steps on one L4. On held-out printed words, CER fell from 1,442% (untrained) to **4.0%**, WER to **9.0%**, and exact match rose from 0.5% to **91.0%**.
- **2026-11-19** · Untrained baseline measured on the test data.

## Introduction

HindiDoc-OCR fine-tunes [DeepSeek-OCR 2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) (3B MoE) to read Hindi and English documents, printed and handwritten. For each page the model returns **grounded bilingual blocks**: box, layout label, reading order, source text and English translation. A separate renderer rebuilds the translated PDF from them. Stage 1M extends word reading to six more Indian languages: Bengali, Gujarati, Punjabi, Odia, Tamil and Telugu.

- **Staged LoRA training:** words, then lines and handwriting, then whole pages, then translation. Each stage trains a fresh adapter on the previous merged checkpoint.
- **Indic-aware evaluation:** every checkpoint is scored against the untrained model with CER, akshara error rate (AER), WER, matra error rate, 1 − NED, exact match and latency, with pass/fail gates per stage.
- **Reproducible from 1 to N GPUs:** the config fixes the global batch and the whole sample plan, so 1 GPU and 8 GPUs train the same recipe.

## Results

### Stage 1M: six more Indian languages

Scored on public dev data that was never trained on: the official val splits of the [Mozhi](https://ilocr.iiit.ac.in/dataset/7/) printed word sets and the [IIIT-INDIC-HW-WORDS](https://ilocr.iiit.ac.in/) handwritten word sets, 200 words per language, plus 200 [IAM](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) English handwritten lines. Words use one 768 px view and lines one padded 1024 px view, with greedy decoding at batch 1 on an RTX 3060. "Start" is the 1B checkpoint-2000 that 1M trained from.

| CER % (dev, 200 each) | Start | 1200 | 2400 | 3600 | 4800 | **6250** | Exact match %, start → 6250 |
|---|---:|---:|---:|---:|---:|---:|---:|
| *New handwritten* | | | | | | | |
| Bengali handwritten | 111.6 | 35.5 | 27.0 | 23.8 | 21.3 | **19.9** | 0.0 → 50.0 |
| Gujarati handwritten | 108.4 | 26.9 | 17.2 | 14.6 | 11.7 | **11.7** | 0.0 → 60.0 |
| Punjabi handwritten | 113.6 | 15.6 | 11.5 | 7.5 | 6.7 | **5.7** | 0.0 → 79.5 |
| Tamil handwritten | 209.6 | 18.6 | 12.8 | 8.6 | 7.6 | **6.9** | 0.0 → 67.5 |
| *New printed* | | | | | | | |
| Bengali printed | 117.5 | 10.9 | 6.9 | 4.2 | 3.3 | **2.9** | 8.0 → 91.0 |
| Gujarati printed | 105.3 | 9.3 | 5.8 | 4.4 | 4.2 | **4.1** | 1.0 → 90.5 |
| Punjabi printed | 109.3 | 8.3 | 4.4 | 3.1 | 2.2 | **2.9** | 5.0 → 96.5 |
| Odia printed | 109.6 | 20.3 | 9.2 | 6.2 | 4.4 | **5.0** | 10.5 → 90.0 |
| Tamil printed | 157.5 | 9.6 | 6.3 | 5.0 | 4.4 | **3.9** | 0.5 → 84.0 |
| Telugu printed | 115.3 | 15.7 | 9.6 | 6.4 | 4.7 | **4.7** | 2.5 → 86.5 |
| *Kept from 1B* | | | | | | | |
| Hindi handwritten | 16.1 | 18.2 | 13.2 | 10.8 | 10.7 | **10.9** | 59.0 → 66.5 |
| Hindi printed | 3.0 | 2.9 | 2.9 | 2.5 | 3.0 | **2.3** | 94.0 → 93.0 |
| Marathi printed | 2.7 | 2.3 | 1.3 | 1.9 | 1.3 | **1.5** | 92.5 → 94.5 |
| English handwritten lines | 9.8 | 8.2 | 7.9 | 7.6 | 7.0 | **6.9** | 31.0 → 39.5 |

**Training curves.** Loss is logged every 10 steps. Dev loss is measured every 600 steps on 3,000 held-out samples covering every language. The dashed line marks the start of epoch 2.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training-1m-dark.png">
  <img alt="Stage 1M training: loss falls from 3.55 to about 0.22 over 6,250 steps. Dev loss falls at every measurement: 0.568, 0.436, 0.383, 0.340, 0.314, 0.296, 0.285, 0.274, 0.267 and 0.267 at steps 600 to 6000. The learning rate warms up to 1e-4 and decays on a cosine to zero" src="assets/training-1m.png">
</picture>

**CER per dev set, start against step 6250 (left), and mean CER per language group at each evaluated checkpoint (right).** CER above 100% is drawn at the edge and labelled with its value.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eval-1m-dark.png">
  <img alt="Left: every new language starts above 100% CER (105 to 210) and ends between 2.9% and 5.0% printed and between 5.7% and 19.9% handwritten; Hindi, Marathi and English end at or below their start. Right: mean CER of the new handwritten group falls 136, 24.2, 17.1, 13.6, 11.8, 11.1; new printed 119, 12.4, 7.0, 4.9, 3.9, 3.9; kept languages 7.9, 7.9, 6.3, 5.7, 5.5, 5.4" src="assets/eval-1m.png">
</picture>

- **Every new script is learned.** The start model was never trained on these scripts and produces runaway output on them: CER 105–210%, exact match at most 10.5%. At step 6250, printed CER is 2.9–5.0% with 84–96.5% exact match, and handwritten CER is 5.7–19.9%.
- **No forgetting.** Hindi handwritten CER went 16.1% → 10.9%, English lines 9.8% → 6.9%, Hindi printed 3.0% → 2.3% and Marathi 2.7% → 1.5%. Both Hindi gates pass from step 2400 on. At step 1200, handwritten Hindi was 2.2 points worse than the start (the gate allows 1.0); it had recovered by step 2400.
- **Bengali handwriting is the hardest set:** 19.9% CER, 50% exact match.
- **Gains have flattened.** From step 4800 to 6250, every source moves by at most 1.4 points, and dev loss goes from 0.274 to 0.267. Dev loss falls at every measurement, so there is no sign of overfitting.
- **200 words per language is a small sample.** Differences of 1–2 CER points between nearby checkpoints are within noise (for example Punjabi printed: 2.2% at step 4800, 2.9% at step 6250).
- **Latency:** 0.5–0.7 s per word and 0.9–1.0 s per line on the RTX 3060 (eager attention).

Charts and numbers come from [`assets/make_charts_1m.py`](assets/make_charts_1m.py). Scores for every checkpoint and source are in [`assets/stage1m_dev_eval.json`](assets/stage1m_dev_eval.json).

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

| Stage 1M | |
|---|---|
| Start | Stage 1B checkpoint-2000, merged (1A checkpoint-2500 + 2,000 steps of the 1B mix) |
| Trainable | LoRA r32/α64, **24.8M parameters (0.73% of 3.39B)**: DeepEncoder V2 attention and MLP at LR 5e-5; decoder attention and MoE shared experts at LR 1e-4; dropout 0.05 |
| Frozen | SAM, conv downsampler, projector, MoE router and routed experts, embeddings, LM head |
| Data | 300K samples per epoch × 2 epochs = 600K. **60% new languages:** IIIT handwritten words in Bengali, Gujarati, Punjabi and Tamil (9% each) and Mozhi printed words in Bengali, Gujarati, Punjabi, Odia, Tamil and Telugu (4% each). **40% the 1B mix:** Hindi and English handwritten words, lines and pages, IAM lines, and Mozhi Hindi and Marathi printed words. Epoch 1 starts with 30% words only |
| Image | words: one 768 × 768 view; lines and pages: one padded 1024 × 1024 view |
| Optimisation | global batch 96 (48 × 2 accumulation steps), cosine schedule, 3% warmup, weight decay 0.01, gradient clip 1.0, no gradient checkpointing |
| Hardware | 1 × AMD MI300X (192 GB, ROCm), 3–4 s per step, about 7 hours |

Config: [`configs/stage1/1m_multilingual.toml`](configs/stage1/1m_multilingual.toml). Odia handwriting is left out because its val and test archives contain no images. On ROCm, SAM runs in math attention, because the memory-efficient SDPA kernel applied SAM's relative-position bias incorrectly.

## Roadmap

| Stage | What the model learns | Status |
|---|---|---|
| 0 | Nothing: data, splits, baseline, smoke tests | ✅ Done |
| 1A | Printed Hindi | ✅ Done (2026-11-28) |
| 1B | Handwritten Hindi + English, lines and paragraphs | 🟡 Partial: stopped at step 2,162 of 13,594 (2026-12-02); checkpoint-2000 started 1M |
| 1M | Six more Indian languages: printed Bengali, Gujarati, Punjabi, Odia, Tamil, Telugu; handwritten Bengali, Gujarati, Punjabi, Tamil | ✅ Done (2026-12-02) |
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

### External storage on a GPU server

Set `OCR_DATA_ROOT=/data/sknigam/ocrTraining` in the repository's `.env` or export it
in the shell. The shell takes precedence. Leave it unset for the original layout.
Run commands from the code checkout. The TOML configs stay there. The data engine,
training, sweep, evaluation and W&B shortlist resolve paths starting with
`downloads/`, `dataEngine/data/`, `outputs/`, `report/` and `ckpt_mi300x/` under the
external directory. Explicit absolute paths and Hugging Face model IDs stay unchanged.

Stop jobs using these folders before relocating existing files. For a fresh destination
on Linux, run the following once from the checkout. This **moves** the three directories
and preserves their relative layout, including private golden inputs and locked splits.
If a destination already exists, check its contents before merging the two copies.

```bash
export OCR_DATA_ROOT=/data/sknigam/ocrTraining
(
  set -e
  umask 077
  mkdir -p "$OCR_DATA_ROOT/dataEngine"
  for dir in downloads dataEngine/data outputs; do
    if [ -e "$OCR_DATA_ROOT/$dir" ]; then
      echo "Already exists: $OCR_DATA_ROOT/$dir" >&2
      exit 1
    fi
    test -d "$dir"
  done
  for dir in downloads dataEngine/data outputs; do
    mv -nT "$dir" "$OCR_DATA_ROOT/$dir"
    test ! -e "$dir"
  done
)
python -m scripts.evaluate_wandb_latest --check-data --allow-test-split
```

For new SSH sessions also save the setting in `.env`. If you use W&B training logs,
set `WANDB_DIR=/data/sknigam/ocrTraining` there as well. Move existing private reports
and any local `ckpt_mi300x` checkpoints to their corresponding paths if applicable.
Shell redirection uses the shell environment, so export the root before redirecting
logs to `"$OCR_DATA_ROOT/outputs/eval/hi_en_4x500.log"`. The default server bundle
will be `/data/sknigam/ocrTraining/outputs/eval/hi_en_4x500.json`. Copy it back before
running the PC importer. Changing only the storage prefix preserves dataset hashes.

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
torchrun --nproc_per_node=N -m evaluation --config configs/eval/test_data.toml --split test --allow-test-split --checkpoint start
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
            └─ 1M: 1B mix + handwritten and printed words in 6 more Indian languages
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
configs/              data/, stage1/ (1a_printed, 1b_handwritten, 1c_joint, 1m_multilingual), eval/
tests/                pytest, CPU only, no model download
assets/               README charts + make_charts.py, make_charts_1m.py (public dev scores only)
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
- The [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) (University of Bern), for English handwritten lines.
- Hugging Face [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft).
