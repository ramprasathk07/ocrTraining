# Stage 1 data: every usable source, how far the data can go, and what to train with it

Researched 2026-11-27 from the publishers' own pages and papers. "As published" numbers are quoted
from those pages; numbers marked **est.** are estimates. Nothing here is downloaded yet, except one
check of the ICDAR 2024 Hindi page archive (3,500 images + 3,500 label files). Part of the
[training plan](training-plan.md); the sub-stages are in [stage 1](stages/stage-1-script-adaptation.md).

## 1. Summary

- **What is missing is lines and paragraphs, not words.** Public, human-checked Hindi data is mostly
  single words, but golden regions are paragraphs. The best new sources are:
  - Mozhi **lines**, printed;
  - ICDAR 2024 HWD **pages** and IIIT-Indic-HW-UC **pages**, handwritten, cut into lines and
    paragraphs with their word boxes.
- **How far real data goes:** about 0.3M unique train samples today, and about 0.75M if
  IIIT-Indic-HW-UC is released and IMGUR5K is used.
  - With augmentation and at most 3 repeats, that is about 0.6–2M training exposures.
  - Adding at most 1M synthetic printed lines and paragraphs gives a ceiling of **about 2.5–3M
    exposures** for all of Stage 1 (40–47K steps at batch 64).
  - Beyond that, gains need new real data (more writers and documents), not more epochs.
- **Augmentation is needed** once real data is repeated (§6). It adds appearance variety, not
  vocabulary; vocabulary and fonts come from rendering real text (§4).
- **What to train:**
  - At about 100K unique samples (today's 1A), the current LoRA (3.05M parameters) is right.
  - With more data, raise capacity in steps: ranks and MLP LoRA, then expert LoRA and unfrozen
    convs and encoder layers, then the full encoder (§8).

## 2. Printed Hindi (books, magazines, newspapers)

| Source (publisher) | Content | Hindi size: train / val / test | Licence, access | Use |
|---|---|---|---|---|
| **Mozhi-Hindi, words** (IIIT-H, [ilocr #7](https://ilocr.iiit.ac.in/dataset/7/)) | words cropped from 1,000 book pages, flatbed 600 DPI | 79,762 / 10,114 / 10,173 words; 11,197 unique train words | CC BY 4.0; direct zips | 1A (in use), eval |
| **Mozhi-Hindi, lines** (IIIT-H CVIT, [paper](https://arxiv.org/abs/2205.06740), [project page](https://cvit.iiit.ac.in/usodi/tdocrmil.php)) | the same book pages, as text lines | 6,525 / 816 / 816 lines | paper says "available" on the project page; the host did not resolve from here, terms unverified | **add to 1A** (the "word + line" phase has no lines today), eval. Same pages as the words: same split |
| IIIT-Synthetic-R-Hindi ([ilocr #49](https://ilocr.iiit.ac.in/dataset/49/)) | synthetic words, 1,115 fonts | 508,725 / 72,675 / 145,350 words | no licence stated; sample labels look noisy | optional font variety: ≤ 100K after filtering against a word list |
| IIIT-Synthetic-M-Hindi ([ilocr #39](https://ilocr.iiit.ac.in/dataset/39/)) | synthetic words | 278,248 words (24,604 unique) | "pre-training only" | skip (R covers it) |
| Hindi-English line OCR ([Hugging Face](https://huggingface.co/datasets/hari31416/hindi-english-line-ocr)) | 10,617 real scanned lines from 40 publications + 86,500 synthetic lines | ~97K lines | uploader's own release; source publications and licence not confirmed | only after confirming provenance (trusted-sources rule) |
| Hindi100 (IIIT-H, [page](http://ocr.iiit.ac.in/Hindi100.html)) | 100 scanned printed pages (DAS 2016) | 100 pages | check | page-level eval |
| Sarvam indic-ocr-bench ([HF](https://huggingface.co/datasets/sarvamai/indic-ocr-bench)) | printed blocks from textbooks, newspapers, magazines; reviewed twice by language experts | 228 Hindi blocks (6,909 in 23 languages) | Apache-2.0 (HF tag) | **eval only**: the one public magazine/newspaper check |
| IndicDLP (AI4Bharat, [HF](https://huggingface.co/datasets/ai4bharat/indicdlp)) | 119,806 pages, 11 Indic languages + English, 12 domains incl. magazines and newspapers | layout boxes only, **no text** | gated, 91 GB; MIT on HF, CC BY-SA 4.0 on AIKosh (check) | Stage 2 layout, not Stage 1 |

**Magazines and newspapers:** no official Hindi set with page images plus exact text was found.
Ways to cover them:
- rendered text in magazine and newspaper layouts (§4);
- a small hand-checked real sample for dev;
- Sarvam's 228 blocks as the eval.

**Same script, other language (optional):**
- **Mozhi-Marathi** ([#10](https://ilocr.iiit.ac.in/dataset/10/)): 80,151 / 10,005 / 9,855 words, 22,959 unique train words, CC BY 4.0.
- **IIIT-Synthetic-R-Marathi** ([#52](https://ilocr.iiit.ac.in/dataset/52/)): 733,600 / 104,800 / 209,600 words, 1,071 fonts.
- V1 is Hindi + English, so use these only for glyph variety if printed reading stalls.

**Skip:** IndicSTR12-Hindi ([#30](https://ilocr.iiit.ac.in/dataset/30/), 1,083 scene words) and
synthetic scene text (#60). These are signboards, not documents.

## 3. Handwritten Hindi

| Source (publisher) | Content | Hindi size | Licence, access | Use |
|---|---|---|---|---|
| **IIIT-INDIC-HW-WORDS-Hindi** = IIIT-HW-Dev (IIIT-H, [ilocr #18](https://ilocr.iiit.ac.in/dataset/18/)) | words written in boxes on forms, flatbed 600 DPI, **12 writers** | 69,853 / 12,708 / 12,870 words; 11,030 unique train words | CC BY 4.0; direct zips | 1B (planned). Few writers. [IHTR-2023](https://ilocr.iiit.ac.in/ihtr/dataset.html) "Devanagari" (69,583 / 1,000 / 5,000) is the same IIIT-INDIC-HW data: use one |
| **ICDAR 2024 HWD** (IIIT-H, [dataset](https://ilocr.iiit.ac.in/icdar_2024_hwd/dataset.html), [report](https://cdn.iiit.ac.in/cdn/ilocr.iiit.ac.in/dataset/static/assets/img/publication/handwritten/vqa.pdf)) | free handwritten pages, 100–200 writers per language, scanned or phone | words: 85,585 train / 20,511 test; pages: **3,500 train** / 868 test (archive checked: 3,500 images + 3,500 labels, 2.8 GB); labels only for train (word boxes, reading order, text) | competition data, terms not stated | **1B**: words, plus lines and paragraphs cut from the pages. Its test has no labels: hold out part of train as dev |
| **IIIT-Indic-HW-UC** (IIIT-H, [paper](https://cdn.iiit.ac.in/cdn/ilocr.iiit.ac.in/dataset/static/assets/img/publication/handwritten/unconstrained.pdf), [page](https://cvit.iiit.ac.in/usodi/ucciohd.php)) | phone-captured paragraphs on A4, no writing constraints, 13 languages, 1,220 writers | **200K words (150K / 20K / 30K), 118 writers**, 31,237 unique words; page-level JSON (boxes, reading order, text); about 7K pages per language (**est.**: 91K pages / 13) | paper: released "upon acceptance"; project page unreachable from here | **largest handwritten Hindi paragraph source**, if released. Same collection family as IHDR 2025: dedupe |
| ICDAR 2025 IHDR (IIIT-H, [dataset](https://ilocr.iiit.ac.in/icdar_2025_Indic_HDR/dataset.html)) | phone-captured handwritten pages, 10 languages: 10,000 pages, ~400K words, ~1,000 writers | Hindi: validation (word boxes + page text) and test (no labels); Hindi counts not published | "freely available for academic and research purposes" | Hindi dev set (or training data, and then not an eval) |
| DohaScript ([paper](https://arxiv.org/abs/2602.18089), [code](https://github.com/KAS4453/DohaScript)) | 531 writers, one A4 page each, **the same six couplets** | 531 pages, 47,259 word instances, 55 distinct characters; page-level labels only | Google Drive; licence not stated | writer variety only, ≤ 3% of 1B (the text repeats, so the model would memorise it), or a writer-robustness eval |
| IIIT-Indic-Form-Test ([paper](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/towards_digitizing.pdf), [repo](https://github.com/shaoncvit/Indic_Handwritten_Form_dataset)) | filled handwritten forms, Hindi + Bengali | test set; counts not in the README | check | eval for form-style handwriting |
| AnciDev ([paper](https://aclanthology.org/2025.bhasha-1.8/)) | 3,000 lines from 500 old manuscript pages (Hindi, Sanskrit) | 3,000 lines | check | skip for V1 (historical style) |
| DHCD and numeral sets | isolated characters: 92,000 images, 46 classes (36 letters + 10 digits) | — | — | skip: no word or line context |

## 4. English handwriting (for 1B, 20–25% of the mix)

| Source | Content | Size | Licence | Use |
|---|---|---|---|---|
| **IAM** (FKI, [site](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database)) | scanned forms, 657 writers | 13,353 lines, 115,320 words | non-commercial research, registration | lines (clean scans) |
| **GNHK** (GoodNotes, [repo](https://github.com/GoodNotes/GNHK-dataset), [paper](https://cdn.amazon.science/38/fe/4c3105fb43129bf59cc0aadb5d78/gnhk-a-dataset-for-english-handwriting-in-the-wild.pdf)) | phone-captured notes from many countries | 687 images, 9,363 lines, 39,026 texts, 172,936 characters | **CC BY 4.0** | lines (phone-photo look) |
| IMGUR5K (Meta, [repo](https://github.com/facebookresearch/IMGUR5K-Handwriting-Dataset)) | handwriting in the wild; images fetched from URLs, some may be gone; repo archived | 8,177 images, 230,573 word boxes, 49,317-word lexicon | CC BY-NC 4.0 | optional word-level variety, ≤ 100K |
| HierText (Google, [repo](https://github.com/google-research-datasets/hiertext)) | Open Images photos, printed + handwritten mixed (flag per line) | 11,639 images, ~1.2M words | CC BY-SA 4.0 | optional; mostly scene and printed |

Skip:
- CVL: 311 writers but only a 292-word lexicon.
- Historical sets (Bentham, Washington).
- FUNSD: form layout, which is Stage 2.

The base model already reads printed English well; English printed text enters through the golden
regions in 1C.

## 5. Text and fonts for rendered (synthetic) printed data

- **Text:** more than can ever be rendered.
  - Sangraha verified Hindi (AI4Bharat, [HF](https://huggingface.co/datasets/ai4bharat/sangraha)): about 11–13B tokens ([estimate by an AI4Bharat author](https://anoopkunchukuttan.github.io/files/blogs/indic_pretrain/)).
  - IndicCorp v2 ([paper](https://arxiv.org/abs/2212.05409)): 20.9B tokens across 23 Indic languages and Indian English.
- **Fonts:** open-licence Devanagari families (Noto Sans/Serif Devanagari, Tiro Devanagari Hindi,
  Hind, Mukta, Martel and others). IIIT's synthetic sets used 1,115 Hindi fonts.
- **What to render:**
  - single lines, paragraphs, two-column magazine and newspaper blocks, headlines, simple tables;
  - varied size, weight, spacing and line height;
  - then the scanner and camera effects of §6.
- **Labels:** exact by construction, so the risk is a look that differs from real scans, not label
  noise. Keep real data at ≥ 40% of every printed batch.

## 6. Augmentation

**Is it needed?**
- **1A today:** not yet. 80K unique words, each seen about twice.
- **Needed when:** a real source is repeated more than about twice, or is small:
  - golden regions (~21K train);
  - Mozhi lines (6,525);
  - handwritten lines cut from pages.
- **What it adds:** appearance variety (scanner, camera, ink, paper), so repeats are not identical.
  It **does not add new text**.
- **Code status:** training has no augmentation today. Add one function on the training path only,
  seeded per sample, so 1 and N GPUs still see identical data.

**Rules that keep labels exact:**
- Nothing may change what the text says: no flips, no crops that cut glyphs.
- Rotation: at most ±3° printed, ±5° handwritten.
- Keep matras and the nukta visible: no stroke thinning on crops under about 32 px high.
- Never augment dev or test.

| Group | Transforms (one or two per sample, each with p ≈ 0.3–0.5) |
|---|---|
| Scanner | blur (σ 0–1.2), JPEG quality 30–95, Gaussian noise, contrast and brightness ±20%, binarisation |
| Phone camera | perspective ≤ 5%, shadow or illumination gradient, slight motion blur, downscale to 40–100% then back |
| Geometry | rotation and shear within the limits above, scale, tight vs loose margins |
| Ink and paper | stroke width ±1 px (crops above ~32 px only), paper texture, ruled-line backgrounds |
| Composition | words → lines (same writer or page, real spacing), lines → paragraphs; lines cut from page annotations |

**How often to repeat:**

| Data | Max exposures per sample | Why |
|---|---|---|
| Public real data | 3–4, with augmentation | more repeats give diminishing returns |
| Private golden regions | ≤ 3 | each repeat raises the risk of memorising names; early-stop on dev CER |
| Synthetic | 1 | render new samples instead of repeating |

## 7. How far the data count can go

**Unique, train-usable, human-checked samples:**

| Group | Today | If IIIT-Indic-HW-UC is released (+ IMGUR5K) |
|---|---|---|
| Printed Hindi | 79,762 words + 6,525 lines ≈ 86K | same |
| Handwritten Hindi | 69,853 + 85,585 words + lines from 3,500 pages (**est.** 35–50K) ≈ 190–205K | + 150K words + lines from ~5–7K pages (**est.** 50–70K) ≈ 390–425K |
| English handwritten | 13,353 + 9,363 lines ≈ 23K | + up to 230,573 words |
| Golden regions (private, 1C only) | ~21K | same |
| **Total** | **≈ 0.32M** | **≈ 0.75M** |

**A Stage 1 mix for the new servers** (exposures = samples × repeats; all **est.**):

| Sub-stage | Mix (share of exposures) | Exposures | Steps at 64 |
|---|---|---|---|
| 1A+ printed | Mozhi words 33% (80K × 2) · Mozhi lines 5% (6.5K × 4) · rendered lines/paragraphs 41% (200K × 1) · filtered Synthetic-R words 20% (100K × 1) | ~490K | ~7.6K |
| 1B+ handwritten | Hindi handwriting 65–70% (IIIT-HW 70K × 1.5, ICDAR 2024 words 86K × 1.5 and lines × 2, IIIT-Indic-HW-UC if released) · English 20–25% (IAM × 3, GNHK × 3, IMGUR5K ≤ 100K) · printed replay 10% | ~480K (without UC) – ~790K (with UC) | 7.5–12.3K |
| 1C joint | golden regions 40% (21K × 4) · replay of 1A/1B 60% | ~210K | ~3.3K |
| **Stage 1** | | **~1.2–1.5M** | **~19–23K** |

- **Against the current plan:** it has 200K + 300K + 200K = 0.7M exposures. The mix above is about
  2× that, and the ceiling of about 2.5–3M exposures is about 4×.
- **Compute:**
  - Measured on one L4: 2.2 samples/s for words in the 768 view.
  - Lines cost more decoder tokens. 1C's tiles cost 2–3× the image work.
  - At L4 speed the mix is roughly **200–250 GPU-hours** (**est.**).
  - Measure each new server type with `--profile 20` ([training-throughput.md](training-throughput.md)) and divide by the GPU count.
- **When to stop adding data:** keep doubling a source while that source's dev CER improves by at
  least 10% relative per doubling. Stop when the gain falls below 3–5%.

## 8. What to train at which data size

Parameter counts are exact: the real model structure, counted on the meta device on 2026-11-27.

| Unique real samples | Trainable | Parameters | Notes |
|---|---|---|---|
| ≤ ~100–150K (1A today) | LoRA: DeepEncoder V2 attention r8 + decoder attention r16 | 1,081,344 + 1,966,080 = **3,047,424** | at step 500, train loss ≈ dev loss (0.44): no overfitting, so capacity is enough |
| ~150–500K | raise ranks to encoder r16 / decoder r32, and/or add LoRA on decoder layer-0 dense MLP + shared experts (r16) | 2,162,688 + 3,932,160 + 2,012,160 ≈ **8.1M** | Stage 2 already plans the MLP + shared-expert LoRA |
| ~0.5–2M | add, **one at a time**: LoRA on routed experts (r8 / r16); unfreeze conv downsampler `net_2` + `net_3`; unfreeze the last 2 or 4 DeepEncoder V2 layers | +36,765,696 / +73,531,392; +5,308,416; +29,824,768 / +59,649,536 | unfrozen full weights at lr 1e-5 to 2e-5 (≈10× below LoRA). Experts help vocabulary and language; convs and encoder layers help handwriting strokes |
| > 2M, 80 GB GPUs | full DeepEncoder V2 + decoder LoRA; optionally the last 2 SAM blocks | 358,256,512 (+14,195,456) | the encoder side of the OCR-2 authors' own recipe |
| ≫ 2M, 4–8 × 80 GB, sharded | whole model | 3,389,119,360 | not for V1: risk of forgetting English and layout, and it breaks the Stage 3 adapter merge |

- **Memory:** a fully trained weight needs about 16 bytes (bf16 weight + fp32 master copy + two
  Adam states). The full encoder needs about 5.7 GB of state, the whole model about 54 GB before
  activations. LoRA states are under 1.2 GB even with routed experts.
- **When to move up a step, from the dev curves:**
  - **Underfitting** (train ≈ dev loss, dev CER flat for two evaluations): add capacity.
  - **Overfitting** (dev loss rises while train falls): add data or augmentation, not capacity.
  - **Handwriting stalls but printed is fine:** the vision side (convs, last encoder layers).
  - **Glyphs right but words wrong:** the decoder side (expert LoRA).
- **How to run them:** each change is one config edit, measured on the same dev suite
  ([stage 1 §7](stages/stage-1-script-adaptation.md#7-follow-up-experiments-only-after-the-first-baseline)).

## 9. Before training on any of it

- **Dedupe across sources by image hash:**
  - IHTR-2023 Devanagari = IIIT-INDIC-HW-WORDS;
  - IHDR 2025 and IIIT-Indic-HW-UC come from the same collection effort;
  - ICDAR 2024 words are likely cropped from its pages.
- **Lines and paragraphs cut from a page inherit that page's split.** Mozhi lines follow the Mozhi
  word splits.
- **Record provenance:** the URL, licence and SHA-256 of every archive at download (plan rule:
  official publishers only).
- **Licences:** IAM, IMGUR5K and the competition sets are research or non-commercial. That is fine
  for this research/internal project; review it before any commercial use.
- **Golden data:** golden data and every checkpoint trained on it (1C onwards) stay on team servers.

## 10. Still to verify

- Mozhi lines: the download link and terms (the CVIT host did not resolve from here).
- IIIT-Indic-HW-UC: whether and where it is released.
- IHDR 2025: the Hindi counts and the working Hindi download paths (the paths tried returned 404).
- The licence terms of the ICDAR 2024 and 2025 data.
- Who made the Hindi-English line OCR set, from which publications, under what licence.
- IIIT-Indic-Form-Test: its size and terms.
