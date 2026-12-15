# tracking/

Logs training and evaluation to **Weights & Biases** and/or **MLflow**. Nothing is logged until keys are set.

```bash
cp .env.example .env     # then fill in the keys; .env is git-ignored
```

Training and evaluation read `.env` at start. A variable already set in the shell wins.

| Tracker | On when | Where runs go |
|---|---|---|
| W&B | `WANDB_API_KEY` is set | project `WANDB_PROJECT`, team `WANDB_ENTITY` |
| MLflow | `MLFLOW_TRACKING_URI` is set | experiment `MLFLOW_EXPERIMENT_NAME` (login: `MLFLOW_TRACKING_USERNAME` / `PASSWORD`, or `MLFLOW_TRACKING_TOKEN`) |

## What is logged

| Run | Name | Content |
|---|---|---|
| Training | the config's `name`, e.g. `stage1a_printed` | loss, learning rate, grad norm, dev loss (every `logging_steps` / `eval_steps`), training arguments. Each saved checkpoint is uploaded if `WANDB_LOG_MODEL=checkpoint` / `HF_MLFLOW_LOG_ARTIFACTS=TRUE` |
| Evaluation | `eval <config> <split> <checkpoint>`, one per `--checkpoint` | every score group (e.g. `source.mozhi_hi/cer`, `script.handwritten/lang.hi/cer`), gate results (`gate/...` = 1 pass / 0 fail, `gates_failed`), params (checkpoint, model path, before/after), `report_<split>.json` |

**Linking runs:**
- **W&B:** runs of one config share a group, with job type `train` or `eval`.
- **MLflow:** runs carry the tags `config`, `stage` and `kind` (`train` / `eval`). Filter in the UI with, for example, `tags.stage = "1A"`.

**Not logged:**
- Predictions and `report_<split>.md`, because they quote private text.
- `--smoke` and `--profile` runs.
- `merged/` models (6.7 GB each).

**Privacy:** checkpoints from Stage 1C on are trained on golden data (personal information). Upload them only to a server your team controls, or set the two upload variables to `false` / `FALSE`.

## Shared MLflow server for the team (GPU server, port 9898)

The team opens it in a browser and logs in, with no SSH tunnel. Run these on the GPU server, inside the repo's venv: `requirements.txt` installs MLflow 3.x, server included.

**1. Login config, once.** Copy MLflow's default and change two lines:

```bash
source ~/ocrTraining/.venv/bin/activate
mkdir -p ~/mlflow
cp "$(python -c 'import mlflow.server.auth as a, pathlib; print(pathlib.Path(a.__file__).parent / "basic_auth.ini")')" ~/mlflow/auth.ini
chmod 600 ~/mlflow/auth.ini
nano ~/mlflow/auth.ini
#   admin_password = <strong password>                            (uncomment: MLflow 3 has no default and won't start without one)
#   database_uri   = sqlite:////home/<you>/mlflow/basic_auth.db   (absolute path: 4 slashes)
```

**2. Start the server** in tmux so it survives logout:

```bash
tmux new -s mlflow
source ~/ocrTraining/.venv/bin/activate
MLFLOW_AUTH_CONFIG_PATH=$HOME/mlflow/auth.ini mlflow server --app-name basic-auth \
    --host 0.0.0.0 --port 9898 \
    --backend-store-uri sqlite:///$HOME/mlflow/mlflow.db \
    --artifacts-destination $HOME/mlflow/artifacts
```

**3. Create users, once.** Make `trainer` for training and eval jobs, and one login per teammate:

```bash
MLFLOW_TRACKING_USERNAME=admin MLFLOW_TRACKING_PASSWORD='<admin password>' python - <<'EOF'
from mlflow.server import get_app_client
users = get_app_client("basic-auth", tracking_uri="http://127.0.0.1:9898")
users.create_user(username="trainer", password="<password>")
users.create_user(username="<teammate>", password="<password>")
EOF
```

New users can read every experiment (`default_permission = READ`): teammates can view runs but not delete them. `trainer` owns the experiments it creates.

**4. The GPU server's `.env`:**

```
MLFLOW_TRACKING_URI=http://127.0.0.1:9898
MLFLOW_TRACKING_USERNAME=trainer
MLFLOW_TRACKING_PASSWORD=<password>
MLFLOW_EXPERIMENT_NAME=hindi-doc-ocr
```

**5. Team access:** open `http://<server-ip>:9898` and log in.
- **By IP on the LAN:** works as is. MLflow 3 accepts private IPs (10.\*, 192.168.\*, 172.16–31.\*) and localhost.
- **By a hostname:** add `--allowed-hosts "<hostname>:9898,<server-ip>:9898"` to the server command.
- **Checkpoints:** the training run lists them under **Logged models** (`checkpoint-1000`, …), not under Artifacts.

If the page doesn't load, the server firewall is blocking the port. Open it for the team's network only, for example `sudo ufw allow from <team subnet> to any port 9898 proto tcp`, or ask the server admin.

**Security:**
- Anyone who can reach port 9898 sees the login page, so keep the port on the internal network or VPN.
- Plain HTTP sends passwords and data unencrypted. For access from outside, put HTTPS (e.g. nginx) in front.
- Every logged-in user can download uploaded checkpoints, including Stage 1C+ models trained on golden data.

## Every checkpoint in one local dashboard

`configs/checkpoints.toml` lists the training runs (checkpoint folder glob, stage, machine, notes). `tracking.catalog` turns it into the MLflow experiment `checkpoints`:

- **One parent run per training run:** the whole training curve (`train/loss`, `train/learning_rate`, `train/grad_norm`, `dev/loss`), plus every eval score as a series over checkpoint steps (step 0 = that eval's start model), and a note with a checkpoint table.
- **One child run per checkpoint:** a note (what it is, its folder, whether it can resume, its eval table, which data it trained and was scored on), the training numbers at that step, and every score of every `report_<split>.json` that evaluated it.
- **One logged model per checkpoint** (and one for the untrained base): the experiment's **Models** tab, one row per checkpoint. Columns are `train/loss`, `dev/loss`, and per eval set `<eval>/<split>/cer`, `wer`, `exact_match`, `one_minus_ned`, `n`. Per-language and per-source scores (`<eval>/<split>/lang.bn/cer`, …) are on the child run.
- **Datasets** (the runs' Dataset column): the training mix, read from the run's `config` at its `commit` (`git show`) plus `data_overrides`, with samples, global batch and every source's share; and every eval set with its split, items and items per source.

Reports are found through each eval config's `[eval].report_dir`. Re-run after every new eval or checkpoint: it replaces the experiment's runs and models. Weights are never uploaded.

```bash
# repo root; the server keeps running until closed (no login: 127.0.0.1 only)
mlflow server --host 127.0.0.1 --port 9898 --backend-store-uri sqlite:///mlflow.db --artifacts-destination mlartifacts
python -m tracking.catalog --config configs/checkpoints.toml
```

Open http://127.0.0.1:9898 → experiment `checkpoints`. Filter with, for example, `tags.stage = "1M"` or `tags.evaluated = "true"`.

**Shortlist:** `python -m tracking.catalog --config configs/checkpoints.toml --top 5` writes the experiment `checkpoints-top5`. Parent runs are the same; child runs and models only for each run's 5 best checkpoints: highest 1-NED on the run's `rank_by` eval, then lowest dev loss. Each child carries a `rank` tag. The `checkpoints` experiment is untouched.

## Evaluate the top five adapters per W&B run

Use an authorized GPU server for the private data. From the repository root, copy the
entire local `dataEngine/data/test_data/src_golden/` tree and its sibling
`id_overrides.toml` to those same paths on the server. Keep both out of Git.
The optional server archive contains the runtime and configs only.

On Linux with Python 3.12 and a CUDA 11.8 compatible GPU, run from the unpacked root

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pyarrow
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
wandb login
python -m scripts.evaluate_wandb_latest --entity New_103 --plan
```

On AMD use matching ROCm torch 2.6.0 and torchvision 0.21.0 builds before installing
`pip install -e '.[train]' pyarrow`. Eager attention needs no flash-attn build.

Check `outputs/eval/hi_en_4x500.plan.json`. The plan reads W&B manifests and
trainer states across all accessible projects in the entity, regardless of WANDB_PROJECT.
Use repeated `--project NAME` or `--run entity/project/id` to restrict the scan.
The script skips eval jobs and lists runs with no compatible root-level PEFT adapters.
Only artifacts actually uploaded to W&B can be recovered. Duplicate final weights and
duplicate steps count once per run. Runs with fewer than five checkpoints contribute all.

Ranking follows the local checkpoint catalog. The committed digest index matches 38
adapters to their existing dev 1-NED scores. Refresh with `python -m tracking.shortlist`
only on the PC with the reports and weights. Higher scored adapters come first, then
lower dev loss measured at the saved step. Unscored slots use newest steps first and
carry `selection=unscored`. The new test sets never determine selection.

```bash
mkdir -p outputs/eval
nohup python -u -m scripts.evaluate_wandb_latest --entity New_103 --top 5 \
  --test-size 500 --nproc 1 > outputs/eval/top5.log 2>&1 &
tail -f outputs/eval/top5.log
```

The runner reconstructs missing merged bases when it finds the exact parent adapter
digests in the scan. Otherwise copy the required merged folders from this PC.

| PC folder | Server folder |
|---|---|
| `outputs/runs/stage1a_printed/checkpoint-2500/merged` | `outputs/runs/stage1a_printed/checkpoint-2500/merged` |
| `ckpt_mi300x/stage1b_checkpoint-2000_merged` | `outputs/runs/stage1b_handwritten/checkpoint-2000/merged` |

Every adapter and all four baselines (DeepSeek-OCR and Unlimited-OCR, versions 1 and 2)
use the same seeded sample. `--test-size 500` selects **500 per category**, 2,000 public
files in total. The golden test follows separately with 538 regions on the current 49 pages.

| Category | Sample |
|---|---|
| Hindi handwritten | 250 IIIT words and 250 ICDAR synthetic lines |
| Hindi printed | 500 Mozhi words |
| English handwritten | 250 ICDAR words and 250 IAM lines |
| English printed | 500 synthetic lines rendered from distinct IAM test transcripts outside the selected IAM handwriting sample |

The public score groups include `script=printed|lang=en` and the corresponding groups
for each writing type and language. The JSON records source counts and image digests.
Rendering uses installed fonts or Pillow's built-in font. Keep the font environment
unchanged across retries. Golden regions have language labels and unknown writing type.

On a server with the five public sources and golden regions already converted, run
`python -m scripts.evaluate_wandb_latest --check-data` to verify counts without W&B
or model inference. Then add `--skip-data-prep` to the evaluation command above.
Printed English is generated even with that flag. Use `--no-baselines` to omit all four
references. Increase `--nproc` for multiple GPUs.

Rerun the same command to resume after a failure. Use another `--output` for a new
selection or dataset. Scores are saved atomically after each model and suite.
Check `complete`, `errors` and `skipped` in the bundle. Raw samples and predictions under
`outputs/wandb_checkpoints` are private and stay on the server.

### Import on this PC

Copy only `outputs/eval/hi_en_4x500.json` back. With the local MLflow server
running on port 9898, use the project environment and run

```powershell
.\.venv\Scripts\python.exe -m tracking.import_bundle outputs/eval/hi_en_4x500.json --tracking-uri http://127.0.0.1:9898
```

The importer creates one run and Models entry per result in `wandb-top5-eval`.
It logs both suites, all metric groups and a score JSON artifact. Repeating an identical
import skips finished results. The existing catalog is untouched. Incomplete bundles
require explicit `--partial` and yield separate entries when full results arrive.

### Local catalog columns

- **`[columns]`** in `configs/checkpoints.toml` puts reports of one test set under one column (e.g. the golden evals of every start model → `golden_1024/test`); otherwise each eval config is its own, mostly empty, column.
- **`top_metrics`** lists the only Models-tab columns of the shortlist (golden CER / WER / 1-NED / exact, public dev CER per source, printed-English CER). All other scores stay on each checkpoint's run.
- **Reference models** (DeepSeek-OCR v1, Unlimited-OCR 1 and 2) are rows like the base model, scored by `outputs/eval/ref_*.toml` through their own `infer` (`models/deepseek_ocr/reference.py`).

Code: `__init__.py` (`load_env`, `enabled`, `log_eval`), `catalog.py`. Tests: `tests/test_tracking.py`.
