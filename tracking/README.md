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

## Export a W&B run's five newest checkpoints for MLflow import

On the GPU server, with the training run's W&B artifacts available and evaluation data converted:

```bash
python scripts/evaluate_wandb_latest.py \
    --eval-config configs/stage1/1m_multilingual.toml \
    --split test --latest 5 --nproc 1 \
    --output outputs/eval/mlflow_import_bundle.json
```

Without `--run`, it finds the newest W&B `train` run in `WANDB_PROJECT` (defaults to `hindi-doc-ocr`) and `WANDB_ENTITY`, then uses the newest five model artifacts from that run. It skips newer training runs if they have no model artifacts. Pass `--run entity/project/run-id` to select a run explicitly. The script downloads and converts public evaluation datasets referenced by the chosen eval config, evaluates the checkpoints, then evaluates DeepSeek-OCR, DeepSeek-OCR-2, Unlimited-OCR and Unlimited-OCR-2 with the existing golden test configs. The 49 golden pages are private/manual data: place them under `dataEngine/data/test_data/src_golden` before running; the script validates and converts them. It writes score reports into `outputs/eval/mlflow_import_bundle.json`; prediction files remain on the server. It does not log to W&B or MLflow. Per-checkpoint W&B artifacts require `WANDB_LOG_MODEL=checkpoint` on the training run. Copy the JSON bundle back to the repo when complete. Use `--skip-baselines` to omit the four reference models, or repeat `--baseline-config NAME=PATH` to override a baseline config.

- **`[columns]`** in `configs/checkpoints.toml` puts reports of one test set under one column (e.g. the golden evals of every start model → `golden_1024/test`); otherwise each eval config is its own, mostly empty, column.
- **`top_metrics`** lists the only Models-tab columns of the shortlist (golden CER / WER / 1-NED / exact, public dev CER per source, printed-English CER). All other scores stay on each checkpoint's run.
- **Reference models** (DeepSeek-OCR v1, Unlimited-OCR 1 and 2) are rows like the base model, scored by `outputs/eval/ref_*.toml` through their own `infer` (`models/deepseek_ocr/reference.py`).

Code: `__init__.py` (`load_env`, `enabled`, `log_eval`), `catalog.py`. Tests: `tests/test_tracking.py`.
