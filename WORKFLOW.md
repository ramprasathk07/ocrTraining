# Training and release workflow

Start with the Stage 1A pilot notes (`data_src/STAGE_1A.md`, local and git-ignored) for data preparation, smoke, matched training runs and evaluation. Access decisions are in `data_src/by_stage/README.md`. The original inventory and all its columns are preserved. A source listing alone gives no assurance about label quality, payload availability or usage rights.

## Prepare a change

Keep main green. Use short-lived feat/, fix/ or exp/ branches, merge after review and delete merged branches. Check Git status before training. Commit intended configs, code and prompt changes first. Keep private data, credentials, checkpoints and reports outside Git. Full runs reject dirty or unknown Git state unless explicitly given --allow-dirty. Smoke and profile are exempt.

Install the training environment from requirements.txt on a GPU machine. Use Python 3.12 and the CPU dependencies in .github/workflows/ci.yml for local CI. Tests import PyTorch and Transformers. The pages extra adds PyArrow.

```bash
ruff check .
ruff format --check .
python -m pytest -q
python -m training.stages
python -m training.validate_configs
python -m scripts.ci_guard
python -m training.inventory --config configs/stage1/1a_printed.toml --override configs/hardware/l4_24gb.toml
```

The optional pre-commit hooks use the current environment. The privacy check examines the Git index. In GitHub Actions, open CI and select the failed matrix job for logs. Pushes to main and pull requests run the CPU checks. The manual GPU workflow requires a private repository, protected main, an isolated GPU runner, a reviewed gpu environment and GPU_CI_ENABLED=true. Keep the runner separate from public PRs. It exports aggregate smoke or gate results only.

## Run and compare

Set OCR_DATA_ROOT to an absolute local or mounted directory for data and outputs. Supply --override repeatedly, in order. Tables merge, arrays replace. Give every run a unique --run-id. To resume, use the same command and --resume. Inspect run_manifest.json and lineage.json for Git commit, resolved configuration hash, dataset fingerprint, parent revision or weight hash and adapter checksum. Prompt versions live under report/prompts/. For a new parent checkpoint, override model.name_or_path explicitly in the next recipe.

Use dev_fast_v1 for public regression checks and dev_stage1_gate_v1 for the larger check. Pass a baseline checkpoint first. The Stage 1A page experiment has its own matched eval in the overlay. Keep legacy test shortlists for milestones only. For the release suite use configs/eval/suites/test_locked_v1.toml with --split test --allow-test-split --bootstrap 1000. Increment suite versions when changing cohorts. Exit code 3 with --fail-on-gate covers failed or incomplete checks; exit code 2 is a usage error. Bootstrap intervals use writer groups where available and individual items otherwise.

## Track and release

Configure WANDB_API_KEY and MLFLOW_TRACKING_URI through the environment or ignored .env. Leave model uploads off when using W&B for metrics only. Keep the existing MLflow URI for compatibility. Store weights on persistent disk. Use an explicit tracking URI shared with the registry client. The catalog command rebuilds its configured experiment. Promotion points to a verified directory that must remain accessible.

```bash
python -m tracking.catalog --config configs/checkpoints.toml
python -m tracking.promote --checkpoint outputs/runs/pages_pilot/adapter --model-name hindidoc-ocr --alias candidate --report report/stage1a_nayana_pilot/report_dev.json
python -m scripts.publish_hf --config configs/releases/hindi_stage1a.toml --dry-run
```

The last command validates the **historical word-only release**. A registry alias does not grant distribution rights. Review the model card, attribution, privacy and license before any upload. Restricted Nayana derivatives need a separately reviewed noncommercial release. Keep golden-trained weights private. The release tool stages only the configured files and contacts the Hub only without --dry-run.

Tag reviewed code with the pyproject version, for example v0.2.0. For model/config tags use model/hindi_stage1a-v1 or model/indic_stage1m-v1. Release checks rerun CI and check the version or matching release file. Local aliases such as candidate, stage1-best and release can move without changing the tags.
