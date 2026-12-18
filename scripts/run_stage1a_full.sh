#!/usr/bin/env bash
# Final Stage 1A on one A100 40GB: every good-quality printed Hindi + English source
# (configs/experiments/1a_full.toml): data -> samples -> smoke -> train -> eval.
#
# Needs: Linux checkout of branch stage1a with a clean Git tree; training env with
# `pip install -e '.[pages]'` and flash-attn; .env with W&B/MLflow keys; ~100 GB free under
# OCR_DATA_ROOT (Nayana Hindi 82 shards = 37.6 GB + extracted pages, English 20 shards, Line OCR 4.6 GB).
#
#   tmux new -s stage1a
#   bash scripts/run_stage1a_full.sh                # every step
#   bash scripts/run_stage1a_full.sh train evaluate # only these steps (train resumes if a run exists)
#
# Review outputs/stage1a_full/samples/index.html before the train step starts.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export WANDB_PROJECT="${WANDB_PROJECT:-hindi-doc-ocr-stage1a-final}"  # wins over .env
R=configs/stage1/1a_printed.toml
HW=configs/hardware/a100_40gb.toml
MIX=configs/experiments/1a_full.toml
RUN=stage1a_full_a100
OUT=outputs/stage1a_full
mkdir -p "$OUT"

data() {
    python -m dataEngine --config configs/data/training_data.toml download --source mozhi_hi
    python -m dataEngine --config configs/data/training_data.toml --workers 8 crops --source mozhi_hi
    for lang in hi en; do
        python -m dataEngine --config "configs/data/nayana_${lang}_full.toml" download --source "nayana_${lang}"
        python -m dataEngine --config "configs/data/nayana_${lang}_full.toml" crops --source "nayana_${lang}"
        python -m scripts.check_nayana --config "configs/data/nayana_${lang}_full.toml"
    done
    python -m dataEngine --config configs/data/line_ocr_v4.toml download --source line_ocr_v4
    for kind in real synth; do
        python -m dataEngine --config configs/data/line_ocr_v4.toml crops --source "line_ocr_${kind}"
    done
    python -m scripts.export_samples --config "$R" --override "$MIX" --out "$OUT/samples"
}

smoke() {
    python -c "import flash_attn, torch; assert torch.cuda.device_count() == 1, 'select one GPU'"
    python -m training --config "$R" --override "$HW" --override "$MIX" --smoke
}

train() {
    local resume=() dir
    dir=$(python -c "import tracking; tracking.load_env(); from dataEngine.storage import storage_path; print(storage_path('outputs/runs/$RUN').as_posix())")
    [[ -f "$dir/run_manifest.json" ]] && resume=(--resume)
    python -m training --config "$R" --override "$HW" --override "$MIX" --run-id "$RUN" "${resume[@]}"
}

evaluate() {
    python -m evaluation --config "$R" --override "$HW" --override "$MIX" \
        --checkpoint start --checkpoint "outputs/runs/$RUN/adapter" --bootstrap 1000 --fail-on-gate
}

for step in "${@:-data smoke train evaluate}"; do
    for s in $step; do
        echo "$(date -Is) start $s"
        "$s" 2>&1 | tee "$OUT/$s.log"
        echo "$(date -Is) done $s"
    done
done
