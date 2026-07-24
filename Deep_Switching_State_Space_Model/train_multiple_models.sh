#!/usr/bin/env bash
# Train multiple DS3M models with same data, different seeds
#
# Usage:
#   ./train_multiple_models.sh Toy 10        # Train 10 models for Toy dataset
#   ./train_multiple_models.sh Toy 10 100 data/Toy_exp2_V1_0.5_V2_1.0  # Custom data directory
#   ./train_multiple_models.sh Unemployment 5  # Train 5 models for Unemployment dataset

set -euo pipefail

PROBLEM="${1:-Toy}"
N_MODELS="${2:-10}"
SEED_BASE="${3:-100}"
DATA_DIR="${4:-}"  # Optional custom data directory

echo "============================================================"
echo "Training $N_MODELS models for $PROBLEM dataset"
echo "Base seed: $SEED_BASE"
if [ -n "$DATA_DIR" ]; then
    echo "Custom data directory: $DATA_DIR"
    DATASET_ID="$(basename "$DATA_DIR")"
else
    DATASET_ID="$PROBLEM"
fi
echo "Dataset ID: $DATASET_ID"
echo "============================================================"
echo

CHECKPOINT_DIR="results/checkpoints/${DATASET_ID}"
mkdir -p "$CHECKPOINT_DIR"

for i in $(seq 0 $((N_MODELS - 1))); do
    MODEL_SEED=$((SEED_BASE + i))

    echo
    echo "------------------------------------------------------------"
    echo "Training Model $((i + 1))/$N_MODELS (seed=$MODEL_SEED)"
    echo "------------------------------------------------------------"

    # Train model with specific seed
    if [ -n "$DATA_DIR" ]; then
        python main.py \
            -p "$PROBLEM" \
            --train \
            --seed "$MODEL_SEED" \
            --data-dir "$DATA_DIR"
    else
        python main.py \
            -p "$PROBLEM" \
            --train \
            --seed "$MODEL_SEED"
    fi

    # Rename checkpoint
    if [ -f "$CHECKPOINT_DIR/best.tar" ]; then
        mv "$CHECKPOINT_DIR/best.tar" "$CHECKPOINT_DIR/best_model${i}.tar"
        echo "✓ Saved to $CHECKPOINT_DIR/best_model${i}.tar"
    else
        echo "✗ Warning: best.tar not found!"
    fi
done

echo
echo "============================================================"
echo "✓ All $N_MODELS models trained successfully!"
echo "✓ Saved in: $CHECKPOINT_DIR/best_model*.tar"
echo "============================================================"

# Create symlink for default single model (best.tar -> best_model0.tar)
if [ -f "$CHECKPOINT_DIR/best_model0.tar" ]; then
    ln -sf best_model0.tar "$CHECKPOINT_DIR/best.tar"
    echo "✓ Created symlink: best.tar -> best_model0.tar"
fi

echo
echo "Next step: Run test_agaci.py with --n-models $N_MODELS"
if [ -n "$DATA_DIR" ]; then
    echo "  python experiments/test_agaci.py --problem $PROBLEM --n-models $N_MODELS --data-dir $DATA_DIR"
else
    echo "  python experiments/test_agaci.py --problem $PROBLEM --n-models $N_MODELS"
fi
