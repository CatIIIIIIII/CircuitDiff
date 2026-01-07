#!/bin/bash
# Training script for query-based fine-tuning on pre-trained conditional model

# Usage:
#   bash scripts/train_query_finetune.sh [CHECKPOINT_PATH]
#
# Example:
#   bash scripts/train_query_finetune.sh checkpoints/pretrained_model.ckpt

set -e

# Default values
CHECKPOINT_PATH="${1:-none}"
EXPERIMENT="slack_query_finetune"

echo "=========================================="
echo "Query-Based Fine-Tuning Training"
echo "=========================================="
echo "Experiment: $EXPERIMENT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo ""

# Build the command
CMD="python sparse_diffusion/main_query_finetune.py"

# Add experiment config
CMD="$CMD experiment=$EXPERIMENT"

# Add checkpoint path if provided
if [ "$CHECKPOINT_PATH" != "none" ]; then
    CMD="$CMD model.backbone.checkpoint=$CHECKPOINT_PATH"
    echo "Using pre-trained checkpoint: $CHECKPOINT_PATH"
else
    echo "Warning: No checkpoint provided! Training from scratch (not recommended)"
    echo "Usage: bash scripts/train_query_finetune.sh [CHECKPOINT_PATH]"
    echo ""
fi

# Run the command
echo "Running command:"
echo "$CMD"
echo ""

$CMD

echo ""
echo "=========================================="
echo "Training complete!"
echo "=========================================="

