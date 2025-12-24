#!/usr/bin/env bash
# Save best.pt as <branch-name>.pt in the models/ directory
# Usage: ./scripts/save_model.sh [path/to/best.pt]
#
# If no path provided, searches common locations:
#   - runs/train/weights/best.pt
#   - runs/detect/train/weights/best.pt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
MODELS_DIR="$REPO_ROOT/models"

# Get current git branch name (sanitized for filename)
BRANCH_NAME=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD | tr '/.' '-_')

if [[ -z "$BRANCH_NAME" ]]; then
    echo "Error: Could not determine git branch name"
    exit 1
fi

# Find best.pt
if [[ $# -ge 1 ]]; then
    BEST_PT="$1"
else
    # Search common locations
    SEARCH_PATHS=(
        "$REPO_ROOT/runs/train/weights/best.pt"
        "$REPO_ROOT/runs/detect/train/weights/best.pt"
    )

    BEST_PT=""
    for path in "${SEARCH_PATHS[@]}"; do
        if [[ -f "$path" ]]; then
            BEST_PT="$path"
            break
        fi
    done

    # Also check for most recent run directory
    if [[ -z "$BEST_PT" ]]; then
        LATEST=$(find "$REPO_ROOT/runs" -name "best.pt" -type f 2>/dev/null | head -1)
        if [[ -n "$LATEST" ]]; then
            BEST_PT="$LATEST"
        fi
    fi
fi

if [[ -z "$BEST_PT" || ! -f "$BEST_PT" ]]; then
    echo "Error: Could not find best.pt"
    echo "Usage: $0 [path/to/best.pt]"
    exit 1
fi

# Create models directory if needed
mkdir -p "$MODELS_DIR"

# Copy to models/<branch-name>.pt
OUTPUT_FILE="$MODELS_DIR/${BRANCH_NAME}.pt"
cp "$BEST_PT" "$OUTPUT_FILE"

echo "Saved model weights:"
echo "  Source: $BEST_PT"
echo "  Output: $OUTPUT_FILE"
echo ""
echo "To commit and push:"
echo "  git add models/${BRANCH_NAME}.pt"
echo "  git commit -m 'Add trained model for ${BRANCH_NAME}'"
echo "  git push"
