#!/usr/bin/env bash
# Copy a trained best.pt to models/<branch-name>.pt (git-ignored) and,
# optionally, upload it as a GitHub Release asset.
#
# Usage: ./scripts/save_model.sh [path/to/best.pt] [--release <tag>]
#
# Weights are never committed to git. If no path is given, the script searches:
#   - runs/train/weights/best.pt
#   - runs/detect/train/weights/best.pt
#   - the first best.pt found under runs/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
MODELS_DIR="$REPO_ROOT/models"

BEST_PT=""
RELEASE_TAG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --release) RELEASE_TAG="${2:?--release needs a tag, e.g. v6.0.0}"; shift 2 ;;
        *) BEST_PT="$1"; shift ;;
    esac
done

# Current git branch name, sanitized for a filename (train/v6-yolo11s -> train-v6-yolo11s)
BRANCH_NAME=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD | tr '/.' '-_')
if [[ -z "$BRANCH_NAME" ]]; then
    echo "Error: Could not determine git branch name"
    exit 1
fi

if [[ -z "$BEST_PT" ]]; then
    for path in "$REPO_ROOT/runs/train/weights/best.pt" \
                "$REPO_ROOT/runs/detect/train/weights/best.pt"; do
        if [[ -f "$path" ]]; then BEST_PT="$path"; break; fi
    done
    if [[ -z "$BEST_PT" ]]; then
        BEST_PT=$(find "$REPO_ROOT/runs" -name "best.pt" -type f 2>/dev/null | head -1 || true)
    fi
fi

if [[ -z "$BEST_PT" || ! -f "$BEST_PT" ]]; then
    echo "Error: Could not find best.pt"
    echo "Usage: $0 [path/to/best.pt] [--release <tag>]"
    exit 1
fi

mkdir -p "$MODELS_DIR"
OUTPUT_FILE="$MODELS_DIR/${BRANCH_NAME}.pt"
cp "$BEST_PT" "$OUTPUT_FILE"

echo "Saved model weights (git-ignored):"
echo "  Source: $BEST_PT"
echo "  Output: $OUTPUT_FILE"

if [[ -n "$RELEASE_TAG" ]]; then
    echo "Uploading to GitHub Release $RELEASE_TAG ..."
    gh release upload "$RELEASE_TAG" "$OUTPUT_FILE" --clobber
else
    echo ""
    echo "To publish, attach it to a GitHub Release (weights are never committed):"
    echo "  gh release upload <tag> $OUTPUT_FILE"
fi
