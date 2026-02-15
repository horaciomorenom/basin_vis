#!/bin/bash

# --- Usage Check ---
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <sweep_config.json>"
    exit 1
fi

CONFIG=$1

# 1. Run Generation
# We capture the output to find the directory name.
# We map stderr to stdout so we see progress, but we need to filter for the path.
echo ">>> Step 1: Generating Data..."
OUTPUT_LOG=$(./generate_data.sh "$CONFIG" | tee /dev/tty)

# Extract the last line which contains the full path
SWEEP_DIR=$(echo "$OUTPUT_LOG" | tail -n 1)

# specific check to ensure simulation finished
CHECK_FLAG=$(echo "$OUTPUT_LOG" | grep "DATA_GENERATION_COMPLETE")

if [ -z "$CHECK_FLAG" ]; then
    echo "Error: Data generation failed or did not complete."
    exit 1
fi

echo ""
echo ">>> Step 2: Rendering Video..."
./render_video.sh "$SWEEP_DIR"

echo ""
echo ">>> All steps finished successfully."