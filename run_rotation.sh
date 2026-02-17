#!/bin/bash

# --- Usage Check ---
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <rotation_config.json> [--wallpaper]"
    exit 1
fi

CONFIG=$1
WALLPAPER_FLAG=""

# Check for --wallpaper flag
shift
while [ "$#" -gt 0 ]; do
    case "$1" in
        --wallpaper) WALLPAPER_FLAG="--wallpaper" ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
    shift
done

# 1. Run Generation
echo ">>> Step 1: Generating Rotation Data..."
OUTPUT_LOG=$(./generate_rotation_data.sh "$CONFIG" | tee /dev/tty)

# Extract the last line which contains the full path
ROTATION_DIR=$(echo "$OUTPUT_LOG" | tail -n 1)

# Specific check to ensure simulation finished
CHECK_FLAG=$(echo "$OUTPUT_LOG" | grep "DATA_GENERATION_COMPLETE")

if [ -z "$CHECK_FLAG" ]; then
    echo "Error: Data generation failed or did not complete."
    exit 1
fi

echo ""
echo ">>> Step 2: Rendering Video..."
./render_rotation_video.sh "$ROTATION_DIR" $WALLPAPER_FLAG

echo ""
echo ">>> All steps finished successfully."
