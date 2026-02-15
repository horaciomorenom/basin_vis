#!/bin/bash

# --- Usage Check ---
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <sweep_directory>"
    echo "Example: $0 sweep_10_20_20231027_120000"
    exit 1
fi

SWEEP_DIR_PATH=$1

# Remove trailing slash if user added one
SWEEP_DIR_PATH=${SWEEP_DIR_PATH%/}

# Check if directory exists
if [ ! -d "$SWEEP_DIR_PATH" ]; then
    echo "Error: Directory '$SWEEP_DIR_PATH' does not find."
    exit 1
fi

# Check for the config file inside the directory
CONFIG_FILE="$SWEEP_DIR_PATH/sweep_config.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Could not find sweep_config.json inside target directory."
    echo "       Did you generate this data with the new generate_data.sh?"
    exit 1
fi

# --- Parse Config ---
get_json_val() {
    python3 -c "import json; print(json.load(open('$1'))['$2'])"
}

FPS=$(get_json_val "$CONFIG_FILE" "framerate")
RHO_START=$(get_json_val "$CONFIG_FILE" "rho_start")
RHO_END=$(get_json_val "$CONFIG_FILE" "rho_end")
DATA_DUMP_DIR="frame_data"

echo "========================================"
echo "Rendering Video from: $SWEEP_DIR_PATH"
echo "FPS: $FPS"
echo "========================================"

# --- Generate Video ---
# We run this from the current directory, pointing into the sweep dir
python3 "generate_video.py" \
    --data-dir "$SWEEP_DIR_PATH/$DATA_DUMP_DIR" \
    --output "$SWEEP_DIR_PATH/sweep_rho_${RHO_START}_to_${RHO_END}.mp4" \
    --fps "$FPS"

echo "========================================"
echo "Render Complete!"
echo "Video saved: $SWEEP_DIR_PATH/sweep_rho_${RHO_START}_to_${RHO_END}.mp4"
echo "========================================"