#!/bin/bash

# --- Usage Check ---
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <rotation_directory> [--wallpaper]"
    echo "Example: $0 rotation_z_20240115_120000"
    exit 1
fi

ROTATION_DIR_PATH=$1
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

# Remove trailing slash if user added one
ROTATION_DIR_PATH=${ROTATION_DIR_PATH%/}

# Check if directory exists
if [ ! -d "$ROTATION_DIR_PATH" ]; then
    echo "Error: Directory '$ROTATION_DIR_PATH' not found."
    exit 1
fi

# Check for the config file inside the directory
CONFIG_FILE="$ROTATION_DIR_PATH/rotation_config.json"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Could not find rotation_config.json inside target directory."
    echo "       Did you generate this data with generate_rotation_data.sh?"
    exit 1
fi

# --- Parse Config ---
get_json_val() {
    python3 -c "import json; print(json.load(open('$1'))['$2'])"
}

FPS=$(get_json_val "$CONFIG_FILE" "framerate")
ROTATION_AXIS=$(get_json_val "$CONFIG_FILE" "rotation_axis")
ANGLE_START=$(get_json_val "$CONFIG_FILE" "angle_start")
ANGLE_END=$(get_json_val "$CONFIG_FILE" "angle_end")
DATA_DUMP_DIR="frame_data"

echo "========================================"
echo "Rendering Rotation Video from: $ROTATION_DIR_PATH"
echo "Axis: $ROTATION_AXIS, Angle: $ANGLE_START -> $ANGLE_END"
echo "FPS: $FPS"
if [ -n "$WALLPAPER_FLAG" ]; then
    echo "Mode: Wallpaper (no text overlay)"
fi
echo "========================================"

# --- Generate Video ---
python3 "generate_rotation_video.py" \
    --data-dir "$ROTATION_DIR_PATH/$DATA_DUMP_DIR" \
    --output "$ROTATION_DIR_PATH/rotation_${ROTATION_AXIS}_${ANGLE_START}_to_${ANGLE_END}.mp4" \
    --fps "$FPS" \
    $WALLPAPER_FLAG

echo "========================================"
echo "Render Complete!"
echo "Video saved: $ROTATION_DIR_PATH/rotation_${ROTATION_AXIS}_${ANGLE_START}_to_${ANGLE_END}.mp4"
echo "========================================"
