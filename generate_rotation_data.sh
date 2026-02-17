#!/bin/bash

# --- Usage Check ---
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <rotation_config.json>"
    exit 1
fi

ROTATION_CONFIG=$1

# --- Parse Config using Python ---
get_json_val() {
    python3 -c "import json; print(json.load(open('$1'))['$2'])"
}

ROTATION_AXIS=$(get_json_val "$ROTATION_CONFIG" "rotation_axis")
ANGLE_START=$(get_json_val "$ROTATION_CONFIG" "angle_start")
ANGLE_END=$(get_json_val "$ROTATION_CONFIG" "angle_end")
NUM_FRAMES=$(get_json_val "$ROTATION_CONFIG" "num_frames")
BASE_CONFIG_NAME=$(get_json_val "$ROTATION_CONFIG" "base_config")

# --- Setup Directories ---
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
ROTATION_DIR="rotation_${ROTATION_AXIS}_${TIMESTAMP}"
DATA_DUMP_DIR="frame_data"

echo "========================================"
echo "Generating Rotation Data"
echo "Axis: $ROTATION_AXIS"
echo "Angle: $ANGLE_START -> $ANGLE_END"
echo "Frames: $NUM_FRAMES"
echo "Target Dir: $ROTATION_DIR"
echo "========================================"

mkdir -p "$ROTATION_DIR"
mkdir -p "$ROTATION_DIR/$DATA_DUMP_DIR"

# Copy configs to the rotation dir so the render script can use them later
cp "$BASE_CONFIG_NAME" "$ROTATION_DIR/base_config.json"
cp "$ROTATION_CONFIG" "$ROTATION_DIR/rotation_config.json"

# Save current directory to return to later or reference scripts
PARENT_DIR=$(pwd)
cd "$ROTATION_DIR" || exit

# --- The Rotation Loop ---
for (( i=0; i<$NUM_FRAMES; i++ ))
do
    # Calculate current angle
    CURRENT_ANGLE=$(python3 -c "
start=$ANGLE_START
end=$ANGLE_END
idx=$i
count=$NUM_FRAMES
if count <= 1:
    print(start)
else:
    print(start + (end - start) * idx / (count - 1))
")

    echo "Processing frame $((i+1))/$NUM_FRAMES (Axis=$ROTATION_AXIS, Angle=$CURRENT_ANGLE)..."

    # Generate temporary frame config
    python3 -c "
import json
with open('base_config.json', 'r') as f:
    data = json.load(f)
data['rotation_axis'] = '$ROTATION_AXIS'
data['rotation_angle'] = $CURRENT_ANGLE
with open('frame_config.json', 'w') as f:
    json.dump(data, f, indent=4)
"

    # Run the JAX Simulation
    python3 "$PARENT_DIR/lorenz_jax.py" \
        --run-dir "$DATA_DUMP_DIR" \
        --config "frame_config.json" \
        --fast \
        --no-plot > /dev/null
done

# Print the directory path as the last line for the master script to capture
echo "DATA_GENERATION_COMPLETE"
echo "$PARENT_DIR/$ROTATION_DIR"
