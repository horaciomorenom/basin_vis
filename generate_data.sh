#!/bin/bash

# --- Usage Check ---
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <sweep_config.json>"
    exit 1
fi

SWEEP_CONFIG=$1

# --- Parse Config using Python ---
get_json_val() {
    python3 -c "import json; print(json.load(open('$1'))['$2'])"
}

RHO_START=$(get_json_val "$SWEEP_CONFIG" "rho_start")
RHO_END=$(get_json_val "$SWEEP_CONFIG" "rho_end")
NUM_FRAMES=$(get_json_val "$SWEEP_CONFIG" "num_frames")
BASE_CONFIG_NAME=$(get_json_val "$SWEEP_CONFIG" "base_config")

# --- Setup Directories ---
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SWEEP_DIR="sweep_${RHO_START}_${RHO_END}_${TIMESTAMP}"
DATA_DUMP_DIR="frame_data"

echo "========================================"
echo "Generating Data: Rho $RHO_START -> $RHO_END"
echo "Frames: $NUM_FRAMES"
echo "Target Dir: $SWEEP_DIR"
echo "========================================"

mkdir -p "$SWEEP_DIR"
mkdir -p "$SWEEP_DIR/$DATA_DUMP_DIR"

# Copy configs to the sweep dir so the render script can use them later
cp "$BASE_CONFIG_NAME" "$SWEEP_DIR/base_config.json"
cp "$SWEEP_CONFIG" "$SWEEP_DIR/sweep_config.json"

# Save current directory to return to later or reference scripts
PARENT_DIR=$(pwd)
cd "$SWEEP_DIR" || exit

# --- The Sweep Loop ---
for (( i=0; i<$NUM_FRAMES; i++ ))
do
    # Calculate current Rho
    CURRENT_RHO=$(python3 -c "
start=$RHO_START
end=$RHO_END
idx=$i
count=$NUM_FRAMES
if count <= 1:
    print(start)
else:
    print(start + (end - start) * idx / (count - 1))
")

    echo "Processing frame $((i+1))/$NUM_FRAMES (Rho = $CURRENT_RHO)..."

    # Generate temporary frame config
    python3 -c "
import json
with open('base_config.json', 'r') as f:
    data = json.load(f)
data['rho'] = $CURRENT_RHO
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
echo "$PARENT_DIR/$SWEEP_DIR"