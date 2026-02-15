# Disclaimer

The code in this repository was generated using Large Language Models (LLMs).

# JAX Adaptive Lorenz Basins

This project simulates the Basins of Attraction for the Lorenz system. It uses JAX for GPU acceleration and implements an Adaptive Mesh Refinement (AMR) algorithm. This approach allows the simulation to efficiently resolve the fine fractal boundaries between basins by increasing resolution only where necessary.

## Features

* **GPU Acceleration**: Uses JAX to compile the Runge-Kutta 4 (RK4) integration into Metal (macOS) or CUDA kernels for parallel processing.
* **Adaptive Mesh Refinement**: Starts with a low-resolution grid and iteratively refines the grid only at the edges of the basins to save computational resources.
* **Parameter Sweeps**: Includes automation scripts to vary parameters (such as rho) over a range and generate data for animation frames.
* **Visualization**: Capable of generating scientific plots, AMR structure visualizations, and clean wallpaper-style images.

## File Structure

* `lorenz_jax.py`: The main simulation script. It handles the physics integration, classification of points, adaptive refinement, and plotting.
* `run_sweep.sh`: A shell script that automates parameter sweeps. It modifies configuration files and runs the simulation in a loop.
* `generate_video.py`: A script referenced by the sweep tool to process outputs.
* `environment.yaml`: A Conda environment file defining dependencies and the Python version.
* `*.json`: Configuration files that define the physics parameters (sigma, beta, rho) and resolution settings (levels, initial resolution).

## Installation

You can set up the environment using Conda (recommended) or pip.

### Option 1: Conda (Recommended)

This repository includes an `environment.yaml` file to create an isolated environment with all necessary dependencies (including `jax-metal` for macOS GPU support).

1. Create the environment:

    ```bash
    conda env create -f environment.yaml
    ```

2. Activate the environment:

    ```bash
    conda activate jax_metal
    ```

### Option 2: Manual Pip Install

If you prefer not to use Conda, ensure you have Python installed and run the following:

```bash
pip install jax jax-metal numpy matplotlib scipy
```

*Note: If you are not on macOS, you may need to install the CUDA version of JAX instead of `jax-metal`.*

## Configuration

The simulation is controlled by JSON configuration files. Below is an example of the parameters:

```json
{
    "sigma": 10.0,
    "beta": 2.6666666666666665,
    "rho": 20.0,
    "x_min": 0.0, "x_max": 20.0,
    "z_min": 8.0, "z_max": 18.0,
    "initial_res": 50,
    "levels": 5,
    "margin": 1
}
```

* **sigma, beta, rho**: Constants for the Lorenz differential equations.
* **x_min, x_max, z_min, z_max**: The coordinates defining the area to simulate.
* **initial_res**: The resolution of the first, coarse pass.
* **levels**: The number of refinement steps to perform.
* **margin**: The amount of padding (dilation) to add around detected edges before refining.

## Usage

### Single Simulation

To run a single simulation using a specific configuration file:

```bash
python lorenz_jax.py --config config.json --run-dir output_data
```

**Available Flags:**

* `--plot-amr`: Saves images showing the binary mask of where the grid is being refined.
* `--wallpaper`: Saves clean images without axes or labels.
* `--fast`: Skips saving intermediate plots and data. Only the final result is saved.
* `--no-plot`: Disables all plotting.
* `--log`: Writes progress to a log file.

### Parameter Sweep

To run a parameter sweep (for example, to animate `rho` changing):

1. Configure the sweep range in `sweep_config.json`.
2. Run the shell script:

```bash
./run_sweep.sh sweep_config.json
```

This script will read a base configuration, generate temporary configurations for each frame, and run the simulation for each step.

## Methodology

1. **Physics**: The system integrates the Lorenz equations using a Runge-Kutta 4 (RK4) solver.
2. **Classification**: For every point in the grid, the solver determines if the particle's path approaches the C+ fixed point or the C- fixed point.
3. **Refinement**:
    * The simulation calculates a coarse grid (Level 0).
    * It detects "edges" where neighboring pixels have different classifications.
    * It creates a new set of coordinates focused only on these edge areas (plus a margin).
    * It repeats this process for the specified number of levels, effectively doubling the resolution at the boundaries with each pass.
