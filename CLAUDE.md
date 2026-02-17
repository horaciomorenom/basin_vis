# Project Instructions

## Project Overview

Lorenz attractor basin-of-attraction renderer using JAX with Apple Metal GPU acceleration. Computes which fixed point (C+ or C-) each initial condition converges to, producing fractal basin boundary visualizations. Uses adaptive mesh refinement (AMR) to efficiently resolve fine boundary structure.

## Architecture

- **`lorenz_jax.py`** — Main simulation. Integrates Lorenz ODEs via RK4 on GPU (JAX/Metal), classifies trajectories by nearest fixed point, and iteratively refines boundaries using edge detection + dilation (AMR). Outputs `.npz` grid data and optional plots.
- **`plotting.py`** — Plotting utilities (basin plots, AMR structure, wallpaper-style images). Also runnable standalone to re-plot from saved `.npz` data.
- **`generate_video.py`** — Renders parameter-sweep videos from pre-computed `.npz` frames using OpenCV, with rho overlay.
- **`generate_data.sh`** — Sweeps rho parameter across frames, calling `lorenz_jax.py` for each.
- **`render_video.sh`** — Renders a video from a completed sweep directory.
- **`run_sweep.sh`** — Master script: chains `generate_data.sh` then `render_video.sh`.

## Configuration

- **`config.json`** — Default single-run config (sigma, beta, rho, grid bounds, resolution, AMR levels).
- **`base_config.json`** — Base parameters for sweeps (rho gets overridden per frame).
- **`sweep_config.json`** — Sweep parameters (rho_start, rho_end, num_frames, framerate, base_config path).
- **`high-res.json`** / **`low-res.json`** — Resolution presets.

## Environment

- Python 3.11, conda env `jax_metal`
- Key deps: `jax`, `jax-metal`, `jaxlib`, `scipy`, `matplotlib`, `numpy`, `opencv-python`, `tqdm`
- Defined in `environment.yaml`

## Output Structure

Runs output to `data/` with timestamped subdirectories containing `data/grid_pass_N.npz` files and `figures/` for plots. Sweep runs nest frame data under `frame_data/`.
