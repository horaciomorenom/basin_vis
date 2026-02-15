import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter, minimum_filter, binary_dilation
import sys
import os
import time
import argparse
import json
from datetime import datetime
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# Ensure JAX uses the Metal backend if available
try:
    pass
except:
    print("Warning: JAX generic backend (likely CPU). Install 'jax-metal' for GPU support.")

# --- 1. JAX Physics & Solver (Compiles to Metal Shader) ---

@jit
def lorenz_deriv(state, sigma, rho, beta):
    x, y, z = state[0], state[1], state[2]
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return jnp.array([dxdt, dydt, dzdt])

@jit
def rk4_step(state, dt, sigma, rho, beta):
    k1 = lorenz_deriv(state, sigma, rho, beta)
    k2 = lorenz_deriv(state + 0.5 * dt * k1, sigma, rho, beta)
    k3 = lorenz_deriv(state + 0.5 * dt * k2, sigma, rho, beta)
    k4 = lorenz_deriv(state + dt * k3, sigma, rho, beta)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

@partial(jit, static_argnames=['steps'])
def integrate_single_path(initial_state, sigma, rho, beta, dt, steps):
    """
    Integrates a single particle for a fixed number of steps.
    """
    def body_fun(i, state):
        return rk4_step(state, dt, sigma, rho, beta)
    
    final_state = jax.lax.fori_loop(0, steps, body_fun, initial_state)
    return final_state

@jit
def classify_single(final_pos, C_plus, C_minus):
    """
    Calculates distances to fixed points C+ and C- only.
    1: C+ (Closer to Plus)
    2: C- (Closer to Minus)
    """
    d_plus = jnp.linalg.norm(final_pos - C_plus)
    d_minus = jnp.linalg.norm(final_pos - C_minus)
    
    # If closer to C+, return 1. Else return 2.
    return jnp.where(d_plus < d_minus, 1, 2)

@partial(jit, static_argnames=['steps'])
def solve_batch_kernel(coords, sigma, rho, beta, C_plus, C_minus, dt, steps):
    """
    The main kernel exposed to the Python driver.
    """
    x0 = coords[:, 0]
    z0 = coords[:, 1]
    y0 = -x0  # Match original logic
    
    initial_states = jnp.stack([x0, y0, z0], axis=1)
    
    final_states = vmap(integrate_single_path, in_axes=(0, None, None, None, None, None))(
        initial_states, sigma, rho, beta, dt, steps
    )
    
    results = vmap(classify_single, in_axes=(0, None, None))(
        final_states, C_plus, C_minus
    )
    
    return results

# --- 2. Helper Functions ---

def setup_directories(base_dir):
    """
    Creates the output directory structure.
    Args:
        base_dir (str): The root directory for outputs (default 'data').
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"run_jax_{timestamp}")
    
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "data"), exist_ok=True)
    return run_dir

def write_config(run_dir, params):
    with open(os.path.join(run_dir, "run_config.json"), "w") as f:
        json.dump(params, f, indent=4)

def log_message(run_dir, message, active):
    if active:
        with open(os.path.join(run_dir, "run.log"), "a") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {message}\n")
    print(message)

def load_parameters(config_file):
    defaults = {
        "sigma": 10.0,
        "beta": 8.0/3.0,
        "rho": 20.0,
        "x_min": -20.0, "x_max": 20.0,
        "z_min": 0.0, "z_max": 10.0,
        "initial_res": 100,
        "levels": 4,
        "margin": 1
    }
    
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                user_params = json.load(f)
            defaults.update(user_params)
            print(f"Loaded configuration from {config_file}")
        except Exception as e:
            print(f"Error reading config file: {e}. Using defaults.")
    else:
        print(f"Config file '{config_file}' not found. Using internal defaults.")
        
    return defaults

AXES_RECT = [0.05, 0.05, 0.9, 0.9]

def save_plot(grid, params, pass_num, run_dir):
    res = grid.shape[0]
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_axes(AXES_RECT)
    
    cmap = ListedColormap(['lightgray', '#ff6b6b', '#4ecdc4']) 
    
    ax.imshow(grid, cmap=cmap, origin='lower',
               extent=[params['x_min'], params['x_max'], params['z_min'], params['z_max']],
               aspect='auto', vmin=0, vmax=2) 
    
    ax.set_xlabel('x')
    ax.set_ylabel('z')
    ax.set_title(f'Pass {pass_num} ({res}x{res}) - GPU')
    
    red_patch = mpatches.Patch(color='#ff6b6b', label='C+')
    blue_patch = mpatches.Patch(color='#4ecdc4', label='C-')
    ax.legend(handles=[red_patch, blue_patch], loc='upper right', framealpha=0.9)
    
    filename = os.path.join(run_dir, "figures", f"basin_pass_{pass_num}.png")
    plt.savefig(filename, dpi=100) 
    plt.close()

def save_amr_plot(mask, params, pass_num, run_dir):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_axes(AXES_RECT)
    
    ax.imshow(mask, cmap='binary', origin='lower', 
               extent=[params['x_min'], params['x_max'], params['z_min'], params['z_max']],
               aspect='auto')
    
    ax.set_xlabel('x')
    ax.set_ylabel('z')
    ax.set_title(f'AMR Structure Pass {pass_num} (Margin={params["margin"]})')
    
    filename = os.path.join(run_dir, "figures", f"amr_structure_pass_{pass_num}.png")
    plt.savefig(filename, dpi=100)
    plt.close()

def save_wallpaper(grid, params, pass_num, run_dir):
    fig = plt.figure(figsize=(10, 10)) 
    ax = fig.add_axes([0, 0, 1, 1]) 
    ax.axis('off')
    
    cmap = ListedColormap(['lightgray', "#473953", "#edd43d"])
    ax.imshow(grid, cmap=cmap, origin='lower', aspect='auto', vmin=0, vmax=2)
    
    filename = os.path.join(run_dir, "figures", f"wallpaper_pass_{pass_num}.png")
    plt.savefig(filename, dpi=300, bbox_inches=0, pad_inches=0)
    plt.close()

def save_raw_data(grid, params, pass_num, run_dir):
    filename = os.path.join(run_dir, "data", f"grid_pass_{pass_num}.npz")
    np.savez_compressed(filename, grid=np.array(grid), params=params)

def batch_process(coords, params, C_plus, C_minus, batch_size=500000):
    total_points = coords.shape[0]
    results = np.zeros(total_points, dtype=int)
    
    dt = 0.01
    t_span = 40.0
    steps = int(t_span / dt)
    
    j_sigma = params['sigma']
    j_rho = params['rho']
    j_beta = params['beta']
    j_C_plus = jnp.array(C_plus)
    j_C_minus = jnp.array(C_minus)
    
    for i in range(0, total_points, batch_size):
        batch_coords = coords[i : i + batch_size]
        j_coords = jnp.array(batch_coords)
        j_res = solve_batch_kernel(j_coords, j_sigma, j_rho, j_beta, 
                                   j_C_plus, j_C_minus, dt, steps)
        results[i : i + batch_size] = np.array(j_res.block_until_ready())
        
    return results

# --- 3. Main Logic ---

def main():
    parser = argparse.ArgumentParser(description="JAX/Metal Adaptive Lorenz Basins")
    parser.add_argument('--config', type=str, default='config.json', help="Path to JSON config file")
    parser.add_argument('--run-dir', type=str, default='data', help="Base directory for output (default: data)")
    parser.add_argument('--log', action='store_true', help="Enable logging")
    parser.add_argument('--plot-amr', action='store_true', help="Generate AMR structure plots")
    parser.add_argument('--wallpaper', action='store_true', help="Generate clean wallpaper images")
    parser.add_argument('--fast', action='store_true', help="Only save the final, most refined result (skip intermediate IO)")
    parser.add_argument('--no-plot', action='store_true', help="Disable all plotting (overrides other plot flags)")
    args = parser.parse_args()
    
    params = load_parameters(args.config)
    
    do_log = args.log
    do_fast = args.fast
    
    # Global plotting switch
    do_plots = not args.no_plot
    
    # Only allow specific plots if global plotting is enabled
    do_amr_plot = args.plot_amr and do_plots
    do_wallpaper = args.wallpaper and do_plots

    if params['rho'] > 1:
        fp_root = np.sqrt(params['beta'] * (params['rho'] - 1))
        C_plus = np.array([fp_root, fp_root, params['rho'] - 1])
        C_minus = np.array([-fp_root, -fp_root, params['rho'] - 1])
    else:
        C_plus = C_minus = np.array([0., 0., 0.])
    
    run_dir = setup_directories(args.run_dir)
    
    write_config(run_dir, params)
    start_time = time.time()
    
    log_message(run_dir, f"Run started in {run_dir} on JAX/Metal", do_log)
    if do_fast:
        log_message(run_dir, "Fast mode enabled: Intermediate plots and data will not be saved.", do_log)
    if not do_plots:
        log_message(run_dir, "Plotting disabled (--no-plot).", do_log)
    log_message(run_dir, f"Parameters: {json.dumps(params, indent=2)}", do_log)

    # --- PART A: Initial Coarse Pass (Level 0) ---
    pass_start = time.time()
    log_message(run_dir, "--- Pass 0 (Coarse) ---", do_log)
    
    x_vals = np.linspace(params['x_min'], params['x_max'], params['initial_res'])
    z_vals = np.linspace(params['z_min'], params['z_max'], params['initial_res'])
    X, Z = np.meshgrid(x_vals, z_vals)
    all_coords = np.column_stack((X.ravel(), Z.ravel()))

    flat_results = batch_process(all_coords, params, C_plus, C_minus)
    grid = flat_results.reshape((params['initial_res'], params['initial_res']))
    
    # Save Outputs (Only if fast mode is OFF, or if this is the ONLY pass)
    if not do_fast or params['levels'] == 0:
        if do_plots:
            save_plot(grid, params, 0, run_dir)
            if do_wallpaper: save_wallpaper(grid, params, 0, run_dir)
        save_raw_data(grid, params, 0, run_dir)
    
    duration = time.time() - pass_start
    log_message(run_dir, f"Pass 0 complete. Time: {duration:.2f}s", do_log)

    # --- PART B: Refinement Loops ---
    for level in range(1, params['levels'] + 1):
        pass_start = time.time()
        current_res = grid.shape[0]
        new_res = current_res * 2
        log_message(run_dir, f"--- Pass {level} (Refining to {new_res}x{new_res}) ---", do_log)

        # 1. Detect Edges
        min_f = minimum_filter(grid, size=3, mode='nearest')
        max_f = maximum_filter(grid, size=3, mode='nearest')
        edge_mask = (min_f != max_f)

        # 2. Apply Margin (Dilation)
        margin = params.get('margin', 5)
        if margin > 0:
            edge_mask = binary_dilation(edge_mask, iterations=margin)

        # 3. Upscale Grid and Mask
        grid = grid.repeat(2, axis=0).repeat(2, axis=1)
        refine_mask = edge_mask.repeat(2, axis=0).repeat(2, axis=1)
        
        # AMR Plotting (Skip if fast mode or no-plot)
        if do_amr_plot and not do_fast:
            save_amr_plot(refine_mask, params, level, run_dir)

        # 4. Generate Coordinates for Refinement
        x_vals = np.linspace(params['x_min'], params['x_max'], new_res)
        z_vals = np.linspace(params['z_min'], params['z_max'], new_res)
        rows, cols = np.where(refine_mask)
        
        if len(rows) > 0:
            tasks_x = x_vals[cols]
            tasks_z = z_vals[rows]
            coords_to_compute = np.column_stack((tasks_x, tasks_z))
            
            pct = (len(rows) / (new_res**2)) * 100
            log_message(run_dir, f"Computing {len(rows)} points ({pct:.2f}% of grid) on GPU...", do_log)
            
            refined_results = batch_process(coords_to_compute, params, C_plus, C_minus)
            
            # Update Grid
            grid[(rows, cols)] = refined_results
        else:
            log_message(run_dir, "No edges found (after margin). Stopping refinement.", do_log)

        # Save Outputs (Only if fast mode is OFF, or if this is the FINAL pass)
        if not do_fast or level == params['levels']:
            if do_plots:
                save_plot(grid, params, level, run_dir)
                if do_wallpaper: save_wallpaper(grid, params, level, run_dir)
            save_raw_data(grid, params, level, run_dir)
            
            # If in fast mode, we still save the final AMR plot if requested (and plots enabled)
            if do_fast and do_amr_plot:
                save_amr_plot(refine_mask, params, level, run_dir)
        
        duration = time.time() - pass_start
        log_message(run_dir, f"Pass {level} complete. Time: {duration:.2f}s", do_log)

    total_time = time.time() - start_time
    log_message(run_dir, f"Finished. Total Runtime: {total_time:.2f}s", do_log)

if __name__ == "__main__":
    main()