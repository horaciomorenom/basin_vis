import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

AXES_RECT = [0.05, 0.05, 0.9, 0.9]

def _surface_axes(params):
    """Derive axis labels and extents from the surface parameter."""
    surface_str = params.get('surface', 'y=-x') if isinstance(params, dict) else 'y=-x'
    dep = surface_str.split('=')[0].strip().lower()
    free = [v for v in ['x', 'y', 'z'] if v != dep]
    h_axis, v_axis = free[0], free[1]
    extent = [
        params.get(f'{h_axis}_min', params.get('x_min', -20)),
        params.get(f'{h_axis}_max', params.get('x_max', 20)),
        params.get(f'{v_axis}_min', params.get('z_min', 0)),
        params.get(f'{v_axis}_max', params.get('z_max', 50)),
    ]
    return surface_str, h_axis, v_axis, extent

def save_plot(grid, params, pass_num, run_dir):
    surface_str, h_axis, v_axis, extent = _surface_axes(params)
    res = grid.shape[0]
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_axes(AXES_RECT)

    cmap = ListedColormap(['lightgray', '#ff6b6b', '#4ecdc4'])

    ax.imshow(grid, cmap=cmap, origin='lower',
               extent=extent, aspect='auto', vmin=0, vmax=2)

    ax.set_xlabel(h_axis)
    ax.set_ylabel(v_axis)
    ax.set_title(f'Pass {pass_num} ({res}x{res}) | Surface: {surface_str}')

    red_patch = mpatches.Patch(color='#ff6b6b', label='C+')
    blue_patch = mpatches.Patch(color='#4ecdc4', label='C-')
    ax.legend(handles=[red_patch, blue_patch], loc='upper right', framealpha=0.9)

    filename = os.path.join(run_dir, "figures", f"basin_pass_{pass_num}.png")
    plt.savefig(filename, dpi=100)
    plt.close()

def save_amr_plot(mask, params, pass_num, run_dir):
    surface_str, h_axis, v_axis, extent = _surface_axes(params)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_axes(AXES_RECT)

    ax.imshow(mask, cmap='binary', origin='lower',
               extent=extent, aspect='auto')

    ax.set_xlabel(h_axis)
    ax.set_ylabel(v_axis)
    ax.set_title(f'AMR Structure Pass {pass_num} (Margin={params["margin"]}) | Surface: {surface_str}')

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


def _rotation_axes(params):
    """Derive axis labels and extent from rotation parameters."""
    rotation_axis = params.get('rotation_axis', 'z')
    from surface import get_rotation_axes
    h_axis, v_axis = get_rotation_axes(rotation_axis)
    extent = [
        params.get(f'{h_axis}_min', -20),
        params.get(f'{h_axis}_max', 20),
        params.get(f'{v_axis}_min', 0),
        params.get(f'{v_axis}_max', 50),
    ]
    angle = params.get('rotation_angle', 0.0)
    radius = (extent[1] - extent[0]) / 2.0
    return h_axis, v_axis, extent, angle, radius


def save_rotation_plot(grid, params, pass_num, run_dir):
    """Basin plot for rotation mode: no ticks, radius and angle overlay."""
    h_axis, v_axis, extent, angle, radius = _rotation_axes(params)

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    cmap = ListedColormap(['lightgray', "#473953", "#edd43d"])
    ax.imshow(grid, cmap=cmap, origin='lower', extent=extent,
              aspect='auto', vmin=0, vmax=2)

    label = r'$R = {:.1f}$,  $\theta = {:.1f}°$'.format(radius, angle)
    ax.text(
        0.05, 0.95, label,
        transform=ax.transAxes, fontsize=20,
        verticalalignment='top',
        bbox=dict(boxstyle='square,pad=0.5', fc='white', ec='none', alpha=1.0)
    )

    filename = os.path.join(run_dir, "figures", f"rotation_pass_{pass_num}.png")
    plt.savefig(filename, dpi=300, bbox_inches=0, pad_inches=0)
    plt.close()


def find_npz_files(run_dir):
    """Finds grid_pass_*.npz files in a run directory's data/ subfolder."""
    data_dir = os.path.join(run_dir, "data")
    files = sorted(
        glob.glob(os.path.join(data_dir, "grid_pass_*.npz")),
        key=lambda p: int(p.split('_pass_')[-1].split('.npz')[0])
    )
    return files


def load_grid_data(npz_path):
    """Loads grid and params from a .npz file."""
    data = np.load(npz_path, allow_pickle=True)
    grid = data['grid']
    p_raw = data['params']
    params = p_raw.item() if p_raw.ndim == 0 else p_raw
    return grid, params


def main():
    parser = argparse.ArgumentParser(
        description="Plot Lorenz basin data from previously generated .npz files"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run-dir', type=str,
                       help="Path to a run_jax_* directory containing a data/ subfolder")
    group.add_argument('--data-file', type=str,
                       help="Path to a specific grid_pass_*.npz file")

    parser.add_argument('--output-dir', type=str, default=None,
                        help="Output directory for plots (default: figures/ inside run-dir)")
    parser.add_argument('--wallpaper', action='store_true',
                        help="Generate clean wallpaper images")

    args = parser.parse_args()

    if args.run_dir:
        files = find_npz_files(args.run_dir)
        output_base = args.output_dir or args.run_dir
    else:
        if not os.path.isfile(args.data_file):
            print(f"Error: File '{args.data_file}' not found.")
            return
        files = [args.data_file]
        # Default output next to the data file's run directory
        output_base = args.output_dir or os.path.dirname(os.path.dirname(args.data_file))

    if not files:
        print("No grid_pass_*.npz files found.")
        return

    os.makedirs(os.path.join(output_base, "figures"), exist_ok=True)

    for f in files:
        grid, params = load_grid_data(f)
        pass_num = int(f.split('_pass_')[-1].split('.npz')[0])

        save_plot(grid, params, pass_num, output_base)
        if args.wallpaper:
            save_wallpaper(grid, params, pass_num, output_base)

        print(f"Plotted pass {pass_num} from {f}")

    print(f"Done. Plots saved to {os.path.join(output_base, 'figures')}")


if __name__ == "__main__":
    main()
