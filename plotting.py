import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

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
