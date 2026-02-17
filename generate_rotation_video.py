import os
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_agg import FigureCanvasAgg
import cv2
from tqdm import tqdm


def render_rotation_frame_to_buffer(grid, params, wallpaper=False):
    """
    Renders the grid to a numpy array (BGR for OpenCV) using the wallpaper style.
    Adds radius and rotation angle overlay unless wallpaper=True.
    """
    fig = plt.figure(figsize=(10, 10), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    cmap = ListedColormap(['lightgray', "#473953", "#edd43d"])
    ax.imshow(grid, cmap=cmap, origin='lower', aspect='auto', vmin=0, vmax=2)

    if not wallpaper and params is not None:
        # Compute radius and angle from params
        rotation_axis = params.get('rotation_axis', 'z')
        angle = params.get('rotation_angle', 0.0)

        from surface import get_rotation_axes
        h_axis, v_axis = get_rotation_axes(rotation_axis)
        h_min = params.get(f'{h_axis}_min', -20)
        h_max = params.get(f'{h_axis}_max', 20)
        radius = (h_max - h_min) / 2.0

        label = r'$R = {:.1f}$,  $\theta = {:.1f}°$'.format(radius, angle)
        ax.text(
            0.05, 0.95, label,
            transform=ax.transAxes, fontsize=24,
            verticalalignment='top',
            bbox=dict(boxstyle='square,pad=0.5', fc='white', ec='none', alpha=1.0)
        )

    canvas.draw()
    buf = canvas.buffer_rgba()
    image = np.asarray(buf)
    image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    return image


def find_data_files(root_dir):
    """
    Finds .npz files in the nested structure:
    root_dir/run_jax_{timestamp}/data/grid_pass_{level}.npz
    """
    run_dirs = sorted(glob.glob(os.path.join(root_dir, "run_jax_*")))

    files = []
    for run in run_dirs:
        data_dir = os.path.join(run, "data")
        if not os.path.exists(data_dir):
            continue

        passes = glob.glob(os.path.join(data_dir, "grid_pass_*.npz"))
        if not passes:
            continue

        latest_pass = max(passes, key=lambda p: int(p.split('_pass_')[-1].split('.npz')[0]))
        files.append(latest_pass)

    return files


def main():
    parser = argparse.ArgumentParser(description="Generate Rotation Video from Lorenz Data")
    parser.add_argument('--data-dir', required=True, help="Directory containing run subfolders")
    parser.add_argument('--output', default="rotation_video.mp4", help="Output filename")
    parser.add_argument('--fps', type=int, default=30, help="Framerate")
    parser.add_argument('--wallpaper', action='store_true', help="Clean frames without text overlay")

    args = parser.parse_args()

    print(f"Searching for data in: {args.data_dir}")
    files = find_data_files(args.data_dir)

    if not files:
        print("No data files found!")
        return

    print(f"Found {len(files)} frames. Generating video...")

    # Load first file to determine video size
    first_data = np.load(files[0], allow_pickle=True)
    p_raw = first_data['params']
    params = p_raw.item() if p_raw.ndim == 0 else p_raw

    dummy_frame = render_rotation_frame_to_buffer(first_data['grid'], params, args.wallpaper)
    height, width, layers = dummy_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(args.output, fourcc, args.fps, (width, height))

    for filename in tqdm(files, desc="Rendering Frames"):
        data = np.load(filename, allow_pickle=True)
        grid = data['grid']
        p_raw = data['params']
        params = p_raw.item() if p_raw.ndim == 0 else p_raw

        frame = render_rotation_frame_to_buffer(grid, params, args.wallpaper)
        video.write(frame)

    video.release()
    print(f"Video saved to {args.output}")


if __name__ == "__main__":
    main()
