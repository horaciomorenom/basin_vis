import os
import glob
import argparse
import numpy as np
import matplotlib
# Use 'Agg' backend to avoid GUI issues
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_agg import FigureCanvasAgg
import cv2
from tqdm import tqdm

def render_frame_to_buffer(grid, params, manual_rho=None):
    """
    Renders the grid to a numpy array (BGR for OpenCV) using the wallpaper style.
    Adds a text overlay for rho.
    """
    # Create figure without GUI
    fig = plt.figure(figsize=(10, 10), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    # Wallpaper color map
    cmap = ListedColormap(['lightgray', "#473953", "#edd43d"])
    
    # Render grid
    ax.imshow(grid, cmap=cmap, origin='lower', aspect='auto', vmin=0, vmax=2)
    
    # --- ADDED: Rho Overlay ---
    # Determine the value of rho to display
    rho_val = manual_rho
    
    # If not manually passed, try to fetch from params dict
    if rho_val is None and params is not None:
        # Check for 'rho' or 'r' (common in Lorenz systems)
        if 'rho' in params:
            rho_val = params['rho']
        elif 'r' in params:
            rho_val = params['r']

    # Render text if a value was found
    if rho_val is not None:
        # Format string: if float, limit decimals; otherwise string
        if isinstance(rho_val, (float, np.floating)):
            label = r'$\rho = {:.2f}$'.format(rho_val)
        else:
            label = r'$\rho = {}$'.format(rho_val)

        # Place text in top-left corner with white rectangle background
        ax.text(
            0.05, 0.95,          # x, y coordinates (relative to axes 0-1)
            label, 
            transform=ax.transAxes, 
            fontsize=24, 
            verticalalignment='top',
            bbox=dict(boxstyle='square,pad=0.5', fc='white', ec='none', alpha=1.0)
        )
    # --------------------------
    
    # Draw the canvas
    canvas.draw()
    
    # Get the RGBA buffer (modern Matplotlib method)
    buf = canvas.buffer_rgba()
    
    # Convert the buffer to a NumPy array
    image = np.asarray(buf)
    
    # Convert RGBA to BGR for OpenCV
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
            
        # Pick the one with the highest pass number
        latest_pass = max(passes, key=lambda p: int(p.split('_pass_')[-1].split('.npz')[0]))
        files.append(latest_pass)
        
    return files

def main():
    parser = argparse.ArgumentParser(description="Generate Video from Lorenz Data")
    parser.add_argument('--data-dir', required=True, help="Directory containing run subfolders")
    parser.add_argument('--output', default="sweep_video.mp4", help="Output filename")
    parser.add_argument('--fps', type=int, default=30, help="Framerate")
    # New argument to manually override rho if needed
    parser.add_argument('--manual-rho', type=float, default=None, help="Manually specify rho value if not in data files")
    
    args = parser.parse_args()

    print(f"Searching for data in: {args.data_dir}")
    files = find_data_files(args.data_dir)
    
    if not files:
        print("No data files found!")
        return

    print(f"Found {len(files)} frames. Generating video...")

    # Load first file to determine video size
    first_data = np.load(files[0], allow_pickle=True)
    
    # Handle params extraction
    p_raw = first_data['params']
    params = p_raw.item() if p_raw.ndim == 0 else p_raw
    
    dummy_frame = render_frame_to_buffer(first_data['grid'], params, args.manual_rho)
    height, width, layers = dummy_frame.shape
    
    # Initialize Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    video = cv2.VideoWriter(args.output, fourcc, args.fps, (width, height))

    for filename in tqdm(files, desc="Rendering Frames"):
        data = np.load(filename, allow_pickle=True)
        grid = data['grid']
        
        # Robustly handle params
        p_raw = data['params']
        params = p_raw.item() if p_raw.ndim == 0 else p_raw
        
        frame = render_frame_to_buffer(grid, params, args.manual_rho)
        video.write(frame)

    video.release()
    print(f"Video saved to {args.output}")

if __name__ == "__main__":
    main()