"""Assemble per-timestep PNG frames into animated GIFs.

Frames are expected to be named "<name>_<time>.png" (e.g. "field_1.234e-08.png",
"energy_hist_1.234e-08.png"), as written by plotters.py. Every distinct <name>
in a directory becomes one GIF, with frames ordered by <time>.
"""
import glob
import os
import re
from collections import defaultdict

from PIL import Image

FRAME_RE = re.compile(r"^(?P<name>.+)_(?P<time>[-+]?\d+\.\d+e[-+]\d+)\.png$")


def find_frame_groups(frame_dir):
    """Return {name: [paths sorted by simulation time]} for frames in frame_dir."""
    groups = defaultdict(list)
    for path in glob.glob(os.path.join(frame_dir, "*.png")):
        m = FRAME_RE.match(os.path.basename(path))
        if m:
            groups[m["name"]].append((float(m["time"]), path))
    return {name: [p for _, p in sorted(frames)] for name, frames in groups.items()}


def frames_to_gif(paths, gif_path, fps=5, loop=0):
    """Write the images in paths (in order) to an animated GIF."""
    frames = [Image.open(p).convert("RGB") for p in paths]
    size = frames[0].size
    # Fixed figsize gives identical frame sizes; resize defensively just in case.
    frames = [f if f.size == size else f.resize(size) for f in frames]
    frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=loop, optimize=False)


def make_gifs(out, fps=5, subdirs=("", "histograms")):
    """Build one GIF per plot type in out/ and its subdirectories.

    GIFs are written to out/gifs/<name>.gif. Plot types with fewer than two
    frames are skipped.
    """
    gif_dir = os.path.join(out, "gifs")
    os.makedirs(gif_dir, exist_ok=True)
    for sub in subdirs:
        frame_dir = os.path.join(out, sub)
        for name, paths in sorted(find_frame_groups(frame_dir).items()):
            if len(paths) < 2:
                print(f"Skipping GIF for '{name}': only {len(paths)} frame(s).")
                continue
            gif_path = os.path.join(gif_dir, f"{name}.gif")
            frames_to_gif(paths, gif_path, fps=fps)
            print(f"Made {gif_path} ({len(paths)} frames)")
