import argparse
import glob

import matplotlib
matplotlib.use("Agg")   # must come before pyplot is imported anywhere

from helpers import extract_float_from_filename, select
from config import PlotConfig, SimulationDomain
from plotters import plot_particles, plot_density, plot_charge_density, plot_field

parser = argparse.ArgumentParser()

parser.add_argument("--plots",
    nargs="+", required=True,
    choices=[
        "particle",
        "field",
        "density_electron",
        "density_pos",
        "density_neg",
        "density_charge",
        "transport",
    ])

parser.add_argument("--firstlast", action="store_true", help="Plot only first and last output.")
parser.add_argument("--gif", action="store_true", help="Assemble the frames into GIFs in <output>/gifs.")
parser.add_argument("--gif_fps", type=float, default=5, help="Frames per second of the GIFs (default 5).")
parser.add_argument("--config", required=True, help=".toml file for the given experiment.")
parser.add_argument("--output", required=True, help="Directory for figs output.")
parser.add_argument("--data_dir", required=True, help="Directory in which to search for binary data.")
parser.add_argument("--swarm_file", default=None,
    help="Swarm time series for 'transport' (default: <data_dir>/../particle_data.txt).")

args = parser.parse_args()

firstlast = args.firstlast
out = args.output
data_dir = args.data_dir

domain = SimulationDomain.from_toml(args.config)
pc = PlotConfig.from_toml(args.config)      

def find(subdir, prefix):
    files = sorted(glob.glob(f"{data_dir}/{subdir}/{prefix}_*.bin"), key=extract_float_from_filename(prefix, prefix))
    if not files:
        print(f"WARNING: no files matching {data_dir}/{subdir}/{prefix}_*.bin")
    return select(files, firstlast)

# for more effficient globbing...
need_particle = "particle" in args.plots
need_field = "field" in args.plots
need_elec = {"density_electron", "density_charge"} & set(args.plots)
need_pos = {"density_pos", "density_charge"} & set(args.plots)
need_neg = {"density_neg", "density_charge"} & set(args.plots)

files_particle = find("particle", "particle_data") if need_particle else []
files_field = find("field", "field") if need_field else []
files_density = find("density", "density_electron") if need_elec else []
files_density_pos = find("density", "density_pos") if need_pos else []
files_density_neg = find("density", "density_neg") if need_neg else []

if need_particle:
    plot_particles(files_particle, out, domain, pc)

if need_field:
    plot_field(files_field, out, domain, pc)

if "density_electron" in args.plots:
    plot_density(files_density, out, domain, "electron", pc)

if "density_pos" in args.plots:
    plot_density(files_density_pos, out, domain, "pos", pc)

if "density_neg" in args.plots:
    plot_density(files_density_neg, out, domain, "neg", pc)

if "density_charge" in args.plots:
    plot_charge_density(files_density, files_density_pos, files_density_neg, out, domain, pc)

if "transport" in args.plots:
    import os
    from transport import compute_transport
    swarm_file = args.swarm_file or os.path.join(data_dir, "..", "particle_data.txt")
    compute_transport(swarm_file, args.config, out, pc)

if args.gif:
    from gifs import make_gifs
    make_gifs(out, fps=args.gif_fps)