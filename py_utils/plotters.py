import matplotlib
matplotlib.use("Agg")   # no plt.show() on a compute node
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import matplotlib.ticker as mticker
from matplotlib.ticker import LogFormatterSciNotation
import numpy as np
from config import LENGTH_UNITS
from helpers import read_particle_file, read_field_file, read_density_file

def get_energy(vx, vy, vz):
    energy = 0.5 * 9.11e-31 * (vx**2 + vy**2 + vz**2)
    return energy/1.6e-19


def plot_slice(data, sim_time, out, domain, name, sc, pc):
    if sc.log and sc.linthresh is not None:
        raise ValueError(f"'{name}': 'log' and 'linthresh' are mutually exclusive.")

    nz, ny, nx = data.shape
    iy = ny // 2 if sc.slice_index is None else sc.slice_index
    sl = data[:, iy, :]                      # view; never modified in place

    unit = sc.length_unit or pc.length_unit
    u = LENGTH_UNITS[unit]
    x_max = (nx - 1) * domain.dx * u
    z_max = (nz - 1) * domain.dx * u

    vmin, vmax = sc.vmin, sc.vmax
    if sc.symmetric:
        if vmin is None and vmax is None:
            vmax = float(np.nanmax(np.abs(sl)))
            vmin = -vmax
        elif vmax is None:
            vmax = -vmin
        elif vmin is None:
            vmin = -vmax

    if sc.log:
        positive = sl > 0
        if sc.mask_empty:
            # Empty cells are left blank
            sl = np.where(positive, sl, np.nan)
        else:
            # Empty cells are painted with the colourbar minimum.
            # If vmin was not given, use the smallest positive value present.
            if vmin is not None:
                fill = vmin
            elif positive.any():
                fill = sl[positive].min()
            else:
                fill = np.nan
            sl = np.where(positive, sl, fill)
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=sc.figsize)
    im = ax.imshow(sl, origin="lower", aspect="auto", cmap=sc.cmap,
                   extent=[0, x_max, 0, z_max], norm=norm)

    cbar = fig.colorbar(im)
    cbar.set_label(sc.label, fontsize=pc.label_size)
    if sc.log:
        # Ticks at 10^8, 10^9, ... with proper mathtext labels
        cbar.ax.yaxis.set_major_formatter(LogFormatterSciNotation())
    elif sc.linthresh is None:
        # Linear scale: scientific notation with a shared offset
        cbar.ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    # symlog: keep matplotlib's default formatter
    cbar.ax.tick_params(labelsize=pc.tick_size)

    ax.set_xlabel(f"x [{unit}]", fontsize=pc.label_size)
    ax.set_ylabel(f"z [{unit}]", fontsize=pc.label_size)
    ax.tick_params(labelsize=pc.tick_size)

    fig.tight_layout()
    fig.savefig(f"{out}/{name}_{sim_time:.3e}.png", dpi=pc.dpi)
    plt.close(fig)

def position_scatter(particles, sim_time, out, domain, pc):
    sc = pc.scatter
    unit = sc.length_unit or pc.length_unit
    u = LENGTH_UNITS[unit]
    label_size = sc.label_size or pc.label_size
    tick_size = sc.tick_size or pc.tick_size

    x, y, z = particles['x'], particles['y'], particles['z']

    # Optional random subsample; with hundreds of millions of electrons a
    # full 3D scatter is slow and the image saturates anyway.
    n = len(x)
    if sc.max_points is not None and n > sc.max_points:
        keep = np.random.default_rng(0).random(n) < sc.max_points / n
        x, y, z = x[keep], y[keep], z[keep]

    # Domain limits in the chosen unit
    lim = {
        'x': (domain.xmin * domain.dx * u, domain.xmax * domain.dx * u),
        'y': (domain.ymin * domain.dx * u, domain.ymax * domain.dx * u),
        'z': (domain.zmin * domain.dx * u, domain.zmax * domain.dx * u),
    }

    fig = plt.figure(figsize=sc.figsize)
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x * u, y * u, z * u,
               s=sc.marker_size, alpha=sc.alpha, c=sc.color)

    ax.set_xlabel(f'x [{unit}]', fontsize=label_size)
    ax.set_ylabel(f'y [{unit}]', fontsize=label_size)
    ax.set_zlabel(f'z [{unit}]', fontsize=label_size)
    ax.tick_params(labelsize=tick_size)

    ax.set_xlim(lim['x'])
    ax.set_ylim(lim['y'])
    ax.set_zlim(lim['z'])
    if sc.equal_aspect:
        ax.set_box_aspect([lim[k][1] - lim[k][0] for k in 'xyz'])

    ax.view_init(elev=sc.elev, azim=sc.azim)

    fig.tight_layout()
    fig.savefig(f"{out}/position_scatter_{sim_time:.3e}.png", dpi=pc.dpi)
    plt.close(fig)


def plot_density(files, out, domain, kind, pc):
    sc = getattr(pc, f"density_{kind}")
    for f in files:
        t, d = read_density_file(f)
        plot_slice(d, t, out, domain, f"{kind}_density", sc, pc)

def plot_charge_density(electron, pos, neg, out, domain, pc):
    for e, p, n in zip(electron, pos, neg):
        t, de = read_density_file(e)
        _, dp = read_density_file(p)
        _, dn = read_density_file(n)
        plot_slice(dp - de - dn, t, out, domain, "charge_density", pc.charge, pc)

def plot_field(files, out, domain, pc):
    for f in files:
        t, d = read_field_file(f)
        plot_slice(d, t, out, domain, "field", pc.efield, pc)

def plot_hist(data, name, color, sim_time, out, hc, pc, log_y=None):
    log_y = hc.log_y if log_y is None else log_y
    fig, ax = plt.subplots(figsize=(8, 6))
    counts, edges, _ = ax.hist(data, bins=hc.bins, color=color, alpha=0.7)
    if log_y:
        ax.set_yscale("log")
    i = np.argmax(counts)
    peak = 0.5 * (edges[i] + edges[i + 1])
    ax.text(0.95, 0.95, f"Max at {peak:.3e}\nCount: {int(counts[i])}",
            transform=ax.transAxes, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set(title=f"{name} Histogram", xlabel=name, ylabel="Count")
    ax.grid(linestyle="--")
    fig.tight_layout()
    fig.savefig(f"{out}/{name}_hist_{sim_time:.3e}.png", dpi=pc.dpi)
    plt.close(fig)


def plot_weight_hist(weights, sim_time, out, hc, pc, color="purple"):
    """Histogram of the statistical weights of the macro-particles."""
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return
    wmin, wmax = w.min(), w.max()

    # Exact integer sum (Python int, so no float rounding or uint64 overflow)
    total_weight = int(np.asarray(weights, dtype=np.uint64).sum(dtype=object))
    print(f"t = {sim_time:.3e} s: sum of weights = {total_weight} "
          f"({total_weight:.3e}) over {w.size} macro-particles")


    bins = hc.bins

    fig, ax = plt.subplots(figsize=(8, 6))
    counts, edges, _ = ax.hist(w, bins=bins, color=color, alpha=0.7)

    ax.set_xscale("log")
    ax.set_yscale("log")

    i = np.argmax(counts)
    peak = 0.5 * (edges[i] + edges[i + 1])
    ax.text(0.95, 0.95,
            f"Max at {peak:.3e}\nCount: {int(counts[i])}\n"
            f"Range: [{int(wmin)}, {int(wmax)}]\n"
            f"Mean: {w.mean():.3e}\n"
            f"Total weight: {total_weight:.3e}",
            transform=ax.transAxes, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.set(title="Weight Histogram", xlabel="Statistical weight",
           ylabel="Number of macro-particles")
    ax.grid(linestyle="--")
    fig.tight_layout()
    fig.savefig(f"{out}/weight_hist_{sim_time:.3e}.png", dpi=pc.dpi)
    plt.close(fig)


def plot_particles(files, out, domain, pc):
    hist_dir = out + "/histograms"
    for f in files:
        t, p = read_particle_file(f)
        for comp, col in zip(["x", "y", "z"], ["red", "green", "blue"]):
            plot_hist(p[comp], comp, col, t, hist_dir, pc.histograms, pc)
        for comp, col in zip(["vx", "vy", "vz"], ["red", "green", "blue"]):
            plot_hist(p[comp], comp, col, t, hist_dir, pc.histograms, pc, log_y=False)
        for comp, col in zip(["Ex", "Ey", "Ez"], ["red", "green", "blue"]):
            plot_hist(p[comp], comp, col, t, hist_dir, pc.histograms, pc)
        e = get_energy(p["vx"], p["vy"], p["vz"])
        plot_hist(e, "energy", "hotpink", t, hist_dir, pc.histograms, pc)
        plot_weight_hist(p["weight"], t, hist_dir, pc.histograms, pc)
        position_scatter(p, t, out, domain, pc)
        del p

