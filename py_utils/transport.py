"""
Swarm transport data for fluid streamer models.

Reads the per-timestep swarm file written by the simulation
(output/particle_data.txt) and extracts the electron transport coefficients
and rate coefficients for the applied reduced field E/N, i.e. one row of the
lookup tables used as input to fluid (drift-diffusion / higher-order) streamer
models.

Definitions follow the usual swarm conventions (Robson, White, Dujko et al.;
see e.g. Dujko et al. 2011-2013, Simonovic et al. 2024). L denotes the
direction of electron drift (opposite to E), T the two perpendicular
directions.

Flux quantities (time averages over the steady-state window):
    W      = < v_L >
    D_L    = < r_L v_L > - < r_L >< v_L >
    D_T    = < r_T v_T > - < r_T >< v_T >        (averaged over both T axes)

Bulk quantities (time derivatives over the steady-state window):
    W*     = d< r_L >/dt
    D_L*   = 1/2 d/dt ( < r_L^2 > - < r_L >^2 )
    D_T*   = 1/2 d/dt ( < r_T^2 > - < r_T >^2 )
    nu_eff = d ln N / dt                          (N = physical electron number)

Collision frequencies from the weighted event counters:
    nu_X   = sum(events_X) / integral(N dt)       X = ionisation, photoion., attachment
    k_X    = nu_X / N_gas                          (rate coefficient)
    alpha  = nu_ion / W,  eta = nu_att / W         (given with both flux W and bulk W*)

Which set a fluid model needs depends on the model. For the classical first
order (drift-diffusion) model it is commonly recommended to use bulk
coefficients (Dujko et al.); higher order models use flux data plus rate
coefficients. Both are written out, so the choice is left to the user.

Error bars are block-averaging standard errors: the window is cut into
n_blocks contiguous blocks, every quantity (including derived ratios) is
recomputed per block, and err = std(blocks) / sqrt(n_blocks). This assumes
the blocks are statistically independent, i.e. longer than the correlation
time of the swarm.

It is the user's responsibility that the run is a valid swarm experiment
(space charge negligible, no boundary losses, constant field, swarm relaxed
inside the chosen window).
"""

import os
import tomllib
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOWNSEND = 1e-21  # V m^2

AXES = "xyz"


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def read_swarm_file(path):
    """Return {column_name: np.ndarray} from the whitespace separated swarm file.

    Rows with the wrong number of columns (e.g. a truncated last line from a
    job that was killed) are skipped.
    """
    with open(path) as f:
        header = f.readline().split()
        rows, skipped = [], 0
        for line in f:
            parts = line.split()
            if len(parts) != len(header):
                skipped += 1
                continue
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                skipped += 1
    if skipped:
        warnings.warn(f"{path}: skipped {skipped} malformed row(s).")
    if not rows:
        raise ValueError(f"{path}: no data rows found.")
    data = np.asarray(rows)
    cols = {name: data[:, i] for i, name in enumerate(header)}

    # The simulation may emit identical times if a step had zero length;
    # keep strictly increasing times only.
    t = cols["t"]
    keep = np.concatenate(([True], np.diff(t) > 0))
    if not keep.all():
        warnings.warn(f"{path}: dropped {np.count_nonzero(~keep)} row(s) with non-increasing time.")
        cols = {k: v[keep] for k, v in cols.items()}
    return cols


def read_physics(config_file):
    """Background field vector [V/m] and gas number density [m^-3] from the toml."""
    with open(config_file, "rb") as f:
        cfg = tomllib.load(f)
    phys = cfg["physics"]
    E = np.array([float(phys[f"background_field_{c}"]) for c in AXES])
    n_gas = float(phys["n_amb"])
    return E, n_gas


# --------------------------------------------------------------------------
# Time series in the drift frame
# --------------------------------------------------------------------------

def build_series(cols, E):
    """Project the raw swarm moments onto longitudinal / transverse directions."""
    nonzero = np.flatnonzero(E != 0.0)
    if len(nonzero) != 1:
        raise ValueError(
            "Transport postprocessing needs the background field along a single "
            f"coordinate axis (got E = {E} V/m): the swarm file only stores the "
            "diagonal moments <x2>, <x vx>, ... so off-axis tensors cannot be rotated.")
    a = nonzero[0]
    s = -np.sign(E[a])  # electrons drift against E
    L = AXES[a]
    T = [c for c in AXES if c != L]

    def var(c):
        return cols[f"<{c}2>"] - cols[f"<{c}>"] ** 2

    def cov(c):
        return cols[f"<{c}v{c}>"] - cols[f"<{c}>"] * cols[f"<v{c}>"]

    notes = []
    if "Nw" in cols:
        N = cols["Nw"]
    else:
        N = cols["N"]
        notes.append("No 'Nw' column (old output format): using the macro-particle count N. "
                     "nu_eff from d lnN/dt is only correct if all weights are 1 (no resampling).")

    if "ionised_w" in cols:
        c_ion = cols["ionised_w"]
        c_photo = cols["photoionised_w"]
        c_att = cols["attached_w"]
    else:
        c_ion = cols["generated"]
        c_photo = np.full_like(c_ion, np.nan)
        c_att = cols["attached"]
        notes.append("No weighted counters (old output format): ionisation rate uses the "
                     "unweighted 'generated' counter, which ALSO includes photoionisation; "
                     "rates are only correct if all weights are equal.")

    # Old output wrote <x2> etc. in fixed point with 6 decimals; detect that.
    x2 = cols[f"<{L}2>"]
    if np.allclose(x2 * 1e6, np.round(x2 * 1e6), rtol=0, atol=1e-9):
        notes.append(f"<{L}> and <{L}2> appear to be rounded to 6 decimals (old output format): "
                     "bulk drift velocity, all diffusion coefficients and the bulk alpha/eta "
                     "are NOT meaningful.")

    return dict(
        t=cols["t"],
        N=N,
        lnN=np.log(N),
        eps=cols["<e>"],
        rL=s * cols[f"<{L}>"],
        vL=s * cols[f"<v{L}>"],
        varL=var(L),
        varT=0.5 * (var(T[0]) + var(T[1])),
        covL=cov(L),
        covT=0.5 * (cov(T[0]) + cov(T[1])),
        c_ion=c_ion,
        c_photo=c_photo,
        c_att=c_att,
        axis=L,
        notes=notes,
    )


# --------------------------------------------------------------------------
# Estimators on a contiguous index range
# --------------------------------------------------------------------------

def _tavg(t, y):
    return np.trapezoid(y, t) / (t[-1] - t[0])


def _slope(t, y):
    # Centre t for numerical conditioning
    return np.polyfit(t - t.mean(), y, 1)[0]


def _rate(t, N, counts):
    """Events in (t_{i-1}, t_i] are stored on row i -> skip the first row."""
    exposure = np.sum(0.5 * (N[1:] + N[:-1]) * np.diff(t))
    return np.sum(counts[1:]) / exposure


def raw_estimates(s, idx):
    t = s["t"][idx]
    N = s["N"][idx]
    return dict(
        eps=_tavg(t, s["eps"][idx]),
        W_flux=_tavg(t, s["vL"][idx]),
        DL_flux=_tavg(t, s["covL"][idx]),
        DT_flux=_tavg(t, s["covT"][idx]),
        W_bulk=_slope(t, s["rL"][idx]),
        DL_bulk=0.5 * _slope(t, s["varL"][idx]),
        DT_bulk=0.5 * _slope(t, s["varT"][idx]),
        nu_eff_bulk=_slope(t, s["lnN"][idx]),
        nu_ion=_rate(t, N, s["c_ion"][idx]),
        nu_photo=_rate(t, N, s["c_photo"][idx]),
        nu_att=_rate(t, N, s["c_att"][idx]),
    )


# (key, unit, description) in output order
QUANTITIES = [
    ("E_N",            "Td",          "Reduced field E/N"),
    ("E",              "V/m",         "Field magnitude |E|"),
    ("N_gas",          "m^-3",        "Gas number density"),
    ("mean_energy",    "eV",          "Mean electron energy"),
    ("W_flux",         "m/s",         "Flux drift velocity <v_L>"),
    ("W_bulk",         "m/s",         "Bulk drift velocity d<r_L>/dt"),
    ("mu_flux",        "m^2/(V s)",   "Flux mobility W/|E|"),
    ("mu_bulk",        "m^2/(V s)",   "Bulk mobility W*/|E|"),
    ("muN_flux",       "1/(V m s)",   "Reduced flux mobility mu*N"),
    ("muN_bulk",       "1/(V m s)",   "Reduced bulk mobility mu*N"),
    ("DL_flux",        "m^2/s",       "Longitudinal flux diffusion coefficient"),
    ("DT_flux",        "m^2/s",       "Transverse flux diffusion coefficient"),
    ("DL_bulk",        "m^2/s",       "Longitudinal bulk diffusion coefficient"),
    ("DT_bulk",        "m^2/s",       "Transverse bulk diffusion coefficient"),
    ("NDL_flux",       "1/(m s)",     "Reduced longitudinal flux diffusion N*D_L"),
    ("NDT_flux",       "1/(m s)",     "Reduced transverse flux diffusion N*D_T"),
    ("NDL_bulk",       "1/(m s)",     "Reduced longitudinal bulk diffusion N*D_L*"),
    ("NDT_bulk",       "1/(m s)",     "Reduced transverse bulk diffusion N*D_T*"),
    ("nu_ion",         "1/s",         "Impact ionisation collision frequency"),
    ("nu_photo",       "1/s",         "Photoionisation frequency (MC photoionisation model)"),
    ("nu_att",         "1/s",         "Attachment collision frequency"),
    ("nu_eff_counted", "1/s",         "Net production nu_ion + nu_photo - nu_att (counters)"),
    ("nu_eff_bulk",    "1/s",         "Net production d ln N/dt (population; incl. boundary losses)"),
    ("k_ion",          "m^3/s",       "Ionisation rate coefficient nu_ion/N_gas"),
    ("k_att",          "m^3/s",       "Attachment rate coefficient nu_att/N_gas"),
    ("k_eff",          "m^3/s",       "Effective ionisation rate coefficient (k_ion - k_att)"),
    ("alpha_flux",     "1/m",         "Townsend ionisation coefficient nu_ion/W"),
    ("alpha_bulk",     "1/m",         "Townsend ionisation coefficient nu_ion/W*"),
    ("eta_flux",       "1/m",         "Attachment coefficient nu_att/W"),
    ("eta_bulk",       "1/m",         "Attachment coefficient nu_att/W*"),
    ("alphaN_flux",    "m^2",         "Reduced ionisation coefficient alpha/N (flux W)"),
    ("alphaN_bulk",    "m^2",         "Reduced ionisation coefficient alpha/N (bulk W*)"),
    ("etaN_flux",      "m^2",         "Reduced attachment coefficient eta/N (flux W)"),
    ("etaN_bulk",      "m^2",         "Reduced attachment coefficient eta/N (bulk W*)"),
    ("alpha_eff_flux", "1/m",         "Effective ionisation coefficient alpha - eta (flux W)"),
    ("alpha_eff_bulk", "1/m",         "Effective ionisation coefficient alpha - eta (bulk W*)"),
]
UNITS = {k: u for k, u, _ in QUANTITIES}


def derived(r, E_mag, n_gas):
    with np.errstate(divide="ignore", invalid="ignore"):
        q = dict(
            E_N=E_mag / n_gas / TOWNSEND,
            E=E_mag,
            N_gas=n_gas,
            mean_energy=r["eps"],
            W_flux=r["W_flux"],
            W_bulk=r["W_bulk"],
            mu_flux=r["W_flux"] / E_mag,
            mu_bulk=r["W_bulk"] / E_mag,
            DL_flux=r["DL_flux"],
            DT_flux=r["DT_flux"],
            DL_bulk=r["DL_bulk"],
            DT_bulk=r["DT_bulk"],
            nu_ion=r["nu_ion"],
            nu_photo=r["nu_photo"],
            nu_att=r["nu_att"],
            nu_eff_counted=r["nu_ion"] + np.nan_to_num(r["nu_photo"]) - r["nu_att"],
            nu_eff_bulk=r["nu_eff_bulk"],
            k_ion=r["nu_ion"] / n_gas,
            k_att=r["nu_att"] / n_gas,
            k_eff=(r["nu_ion"] - r["nu_att"]) / n_gas,
        )
        for kind in ("flux", "bulk"):
            W = r[f"W_{kind}"]
            q[f"muN_{kind}"] = q[f"mu_{kind}"] * n_gas
            q[f"NDL_{kind}"] = n_gas * r[f"DL_{kind}"]
            q[f"NDT_{kind}"] = n_gas * r[f"DT_{kind}"]
            q[f"alpha_{kind}"] = r["nu_ion"] / W
            q[f"eta_{kind}"] = r["nu_att"] / W
            q[f"alphaN_{kind}"] = q[f"alpha_{kind}"] / n_gas
            q[f"etaN_{kind}"] = q[f"eta_{kind}"] / n_gas
            q[f"alpha_eff_{kind}"] = q[f"alpha_{kind}"] - q[f"eta_{kind}"]
    return q


def block_ranges(idx, n_blocks):
    """Contiguous blocks that share their boundary row, so the time intervals
    of the blocks exactly partition the window."""
    edges = np.linspace(0, len(idx) - 1, n_blocks + 1).astype(int)
    return [idx[edges[k]:edges[k + 1] + 1] for k in range(n_blocks)]


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def select_window(t, tc):
    t_min = tc.t_min if tc.t_min is not None else t[-1] * tc.relax_fraction
    t_max = tc.t_max if tc.t_max is not None else t[-1]
    idx = np.flatnonzero((t >= t_min) & (t <= t_max))
    return idx, t_min, t_max


def compute_transport(swarm_file, config_file, out, pc):
    tc = pc.transport
    outdir = os.path.join(out, "transport")
    os.makedirs(outdir, exist_ok=True)

    cols = read_swarm_file(swarm_file)
    E, n_gas = read_physics(config_file)
    E_mag = float(np.linalg.norm(E))
    s = build_series(cols, E)
    notes = list(s["notes"])

    idx, t_min, t_max = select_window(s["t"], tc)
    n_blocks = tc.n_blocks
    min_rows_per_block = 4
    if len(idx) < 2 * min_rows_per_block:
        raise ValueError(f"Only {len(idx)} output rows in the window [{t_min:.3e}, {t_max:.3e}] s; "
                         "need a longer run or a wider [postprocessing.transport] window.")
    if len(idx) < n_blocks * min_rows_per_block:
        n_blocks = max(2, len(idx) // min_rows_per_block)
        notes.append(f"Too few rows for {tc.n_blocks} blocks; using {n_blocks}.")

    value = derived(raw_estimates(s, idx), E_mag, n_gas)
    blocks = [derived(raw_estimates(s, b), E_mag, n_gas) for b in block_ranges(idx, n_blocks)]
    err = {k: np.std([b[k] for b in blocks], ddof=1) / np.sqrt(n_blocks) for k in value}
    for k in ("E_N", "E", "N_gas"):  # inputs, not estimates
        err[k] = 0.0

    notes += sanity_checks(s, idx, value, err)

    for n in notes:
        print(f"[transport] WARNING: {n}")

    write_summary(os.path.join(outdir, "transport_summary.txt"), value, err, notes,
                  swarm_file, config_file, s, idx, t_min, t_max, n_blocks)
    write_csv(os.path.join(outdir, "transport_data.csv"), value, err)
    plot_timeseries(os.path.join(outdir, "transport_timeseries.png"), s, idx, value, pc)

    print(f"[transport] E/N = {value['E_N']:.1f} Td: <eps> = {value['mean_energy']:.3f} eV, "
          f"W = {value['W_flux']:.4e} (flux) / {value['W_bulk']:.4e} (bulk) m/s, "
          f"alpha/N = {value['alphaN_bulk']:.3e} m^2, eta/N = {value['etaN_bulk']:.3e} m^2")
    print(f"[transport] Wrote {outdir}/transport_summary.txt and transport_data.csv")
    return value, err


def sanity_checks(s, idx, value, err):
    notes = []

    # Relaxation: compare first and second half of the window
    half = len(idx) // 2
    first = raw_estimates(s, idx[:half + 1])
    second = raw_estimates(s, idx[half:])
    for key, label in (("eps", "mean energy"), ("W_flux", "flux drift velocity")):
        a, b = first[key], second[key]
        rel = abs(b - a) / max(abs(b), 1e-300)
        if rel > 0.02:
            notes.append(f"{label} changes by {100 * rel:.1f}% between the first and second half "
                         "of the window: the swarm may not be relaxed (increase t_min).")

    # Counted vs. population growth: differ by boundary losses / missing counters
    c, p = value["nu_eff_counted"], value["nu_eff_bulk"]
    tol = 3 * np.hypot(err["nu_eff_counted"], err["nu_eff_bulk"])
    scale = max(abs(c), abs(p), 1e-300)
    if abs(c - p) > max(tol, 0.05 * scale):
        notes.append(f"nu_eff from counters ({c:.3e} 1/s) and from d lnN/dt ({p:.3e} 1/s) disagree: "
                     "check for electrons leaving the domain, resampling losses, or old-format counters.")

    if np.any(s["N"][idx] < 1e4):
        notes.append("Fewer than 1e4 physical electrons in part of the window: statistics may be poor.")
    return notes


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def write_summary(path, value, err, notes, swarm_file, config_file, s, idx, t_min, t_max, n_blocks):
    t = s["t"]
    with open(path, "w") as f:
        f.write("# Electron swarm transport data\n")
        f.write(f"# swarm file : {os.path.abspath(swarm_file)}\n")
        f.write(f"# config     : {os.path.abspath(config_file)}\n")
        f.write(f"# drift axis : {s['axis']} (L = along electron drift, T = perpendicular)\n")
        f.write(f"# window     : [{t_min:.6e}, {t_max:.6e}] s requested, "
                f"[{t[idx[0]]:.6e}, {t[idx[-1]]:.6e}] s used, {len(idx)} rows, "
                f"{n_blocks} blocks for errors\n")
        f.write(f"# N_e        : {s['N'][idx[0]]:.4e} -> {s['N'][idx[-1]]:.4e}\n")
        for n in notes:
            f.write(f"# WARNING    : {n}\n")
        f.write("#\n")
        f.write(f"{'quantity':<16} {'value':>14} {'std_err':>12} {'rel_err':>9}  {'unit':<11} description\n")
        for key, unit, desc in QUANTITIES:
            v, e = value[key], err[key]
            rel = abs(e / v) if np.isfinite(v) and v != 0 else np.nan
            f.write(f"{key:<16} {v:>14.6e} {e:>12.4e} {rel:>9.2%}  {unit:<11} {desc}\n")


def write_csv(path, value, err):
    """One header line + one data line: concatenate these across runs at
    different E/N (e.g. `tail -n +2`) to build a fluid-model lookup table."""
    keys = [k for k, _, _ in QUANTITIES]
    header = []
    row = []
    for k in keys:
        header += [f"{k} [{UNITS[k]}]", f"{k}_err"]
        row += [f"{value[k]:.8e}", f"{err[k]:.4e}"]
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        f.write(",".join(row) + "\n")


def plot_timeseries(path, s, idx, value, pc):
    t = s["t"]
    tw = t[idx]
    tn = 1e9  # plot in ns
    fig, axs = plt.subplots(3, 2, figsize=(14, 13), sharex=True)
    axs = axs.ravel()

    def shade(ax):
        ax.axvspan(tw[0] * tn, tw[-1] * tn, color="grey", alpha=0.15, lw=0)
        ax.grid(ls="--", alpha=0.5)

    def fitline(ax, y, slope, **kw):
        tm = tw.mean()
        b = np.polyfit(tw - tm, y[idx], 1)[1]  # intercept at centred time
        ax.plot(tw * tn, b + slope * (tw - tm), **kw)

    ax = axs[0]
    ax.plot(t * tn, s["lnN"], color="k", lw=1)
    fitline(ax, s["lnN"], value["nu_eff_bulk"], color="C3", ls="--",
            label=fr"$\nu_\mathrm{{eff}}$ = {value['nu_eff_bulk']:.3e} s$^{{-1}}$")
    ax.set_ylabel(r"$\ln N_e$")

    ax = axs[1]
    ax.plot(t * tn, s["eps"], color="k", lw=1)
    ax.hlines(value["mean_energy"], tw[0] * tn, tw[-1] * tn, color="C3", ls="--",
              label=fr"$\langle\varepsilon\rangle$ = {value['mean_energy']:.3f} eV")
    ax.set_ylabel("Mean energy [eV]")

    ax = axs[2]
    ax.plot(t * tn, s["rL"], color="k", lw=1)
    fitline(ax, s["rL"], value["W_bulk"], color="C3", ls="--",
            label=fr"$W^*$ = {value['W_bulk']:.4e} m/s")
    ax.set_ylabel(r"$\langle r_L \rangle$ [m]")

    ax = axs[3]
    ax.plot(t * tn, s["varL"], color="C0", lw=1, label=r"$\sigma_L^2$")
    ax.plot(t * tn, s["varT"], color="C1", lw=1, label=r"$\sigma_T^2$")
    fitline(ax, s["varL"], 2 * value["DL_bulk"], color="C0", ls="--",
            label=fr"$D_L^*$ = {value['DL_bulk']:.3e} m$^2$/s")
    fitline(ax, s["varT"], 2 * value["DT_bulk"], color="C1", ls="--",
            label=fr"$D_T^*$ = {value['DT_bulk']:.3e} m$^2$/s")
    ax.set_ylabel(r"Spatial variance [m$^2$]")

    ax = axs[4]
    ax.plot(t * tn, s["vL"], color="k", lw=0.8, alpha=0.7)
    ax.hlines(value["W_flux"], tw[0] * tn, tw[-1] * tn, color="C3", ls="--",
              label=fr"$W$ = {value['W_flux']:.4e} m/s")
    ax.hlines(value["W_bulk"], tw[0] * tn, tw[-1] * tn, color="C2", ls=":",
              label=fr"$W^*$ = {value['W_bulk']:.4e} m/s")
    ax.set_ylabel(r"$\langle v_L \rangle$ [m/s]")

    ax = axs[5]
    dt = np.diff(t)
    Nmid = 0.5 * (s["N"][1:] + s["N"][:-1])
    for key, lab, col in (("c_ion", "ionisation", "C0"), ("c_photo", "photoionisation", "C2"),
                          ("c_att", "attachment", "C3")):
        c = s[key][1:]
        if np.all(np.isnan(c)):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            nu = c / (Nmid * dt)
        ax.plot(t[1:] * tn, nu, color=col, lw=0.6, alpha=0.6)
        name = {"c_ion": "nu_ion", "c_photo": "nu_photo", "c_att": "nu_att"}[key]
        ax.hlines(value[name], tw[0] * tn, tw[-1] * tn, color=col, ls="--",
                  label=fr"{lab}: {value[name]:.3e} s$^{{-1}}$")
    if np.any(s["c_ion"] > 0):
        ax.set_yscale("log")
    ax.set_ylabel(r"Collision frequency [s$^{-1}$]")

    for ax in axs:
        shade(ax)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=10, loc="best")
    for ax in axs[4:]:
        ax.set_xlabel("t [ns]")
    fig.suptitle(f"Swarm transport, E/N = {value['E_N']:.1f} Td  (shaded: averaging window)")
    fig.tight_layout()
    fig.savefig(path, dpi=pc.dpi)
    plt.close(fig)
