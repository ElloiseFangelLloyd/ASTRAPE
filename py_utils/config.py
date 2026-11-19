from dataclasses import dataclass, field, fields, is_dataclass
import tomllib

LENGTH_UNITS = {"m": 1.0, "mm": 1e3, "cm": 1e2, "km": 1e-3}


@dataclass
class SliceCfg:
    cmap: str = "viridis"
    vmin: float | None = None       # None -> autoscale
    vmax: float | None = None
    log: bool = False               # LogNorm; non-positive cells are masked
    mask_empty: bool = False        # log scale only: True -> blank cells <= 0,
                                    # False -> fill them with the colourbar minimum
    symmetric: bool = False         # force vmin = -vmax (diverging data)
    linthresh: float | None = None  # set -> symmetric-log scale; excludes log
    length_unit: str | None = None  # None -> [postprocessing].length_unit
    figsize: tuple = (10, 15)
    label: str = ""
    slice_index: int | None = None  # None -> centre of y


@dataclass
class HistCfg:
    bins: int = 200
    log_y: bool = True


@dataclass
class ScatterCfg:
    figsize: tuple = (16, 10)
    marker_size: float = 0.1
    alpha: float = 0.5
    color: str = "blue"
    length_unit: str | None = None  # None -> [postprocessing].length_unit
    max_points: int | None = None   # None -> plot every particle
    elev: float = 30.0              # matplotlib's default view angle
    azim: float = -60.0
    equal_aspect: bool = False      # True -> box proportional to the domain
    label_size: int | None = None   # None -> use [postprocessing].label_size
    tick_size: int | None = None


@dataclass
class TransportCfg:
    # Time window [s] over which the swarm is assumed to be in the
    # hydrodynamic (steady-state) regime. Transport data is extracted only
    # from this window.
    t_min: float | None = None      # None -> t_end * relax_fraction
    t_max: float | None = None      # None -> last output time
    relax_fraction: float = 0.5     # used only when t_min is None
    n_blocks: int = 10              # blocks for the block-averaged error bars


def _slice(**kw):
    return field(default_factory=lambda: SliceCfg(**kw))


@dataclass
class PlotConfig:
    dpi: int = 400
    length_unit: str = "m"
    label_size: int = 20
    tick_size: int = 16
    density_electron: SliceCfg = _slice(cmap="plasma", log=True, vmin=1e8, vmax=1e12,
                                        label="Number density [per m³]")
    density_pos: SliceCfg = _slice(cmap="inferno", log=True, vmin=1e8, vmax=1e12,
                                   label="Number density [per m³]")
    density_neg: SliceCfg = _slice(cmap="viridis", log=True, vmin=1e8, vmax=1e12,
                                   label="Number density [per m³]")
    charge: SliceCfg = _slice(cmap="Spectral", vmin=-2e16, vmax=2e16,
                              symmetric=True, figsize=(10, 20), label="Net charge density [m$^{-3}$]")
    efield: SliceCfg = _slice(cmap="plasma", vmin=0, vmax=950,
                              label="Electric field magnitude [V/m]")
    histograms: HistCfg = field(default_factory=HistCfg)
    scatter: ScatterCfg = field(default_factory=ScatterCfg)
    transport: TransportCfg = field(default_factory=TransportCfg)

    @classmethod
    def from_toml(cls, filename):
        with open(filename, "rb") as f:
            cfg = tomllib.load(f)
        pc = cls()
        _overlay(pc, cfg.get("postprocessing", {}), "postprocessing")
        return pc


def _overlay(obj, data, path):
    valid = {f.name for f in fields(obj)}
    for key, val in data.items():
        if key not in valid:
            raise ValueError(f"Unknown key '{key}' in [{path}]. Valid: {sorted(valid)}")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            _overlay(cur, val, f"{path}.{key}")
        else:
            setattr(obj, key, tuple(val) if isinstance(cur, tuple) else val)

@dataclass
class SimulationDomain:
    dx: float
    xmax: int
    ymax: int
    zmax: int
    xmin: int = 0
    ymin: int = 0
    zmin: int = 0

    @classmethod
    def from_toml(cls, filename):
        with open(filename, "rb") as f:
            cfg = tomllib.load(f)

        grid = cfg["grid"]

        return cls(
            dx=grid["grid_delta"],
            xmax=grid["sizex"],
            ymax=grid["sizey"],
            zmax=grid["sizez"],
        )