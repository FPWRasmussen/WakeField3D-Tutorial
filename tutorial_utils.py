"""Generic plumbing for `tutorial.ipynb`: the figure style, the C_T tables, point grids, the network's input batches and
the training set's farms and query points. The turbines, PyWake, the network and the figures are in the notebook.

The wind blows from the west (270 degrees) throughout, so x runs along the wind and y across it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import oowl
import shapely
import torch
from oowl import boundaries as B
from oowl import layouts as L
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights" / "wakefield3d.pt"
DATA = HERE / "data" / "training_scenes.npz"

warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm, through PyWake, in a plain Jupyter
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "black", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.2, "figure.dpi": 150, "figure.constrained_layout.use": True,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans", "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans:italic",
})

CURVE_WS = np.arange(0.0, 40.01, 0.1).astype(np.float32).astype(float)  # m/s: the C_T tables' speeds


def curve(t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An OOWL turbine's table at `CURVE_WS`: speeds (m/s), power (W) and C_T, the speeds and C_T float32 values as
    in the training data. PyWake and the network get exactly these numbers."""
    return CURVE_WS, t.power(CURVE_WS), t.ct(CURVE_WS).astype(np.float32).astype(float)


@dataclass
class Grid:
    """Points at one height every *step* m around turbines: 3 km upwind, 10 km downwind and 2 km to either side."""
    xs: np.ndarray
    ys: np.ndarray
    points: np.ndarray

    @classmethod
    def around(cls, xy, height, step=200.0):
        xs = np.arange(xy[:, 0].min() - 3000, xy[:, 0].max() + 10000, step)
        ys = np.arange(xy[:, 1].min() - 2000, xy[:, 1].max() + 2000, step)
        x, y = np.meshgrid(xs, ys)
        return cls(xs, ys, np.column_stack([x.ravel(), y.ravel(), np.full(x.size, height)]))


@dataclass
class Row:
    """Points at one height along the line y = *y*, from 3 km in front of the turbines to 10 km behind them, and
    the turbines within half a rotor diameter of the line."""
    x: np.ndarray
    turbines_x: np.ndarray
    points: np.ndarray

    @classmethod
    def along(cls, y, xy, diameter, height, step=20.0):
        x = np.arange(xy[:, 0].min() - 3000, xy[:, 0].max() + 10000, step)
        near = np.sort(xy[np.abs(xy[:, 1] - y) < diameter / 2, 0])
        return cls(x, near, np.column_stack([x, np.full(len(x), y), np.full(len(x), height)]))


# ---------------------------------------------------------------------------------------------------- the network's inputs

def tables_of(turbines) -> tuple[np.ndarray, list]:
    """The turbines' sizes (rotor diameter and hub height, one row each) and their C_T tables (speeds, C_T)."""
    sizes = np.array([[t.rotor_diameter, t.hub_height] for t in turbines], dtype=np.float32)
    return sizes, [(ws.astype(np.float32), ct.astype(np.float32)) for ws, _, ct in map(curve, turbines)]


def scene(xy, kind, turbines, ws, ti, points=None, tables=None, **labels) -> dict:
    """A scene as the network takes it: the turbines' positions `xy` (T, 2) m, their `types` (rotor diameter and
    hub height), the C_T `tables` of *turbines* and each turbine's `table` (its *kind*, an index into *turbines*),
    the flow (`ws` at 100 m, `ti`) and the `points` (P, 3) m. *labels*: `deficit` and `added_ti` at the points.
    *tables*: `tables_of` (*turbines*) made before, for many scenes of the same turbines."""
    kind = np.asarray(kind)
    sizes, tables = tables or tables_of(turbines)
    return {"xy": xy, "types": sizes[kind], "tables": tables, "table": kind, "ws": float(ws), "ti": float(ti),
            "points": points, **labels}


def fit_scaler(scenes) -> dict:
    """The means and standard deviations of the scenes' turbine types and flows (a constant column keeps 1)."""
    types = np.concatenate([np.unique(s["types"], axis=0) for s in scenes])
    flow = np.array([[s["ws"], s["ti"]] for s in scenes])
    spread = lambda v: np.where(v.std(0) < 1e-6, 1.0, v.std(0)).astype(np.float32)
    return {"type_mean": types.mean(0).astype(np.float32), "type_std": spread(types),
            "flow_mean": flow.mean(0).astype(np.float32), "flow_std": spread(flow)}


def make_batch(scenes, scaler) -> dict:
    """Scenes as one batch of tensors: the turbines and points of all scenes stacked, with each one's scene in
    `turbine_sample` and `point_sample`, the types and flows standardised by *scaler*, the C_T tables padded
    with zeros to the longest (`curve_count` speeds each) and each turbine's table in `turbine_curve`."""
    f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
    types = np.concatenate([s["types"] for s in scenes])
    flow = np.array([[s["ws"], s["ti"]] for s in scenes])
    tables = [table for s in scenes for table in s["tables"]]
    width = max(len(ws) for ws, _ in tables)
    pad = lambda v: np.pad(v, (0, width - len(v)))
    first = np.cumsum([0] + [len(s["tables"]) for s in scenes])[:-1]
    batch = {
        "turbine_xy": f32(np.concatenate([s["xy"] for s in scenes])), "diameter": f32(types[:, 0]),
        "hub": f32(types[:, 1]), "types": f32((types - scaler["type_mean"]) / scaler["type_std"]),
        "turbine_sample": torch.as_tensor(np.repeat(np.arange(len(scenes)), [len(s["xy"]) for s in scenes])),
        "points": f32(np.concatenate([s["points"] for s in scenes])),
        "point_sample": torch.as_tensor(np.repeat(np.arange(len(scenes)), [len(s["points"]) for s in scenes])),
        "flow": f32((flow - scaler["flow_mean"]) / scaler["flow_std"]), "ws": f32(flow[:, 0]),
        "curve_ws": f32([pad(ws) for ws, _ in tables]), "curve_ct": f32([pad(ct) for _, ct in tables]),
        "curve_count": torch.as_tensor([len(ws) for ws, _ in tables]),
        "turbine_curve": torch.as_tensor(np.concatenate([f + np.asarray(s["table"]) for f, s in zip(first, scenes)])),
    }
    if scenes[0].get("deficit") is not None:
        batch["deficit"] = f32(np.concatenate([s["deficit"] for s in scenes]))
        batch["added_ti"] = f32(np.concatenate([s["added_ti"] for s in scenes]))
    return batch


def rows_of(data, turbines) -> list[dict]:
    """A training set (`make_dataset`'s arrays, or `np.load(DATA)`) as rows, one per flow: a `scene` with its
    labelled points, and the scene's number in `number` (each scene has two flows). Every array is read once (an
    npz file unpacks an array at each access) and the rows share them and the C_T tables."""
    data = {key: data[key] for key in ("turbine_count", "turbine_xy", "turbine_kind", "row_scene", "flow", "points",
                                       "deficit", "added_ti")}
    starts = np.concatenate([[0], np.cumsum(data["turbine_count"])])
    xy, kind, tables = data["turbine_xy"], data["turbine_kind"], tables_of(turbines)
    return [scene(xy[starts[i]:starts[i + 1]], kind[starts[i]:starts[i + 1]], turbines, *data["flow"][k],
                  data["points"][k], tables, deficit=data["deficit"][k], added_ti=data["added_ti"][k])
            | {"number": int(i)} for k, i in enumerate(data["row_scene"])]


# ---------------------------------------------------------------------------------------------------- making training data

SHARES = (0.25, 0.25, 0.25, 0.125, 0.125)  # box, wake corridor, around the second farm, blockage zone, near turbines


def draw_points(rng, n, rings, xy, diameter, hub) -> np.ndarray:
    """Query points (n, 3) m of five kinds (`SHARES`): the box around everything, the wake corridor behind the
    first farm, around the second farm, the blockage zone in front of the first, and near turbines. None inside a
    farm. Heights uniform from 20 m to the highest blade tip (at least 250 m), near turbines within one diameter of
    the hub. *rings*: the farms' outlines, upwind first."""
    farms = shapely.union_all([shapely.Polygon(r) for r in rings])
    second = shapely.Polygon(rings[-1]).buffer(3000.0)
    every = np.vstack(rings)
    x0, x1 = every[:, 0].min() - 5000.0, every[:, 0].max() + 20000.0
    y0, y1 = every[:, 1].min() - 5000.0, every[:, 1].max() + 5000.0
    fx0, fy0, fx1, fy1 = shapely.Polygon(rings[0]).bounds
    sx0, sy0, sx1, sy1 = second.bounds
    z_top = max(250.0, float((hub + diameter / 2).max()))
    z = lambda m: rng.uniform(20.0, z_top, m)

    def candidates(kind, m):
        if kind == 0:
            return np.column_stack([rng.uniform(x0, x1, m), rng.uniform(y0, y1, m), z(m)])
        if kind == 1:
            return np.column_stack([rng.uniform(fx1, x1, m), rng.uniform(fy0 - 2000, fy1 + 2000, m), z(m)])
        if kind == 2:
            p = np.column_stack([rng.uniform(sx0, sx1, m), rng.uniform(sy0, sy1, m), z(m)])
            return p[shapely.contains_xy(second, p[:, 0], p[:, 1])]
        if kind == 3:
            return np.column_stack([fx0 - 3000.0 * rng.random(m), rng.uniform(fy0, fy1, m), z(m)])
        which = rng.integers(0, len(xy), m)  # near turbines, denser close to the rotor
        d = diameter[which]
        along = -2.0 + 12.0 * rng.random(m) ** 2
        return np.column_stack([xy[which, 0] + along * d, xy[which, 1] + rng.uniform(-2, 2, m) * d,
                                np.clip(hub[which] + rng.uniform(-1, 1, m) * d, 20.0, z_top)])

    counts = [round(s * n) for s in SHARES[:-1]]
    counts.append(n - sum(counts))
    points = []
    for kind, m in enumerate(counts):
        found = np.empty((0, 3))
        while len(found) < m:
            p = candidates(kind, 2 * m)
            found = np.vstack([found, p[~shapely.contains_xy(farms, p[:, 0], p[:, 1])]])
        points.append(found[:m])
    return np.vstack(points)


def random_farms(r, seed, turbines) -> tuple[np.ndarray, np.ndarray, list]:
    """Two random OOWL farms, the second 3 to 15 km behind the first: each a random outline, layout recipe (grid,
    Poisson disc or sunflower), turbine of *turbines*, 5 to 30 turbines and 4 to 9 rotor diameters between them.
    Returns the turbines' positions, their kind (index into *turbines*) and the two outlines."""
    xys, kinds, rings = [], [], []
    for f in range(2):
        kind = int(r.integers(len(turbines)))
        recipe = (L.Grid, L.PoissonDisc, L.Sunflower)[int(r.integers(3))]
        farm = oowl.Sampler(B.OffshorePolygon(seed=seed + f), recipe(n_turbines=int(r.integers(5, 31)), seed=seed + f),
                            density={"minimum_spacing": r.uniform(4, 9) * turbines[kind].rotor_diameter}).sample()[0]
        xy, ring = np.column_stack([farm.x, farm.y]), np.asarray(farm.boundary.geometry.exterior.coords)
        if f:  # behind the first farm, shifted across the wind
            shift = [rings[0][:, 0].max() - ring[:, 0].min() + r.uniform(3000, 15000),
                     rings[0][:, 1].mean() - ring[:, 1].mean() + r.uniform(-5000, 5000)]
            xy, ring = xy + shift, ring + shift
        xys.append(xy)
        kinds.append(np.full(len(xy), kind))
        rings.append(ring)
    return np.vstack(xys), np.concatenate(kinds), rings


def make_dataset(n_scenes, seed, turbines, labels) -> dict:
    """*n_scenes* scenes of two `random_farms`, each with two flows (wind speed at 100 m from 4 to 16 m/s, ambient
    TI from 0.04 to 0.12) of 512 `draw_points` labelled by *labels* (xy, kind, points, ws, ti) -> (deficit,
    added TI), as arrays."""
    size = np.array([[t.rotor_diameter, t.hub_height] for t in turbines])
    xys, kinds, rows = [], [], []
    for i in tqdm(range(n_scenes), desc="labelling scenes with PyWake", unit="scene"):
        s = 1000 * seed + 2 * i
        r = np.random.default_rng(s)
        xy, kind, rings = random_farms(r, s, turbines)
        xys.append(xy)
        kinds.append(kind)
        for _ in range(2):
            ws, ti = r.uniform(4, 16), r.uniform(0.04, 0.12)
            p = draw_points(r, 512, rings, xy, size[kind, 0], size[kind, 1])
            rows.append((i, ws, ti, p, *labels(xy, kind, p, ws, ti)))
    return {"turbine_xy": np.concatenate(xys).astype(np.float32), "turbine_kind": np.concatenate(kinds),
            "turbine_count": np.array([len(v) for v in xys]), "row_scene": np.array([r[0] for r in rows]),
            "flow": np.array([r[1:3] for r in rows], dtype=np.float32),
            "points": np.stack([r[3] for r in rows]).astype(np.float32),
            "deficit": np.stack([r[4] for r in rows]).astype(np.float32),
            "added_ti": np.stack([r[5] for r in rows]).astype(np.float32)}
