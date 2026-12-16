#!/usr/bin/env python3
"""Draw the field maps the examples write (examples/field_map.hpp).

Run from the build's examples/ directory:

    python3 plot_field_map.py fluid_reference_state_map.csv
    python3 plot_field_map.py fluid_core_response_map.csv --exaggerate 8 \\
        --field radial_displacement --out response.png

A map is a list of triangles with the fields' values at their corners;
on more than one rank each rank wrote its own file (<file>.<rank>), and
all are read. One panel is drawn for each field (or for those named with
--field), coloured by the field; --exaggerate adds that many times the
displacement the map carries to the positions, with the undeformed
outline of every region drawn beneath. --contours draws that many level
lines of each field. Needs numpy and matplotlib.
"""
import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation


def read(path):
    files = [path] if os.path.exists(path) else []
    files += sorted(glob.glob(path + ".[0-9]*"))
    if not files:
        raise SystemExit(f"no such map: {path}")
    fields, rows = None, []
    for name in files:
        with open(name) as f:
            for line in f:
                if line.startswith("# fields:"):
                    fields = line.split(":", 1)[1].strip().split(",")
                elif not line.startswith("#") and line.strip():
                    rows.append([float(v) if v not in ("nan", "-nan") else np.nan
                                 for v in line.strip().split(",")])
    data = np.array(rows)
    per = 4 + len(fields)
    return fields, data.reshape(len(data), 3, per)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--field", action="append",
                   help="a field to draw (repeatable; default: all)")
    p.add_argument("--exaggerate", type=float, default=0.0,
                   help="times the displacement added to the positions")
    p.add_argument("--contours", type=int, default=0,
                   help="level lines of each field")
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--symmetric", action="store_true",
                   help="colour scale symmetric about zero (diverging map)")
    p.add_argument("--title", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    fields, tri = read(args.file)
    names = args.field or fields
    n = len(names)
    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, 5.2 * rows),
                             squeeze=False)
    xy0 = tri[:, :, 0:2]
    xy = xy0 + args.exaggerate * tri[:, :, 2:4]
    for ax, name in zip(axes.flat, names):
        k = fields.index(name)
        v = tri[:, :, 4 + k]
        keep = ~np.isnan(v).any(axis=1)
        pts = xy[keep].reshape(-1, 2)
        triangles = np.arange(len(pts)).reshape(-1, 3)
        values = v[keep].reshape(-1)
        cmap, vmin, vmax = args.cmap, values.min(), values.max()
        if args.symmetric:
            vmax = np.abs(values).max()
            vmin, cmap = -vmax, "RdBu_r"
        if args.exaggerate:
            # The undeformed regions beneath, as a pale ground.
            base = xy0.reshape(-1, 2)
            ax.tripcolor(Triangulation(base[:, 0], base[:, 1],
                                       np.arange(len(base)).reshape(-1, 3)),
                         np.zeros(len(base)), cmap="Greys", vmin=-4, vmax=1,
                         shading="gouraud", rasterized=True)
        t = Triangulation(pts[:, 0], pts[:, 1], triangles)
        im = ax.tripcolor(t, values, cmap=cmap, vmin=vmin, vmax=vmax,
                          shading="gouraud", rasterized=True)
        if args.contours and vmax > vmin:
            ax.tricontour(t, values, levels=np.linspace(vmin, vmax,
                                                         args.contours + 2)[1:-1],
                          colors="k", linewidths=0.4, alpha=0.6)
        ax.set_aspect("equal")
        ax.set_title(name.replace("_", " "))
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    out = args.out or os.path.splitext(args.file)[0] + ".png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
