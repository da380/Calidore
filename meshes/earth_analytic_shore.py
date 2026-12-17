"""The two-layer Earth refined along the shore of an analytic geography.

    poetry run python earth_analytic_shore.py --out DIR

Writes earth_fluidcore_shore_3d.msh: the fluid core, the mantle and a
buffer of layered_earth.py's two-layer Earth (attributes 1, 2, 3;
boundaries the core's, the surface, the outer sphere), of tetrahedra of
order 2, with the elements fine in a band about the shore of the
geography of examples/analytic_geography.hpp and over its southern ice
sheet. It is the mesh of the example rotating_earth_melting_ice at a
resolution beyond the canned earth_fluidcore_3d.msh:

    rotating_earth_melting_ice -m ../data/earth_fluidcore_shore_3d.msh

The geography is closed forms on the sphere, bumps
h exp(-(d / w)^p / 2) in the angular distance d from a centre; the
shore is the zero of the sea floor's depth. The forms here must stay
those of examples/analytic_geography.hpp (SeaFloorDepth, and the centre
of SouthernIce).

The refinement is common.py's SeaLevelBand, twice: on the angular
distance to the shore (found on a grid of a quarter of a degree) and on
the distance to the sheet's centre. Lengths are in radii.

The canned mesh is coarse (24 thousand elements). A ladder used for the
example, with the elements it gives and what the example needs of 32
ranks at order 3:

    --h 0.135 --coast-size 0.05    24 thousand elements    2 minutes
    --h 0.1   --coast-size 0.03    63 thousand             4 minutes
    --h 0.08  --coast-size 0.02   139 thousand             8 minutes
    --h 0.06  --coast-size 0.015  298 thousand            20 minutes, 72 GB

Options (defaults in brackets; sizes are multiplied by --scale):
  --h            element size on the spheres [0.135].
  --coast-size   element size in the band and over the sheet [0.05, about
                 320 km].
  --coast-width  angular half-width of the band about the shore, radians
                 [0.03].
  --sheet-radius angular radius refined about the sheet's centre, radians
                 [0.35].
  --depth-width  radial half-width of the refined shell about the surface
                 [0.05].
  --gradation    growth of the size beyond the band, size per radian
                 [1.5].
  --buffer       outer radius of the buffer [1.4].
  --name         basename of the output [earth_fluidcore_shore_3d].
"""
import numpy as np
from scipy.spatial import cKDTree
from planetmodel.mesh3d import MeshSpec, Shell, build_layered_mesh

from common import SeaLevelBand, ball_in_buffer_sizing, geometry, parser, report

#: The sheet's centre: colatitude and longitude, radians.
SHEET = (0.75 * np.pi, 1.5 * np.pi)


def bump(lon, lat, colatitude, longitude, width, power, peak):
    """analytic_geography.hpp's Bump, at longitudes and latitudes in
    radians."""
    centre_lat = 0.5 * np.pi - colatitude
    cosine = (np.sin(lat) * np.sin(centre_lat)
              + np.cos(lat) * np.cos(centre_lat) * np.cos(lon - longitude))
    distance = np.arccos(np.clip(cosine, -1.0, 1.0))
    return peak * np.exp(-0.5 * (distance / width) ** power)


def sea_floor_depth(lon, lat):
    """analytic_geography.hpp's SeaFloorDepth, metres."""
    return (4000.0 - bump(lon, lat, 0.0, 0.0, 0.35, 6.0, 6000.0)
            - bump(lon, lat, 0.5 * np.pi, 0.5 * np.pi, 0.45, 4.0, 5000.0)
            - bump(lon, lat, *SHEET, 1.5, 4.0, 4050.0))


def unit(lon, lat):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def shore_distance(lats, lons):
    """The angular distance to the shore at the points of a grid in
    degrees: to the nearest of the shore's points, which are found where
    the depth changes sign between neighbours of a finer grid."""
    fine_lat = np.radians(np.linspace(-90.0, 90.0, 1441))
    fine_lon = np.radians(np.linspace(0.0, 360.0, 2881))
    lon, lat = np.meshgrid(fine_lon, fine_lat)
    depth = sea_floor_depth(lon, lat)
    shore = []
    for axis in (0, 1):
        first = [slice(None), slice(None)]
        second = [slice(None), slice(None)]
        first[axis] = slice(0, -1)
        second[axis] = slice(1, None)
        first, second = tuple(first), tuple(second)
        crossing = depth[first] * depth[second] < 0.0
        t = depth[first][crossing] / (depth[first][crossing]
                                      - depth[second][crossing])
        shore.append(unit(
            lon[first][crossing] + t * (lon[second][crossing]
                                        - lon[first][crossing]),
            lat[first][crossing] + t * (lat[second][crossing]
                                        - lat[first][crossing])))
    grid_lon, grid_lat = np.meshgrid(np.radians(lons), np.radians(lats))
    chord, _ = cKDTree(np.vstack(shore)).query(unit(grid_lon, grid_lat))
    return 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--h", type=float, default=0.135,
                   help="element size on the spheres, in radii (default "
                        "%(default)s; multiplied by --scale)")
    p.add_argument("--coast-size", type=float, default=0.05,
                   help="element size in the band about the shore and over "
                        "the sheet (default %(default)s; multiplied by "
                        "--scale)")
    p.add_argument("--coast-width", type=float, default=0.03,
                   help="angular half-width of the band about the shore, "
                        "radians (default %(default)s)")
    p.add_argument("--sheet-radius", type=float, default=0.35,
                   help="angular radius refined about the sheet's centre, "
                        "radians (default %(default)s)")
    p.add_argument("--depth-width", type=float, default=0.05,
                   help="radial half-width of the refined shell about the "
                        "surface, in radii (default %(default)s)")
    p.add_argument("--gradation", type=float, default=1.5,
                   help="growth of the size beyond the band, size per radian "
                        "(default %(default)s)")
    p.add_argument("--buffer", type=float, default=1.4,
                   help="OUTER RADIUS of the buffer, in radii (default "
                        "%(default)s)")
    p.add_argument("--name", default="earth_fluidcore_shore_3d",
                   help="basename of the output (default %(default)s)")
    args = p.parse_args()

    h = args.scale * args.h
    coast_size = args.scale * args.coast_size
    lats = np.linspace(90.0, -90.0, 721)
    lons = np.linspace(0.0, 360.0, 1441)
    band = dict(size=coast_size, far_size=2.0 * h,
                depth_width=args.depth_width, gradation=args.gradation)
    to_shore = shore_distance(lats, lons)
    grid_lon, grid_lat = np.meshgrid(np.radians(lons), np.radians(lats))
    centre = unit(np.array(SHEET[1]), np.array(0.5 * np.pi - SHEET[0]))
    to_sheet = np.arccos(np.clip(unit(grid_lon, grid_lat) @ centre, -1.0, 1.0))
    refinements = [
        SeaLevelBand(lats, lons, to_shore, band=args.coast_width, **band),
        SeaLevelBand(lats, lons, to_sheet, band=args.sheet_radius, **band),
    ]
    near = float((to_shore < args.coast_width).mean())
    print(f"within {args.coast_width:g} rad of the shore on {near:.1%} of "
          f"the grid; sizes {coast_size:g} -> {2.0 * h:g}")
    meta = {"geography": "examples/analytic_geography.hpp",
            "coast_size": coast_size, "coast_width": args.coast_width,
            "sheet_radius": args.sheet_radius,
            "depth_width": args.depth_width, "gradation": args.gradation}
    spec = MeshSpec(geometry(2), ball_in_buffer_sizing(h, args.buffer),
                    dimension=3, order=2,
                    shells=[Shell(radius=args.buffer, name="buffer")],
                    refinements=refinements, meta=meta)
    report(build_layered_mesh(spec, args.out / f"{args.name}",
                              verbose=args.verbose))


if __name__ == "__main__":
    main()
