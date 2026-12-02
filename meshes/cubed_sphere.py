"""The unit ball in a buffer shell as a cubed sphere: a mesh of hexahedra.

The mesh is made by planetmodel with no mesher (a central cube and six
blocks above its faces, every sphere of the model a surface of the mesh)
and written in MFEM's own format. Hexahedra are what the operators with
no matrix are fastest on, and what lets the internal variables of a
viscoelastic body sit at the quadrature points.

The attributes are those of the ball-buffer meshes of
homogeneous_body.py: domain attribute 1 the body (manifest layer
"body"), 2 the buffer, which reaches to --buffer-radius; boundary
attribute 1 the body's surface, 2 the outer sphere. With --radii the
body has layers, split at those radii (centre outward): attributes 1..n
the body's layers, n + 1 the buffer, the boundary attributes the
interfaces in order, the outer sphere last.

The lateral resolution is --edge alone: a quarter of a great circle has
that many elements. The radial levels are the layers' boundaries, each
layer and the buffer then cut into pieces no thicker than --dr.

  file                     edge  order  buffer  dr
  ball_buffer_hex_3d.mesh  2     2      to 2.0  0.5

Deliberately coarse (80 elements, 32 of them the body), for the tests,
which use it at orders 2 and 3.

--scale divides --edge (rounded up) and multiplies --dr.
"""
import math

from planetmodel import Geometry, Skeleton
from planetmodel.mesh3d import CubedSphereSpec, Shell, build_cubed_sphere

from common import parser, report


def levels(radii, dr):
    """The radial levels: every radius given, and the levels between two
    of them no further apart than dr."""
    knots = [radii[0]]
    for a, b in zip(radii[:-1], radii[1:]):
        n = max(1, math.ceil((b - a) / dr - 1e-9))
        knots += [a + (b - a) * (j + 1) / n for j in range(n)]
    return knots


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--edge", type=int, default=2,
                   help="elements along a quarter of a great circle "
                        "(default %(default)s; divided by --scale)")
    p.add_argument("--radii", type=float, nargs="*", default=[],
                   help="radii of the interfaces inside the body, centre "
                        "outward, in body radii (default: none, one layer)")
    p.add_argument("--dr", type=float, default=0.5,
                   help="largest radial thickness of an element outside "
                        "the first sphere, in body radii (default "
                        "%(default)s; multiplied by --scale)")
    p.add_argument("--order", type=int, default=2,
                   help="order of the geometry (default %(default)s)")
    p.add_argument("--buffer-radius", type=float, default=2.0,
                   help="outer radius of the buffer shell, in body radii "
                        "(default %(default)s)")
    p.add_argument("--name", default="ball_buffer_hex_3d",
                   help="output file name without extension (default "
                        "%(default)s)")
    args = p.parse_args()

    edge = max(1, math.ceil(args.edge / args.scale - 1e-9))
    dr = args.dr * args.scale
    inner = list(args.radii)
    n = len(inner) + 1
    layer_names = ["body"] if n == 1 else [f"layer{j + 1}" for j in range(n)]
    interface_names = [f"r{r:g}" for r in inner] + ["surface"]
    body = Geometry(Skeleton([0.0] + inner + [1.0]), layer_names=layer_names,
                    interface_names=interface_names)
    # The first sphere is the innermost interface; the levels from it out.
    knots = levels((inner + [1.0, args.buffer_radius]), dr)
    spec = CubedSphereSpec(body, edge, knots=knots, order=args.order,
                           shells=[Shell(radius=args.buffer_radius,
                                         name="buffer")])
    args.out.mkdir(parents=True, exist_ok=True)
    report(build_cubed_sphere(spec, args.out / args.name))


if __name__ == "__main__":
    main()
