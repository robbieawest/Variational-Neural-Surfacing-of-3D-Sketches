"""GPU implementations of the per-iteration geometry ops in the training loop.

Everything here is pure torch, so it runs on CUDA or ROCm with no compiled
extension. Nothing in this module is differentiable and nothing needs to be:
the iso samples are re-leafed with ``requires_grad_()`` in the training loop
and the grid is detached before it ever reaches the sampler.

Contents:
  * ``marching_cubes`` - classic (Lorensen/Bourke) marching cubes, emitting a
    triangle soup. Vertices are *not* welded, because the only consumer is
    area-weighted surface sampling, which does not care about connectivity.
  * ``sample_surface`` - uniform-by-area point sampling over a triangle soup,
    the same distribution as ``open3d``'s ``sample_points_uniformly``.

Nearest-neighbour queries deliberately stay on the CPU: brute-force O(Nq*Nr)
distance matrices were benchmarked at 3-7x *slower* than the KD-trees they
would replace, because the tree's O(Nq log Nr) beats raw GPU throughput at the
sizes used here (15k iso points against 10k curve points).
"""

import torch

# Corner numbering follows Bourke: bit i of the cube index is set when corner i
# is *below* the iso value. Offsets are in array-index space (axis 0, 1, 2), so
# vertices come out in the same coordinate frame skimage's marching_cubes uses.
_CORNER_OFFSETS = [
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
]

_EDGE_CORNERS = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

# The standard 256-case triangle table, one row per cube index, each row a
# sequence of edge ids in groups of three terminated by -1 (max 5 triangles).
_TRI_TABLE_SRC = """
-1
0 8 3 -1
0 1 9 -1
1 8 3 9 8 1 -1
1 2 10 -1
0 8 3 1 2 10 -1
9 2 10 0 2 9 -1
2 8 3 2 10 8 10 9 8 -1
3 11 2 -1
0 11 2 8 11 0 -1
1 9 0 2 3 11 -1
1 11 2 1 9 11 9 8 11 -1
3 10 1 11 10 3 -1
0 10 1 0 8 10 8 11 10 -1
3 9 0 3 11 9 11 10 9 -1
9 8 10 10 8 11 -1
4 7 8 -1
4 3 0 7 3 4 -1
0 1 9 8 4 7 -1
4 1 9 4 7 1 7 3 1 -1
1 2 10 8 4 7 -1
3 4 7 3 0 4 1 2 10 -1
9 2 10 9 0 2 8 4 7 -1
2 10 9 2 9 7 2 7 3 7 9 4 -1
8 4 7 3 11 2 -1
11 4 7 11 2 4 2 0 4 -1
9 0 1 8 4 7 2 3 11 -1
4 7 11 9 4 11 9 11 2 9 2 1 -1
3 10 1 3 11 10 7 8 4 -1
1 11 10 1 4 11 1 0 4 7 11 4 -1
4 7 8 9 0 11 9 11 10 11 0 3 -1
4 7 11 4 11 9 9 11 10 -1
9 5 4 -1
9 5 4 0 8 3 -1
0 5 4 1 5 0 -1
8 5 4 8 3 5 3 1 5 -1
1 2 10 9 5 4 -1
3 0 8 1 2 10 4 9 5 -1
5 2 10 5 4 2 4 0 2 -1
2 10 5 3 2 5 3 5 4 3 4 8 -1
9 5 4 2 3 11 -1
0 11 2 0 8 11 4 9 5 -1
0 5 4 0 1 5 2 3 11 -1
2 1 5 2 5 8 2 8 11 4 8 5 -1
10 3 11 10 1 3 9 5 4 -1
4 9 5 0 8 1 8 10 1 8 11 10 -1
5 4 0 5 0 11 5 11 10 11 0 3 -1
5 4 8 5 8 10 10 8 11 -1
9 7 8 5 7 9 -1
9 3 0 9 5 3 5 7 3 -1
0 7 8 0 1 7 1 5 7 -1
1 5 3 3 5 7 -1
9 7 8 9 5 7 10 1 2 -1
10 1 2 9 5 0 5 3 0 5 7 3 -1
8 0 2 8 2 5 8 5 7 10 5 2 -1
2 10 5 2 5 3 3 5 7 -1
7 9 5 7 8 9 3 11 2 -1
9 5 7 9 7 2 9 2 0 2 7 11 -1
2 3 11 0 1 8 1 7 8 1 5 7 -1
11 2 1 11 1 7 7 1 5 -1
9 5 8 8 5 7 10 1 3 10 3 11 -1
5 7 0 5 0 9 7 11 0 1 0 10 11 10 0 -1
11 10 0 11 0 3 10 5 0 8 0 7 5 7 0 -1
11 10 5 7 11 5 -1
10 6 5 -1
0 8 3 5 10 6 -1
9 0 1 5 10 6 -1
1 8 3 1 9 8 5 10 6 -1
1 6 5 2 6 1 -1
1 6 5 1 2 6 3 0 8 -1
9 6 5 9 0 6 0 2 6 -1
5 9 8 5 8 2 5 2 6 3 2 8 -1
2 3 11 10 6 5 -1
11 0 8 11 2 0 10 6 5 -1
0 1 9 2 3 11 5 10 6 -1
5 10 6 1 9 2 9 11 2 9 8 11 -1
6 3 11 6 5 3 5 1 3 -1
0 8 11 0 11 5 0 5 1 5 11 6 -1
3 11 6 0 3 6 0 6 5 0 5 9 -1
6 5 9 6 9 11 11 9 8 -1
5 10 6 4 7 8 -1
4 3 0 4 7 3 6 5 10 -1
1 9 0 5 10 6 8 4 7 -1
10 6 5 1 9 7 1 7 3 7 9 4 -1
6 1 2 6 5 1 4 7 8 -1
1 2 5 5 2 6 3 0 4 3 4 7 -1
8 4 7 9 0 5 0 6 5 0 2 6 -1
7 3 9 7 9 4 3 2 9 5 9 6 2 6 9 -1
3 11 2 7 8 4 10 6 5 -1
5 10 6 4 7 2 4 2 0 2 7 11 -1
0 1 9 4 7 8 2 3 11 5 10 6 -1
9 2 1 9 11 2 9 4 11 7 11 4 5 10 6 -1
8 4 7 3 11 5 3 5 1 5 11 6 -1
5 1 11 5 11 6 1 0 11 7 11 4 0 4 11 -1
0 5 9 0 6 5 0 3 6 11 6 3 8 4 7 -1
6 5 9 6 9 11 4 7 9 7 11 9 -1
10 4 9 6 4 10 -1
4 10 6 4 9 10 0 8 3 -1
10 0 1 10 6 0 6 4 0 -1
8 3 1 8 1 6 8 6 4 6 1 10 -1
1 4 9 1 2 4 2 6 4 -1
3 0 8 1 2 9 2 4 9 2 6 4 -1
0 2 4 4 2 6 -1
8 3 2 8 2 4 4 2 6 -1
10 4 9 10 6 4 11 2 3 -1
0 8 2 2 8 11 4 9 10 4 10 6 -1
3 11 2 0 1 6 0 6 4 6 1 10 -1
6 4 1 6 1 10 4 8 1 2 1 11 8 11 1 -1
9 6 4 9 3 6 9 1 3 11 6 3 -1
8 11 1 8 1 0 11 6 1 9 1 4 6 4 1 -1
3 11 6 3 6 0 0 6 4 -1
6 4 8 11 6 8 -1
7 10 6 7 8 10 8 9 10 -1
0 7 3 0 10 7 0 9 10 6 7 10 -1
10 6 7 1 10 7 1 7 8 1 8 0 -1
10 6 7 10 7 1 1 7 3 -1
1 2 6 1 6 8 1 8 9 8 6 7 -1
2 6 9 2 9 1 6 7 9 0 9 3 7 3 9 -1
7 8 0 7 0 6 6 0 2 -1
7 3 2 6 7 2 -1
2 3 11 10 6 8 10 8 9 8 6 7 -1
2 0 7 2 7 11 0 9 7 6 7 10 9 10 7 -1
1 8 0 1 7 8 1 10 7 6 7 10 2 3 11 -1
11 2 1 11 1 7 10 6 1 6 7 1 -1
8 9 6 8 6 7 9 1 6 11 6 3 1 3 6 -1
0 9 1 11 6 7 -1
7 8 0 7 0 6 3 11 0 11 6 0 -1
7 11 6 -1
7 6 11 -1
3 0 8 11 7 6 -1
0 1 9 11 7 6 -1
8 1 9 8 3 1 11 7 6 -1
10 1 2 6 11 7 -1
1 2 10 3 0 8 6 11 7 -1
2 9 0 2 10 9 6 11 7 -1
6 11 7 2 10 3 10 8 3 10 9 8 -1
7 2 3 6 2 7 -1
7 0 8 7 6 0 6 2 0 -1
2 7 6 2 3 7 0 1 9 -1
1 6 2 1 8 6 1 9 8 8 7 6 -1
10 7 6 10 1 7 1 3 7 -1
10 7 6 1 7 10 1 8 7 1 0 8 -1
0 3 7 0 7 10 0 10 9 6 10 7 -1
7 6 10 7 10 8 8 10 9 -1
6 8 4 11 8 6 -1
3 6 11 3 0 6 0 4 6 -1
8 6 11 8 4 6 9 0 1 -1
9 4 6 9 6 3 9 3 1 11 3 6 -1
6 8 4 6 11 8 2 10 1 -1
1 2 10 3 0 11 0 6 11 0 4 6 -1
4 11 8 4 6 11 0 2 9 2 10 9 -1
10 9 3 10 3 2 9 4 3 11 3 6 4 6 3 -1
8 2 3 8 4 2 4 6 2 -1
0 4 2 4 6 2 -1
1 9 0 2 3 4 2 4 6 4 3 8 -1
1 9 4 1 4 2 2 4 6 -1
8 1 3 8 6 1 8 4 6 6 10 1 -1
10 1 0 10 0 6 6 0 4 -1
4 6 3 4 3 8 6 10 3 0 3 9 10 9 3 -1
10 9 4 6 10 4 -1
4 9 5 7 6 11 -1
0 8 3 4 9 5 11 7 6 -1
5 0 1 5 4 0 7 6 11 -1
11 7 6 8 3 4 3 5 4 3 1 5 -1
9 5 4 10 1 2 7 6 11 -1
6 11 7 1 2 10 0 8 3 4 9 5 -1
7 6 11 5 4 10 4 2 10 4 0 2 -1
3 4 8 3 5 4 3 2 5 10 5 2 11 7 6 -1
7 2 3 7 6 2 5 4 9 -1
9 5 4 0 8 6 0 6 2 6 8 7 -1
3 6 2 3 7 6 1 5 0 5 4 0 -1
6 2 8 6 8 7 2 1 8 4 8 5 1 5 8 -1
9 5 4 10 1 6 1 7 6 1 3 7 -1
1 6 10 1 7 6 1 0 7 8 7 0 9 5 4 -1
4 0 10 4 10 5 0 3 10 6 10 7 3 7 10 -1
7 6 10 7 10 8 5 4 10 4 8 10 -1
6 9 5 6 11 9 11 8 9 -1
3 6 11 0 6 3 0 5 6 0 9 5 -1
0 11 8 0 5 11 0 1 5 5 6 11 -1
6 11 3 6 3 5 5 3 1 -1
1 2 10 9 5 11 9 11 8 11 5 6 -1
0 11 3 0 6 11 0 9 6 5 6 9 1 2 10 -1
11 8 5 11 5 6 8 0 5 10 5 2 0 2 5 -1
6 11 3 6 3 5 2 10 3 10 5 3 -1
5 8 9 5 2 8 5 6 2 3 8 2 -1
9 5 6 9 6 0 0 6 2 -1
1 5 8 1 8 0 5 6 8 3 8 2 6 2 8 -1
1 5 6 2 1 6 -1
1 3 6 1 6 10 3 8 6 5 6 9 8 9 6 -1
10 1 0 10 0 6 9 5 0 5 6 0 -1
0 3 8 5 6 10 -1
10 5 6 -1
11 5 10 7 5 11 -1
11 5 10 11 7 5 8 3 0 -1
5 11 7 5 10 11 1 9 0 -1
10 7 5 10 11 7 9 8 1 8 3 1 -1
11 1 2 11 7 1 7 5 1 -1
0 8 3 1 2 7 1 7 5 7 2 11 -1
9 7 5 9 2 7 9 0 2 2 11 7 -1
7 5 2 7 2 11 5 9 2 3 2 8 9 8 2 -1
2 5 10 2 3 5 3 7 5 -1
8 2 0 8 5 2 8 7 5 10 2 5 -1
9 0 1 5 10 3 5 3 7 3 10 2 -1
9 8 2 9 2 1 8 7 2 10 2 5 7 5 2 -1
1 3 5 3 7 5 -1
0 8 7 0 7 1 1 7 5 -1
9 0 3 9 3 5 5 3 7 -1
9 8 7 5 9 7 -1
5 8 4 5 10 8 10 11 8 -1
5 0 4 5 11 0 5 10 11 11 3 0 -1
0 1 9 8 4 10 8 10 11 10 4 5 -1
10 11 4 10 4 5 11 3 4 9 4 1 3 1 4 -1
2 5 1 2 8 5 2 11 8 4 5 8 -1
0 4 11 0 11 3 4 5 11 2 11 1 5 1 11 -1
0 2 5 0 5 9 2 11 5 4 5 8 11 8 5 -1
9 4 5 2 11 3 -1
2 5 10 3 5 2 3 4 5 3 8 4 -1
5 10 2 5 2 4 4 2 0 -1
3 10 2 3 5 10 3 8 5 4 5 8 0 1 9 -1
5 10 2 5 2 4 1 9 2 9 4 2 -1
8 4 5 8 5 3 3 5 1 -1
0 4 5 1 0 5 -1
8 4 5 8 5 3 9 0 5 0 3 5 -1
9 4 5 -1
4 11 7 4 9 11 9 10 11 -1
0 8 3 4 9 7 9 11 7 9 10 11 -1
1 10 11 1 11 4 1 4 0 7 4 11 -1
3 1 4 3 4 8 1 10 4 7 4 11 10 11 4 -1
4 11 7 9 11 4 9 2 11 9 1 2 -1
9 7 4 9 11 7 9 1 11 2 11 1 0 8 3 -1
11 7 4 11 4 2 2 4 0 -1
11 7 4 11 4 2 8 3 4 3 2 4 -1
2 9 10 2 7 9 2 3 7 7 4 9 -1
9 10 7 9 7 4 10 2 7 8 7 0 2 0 7 -1
3 7 10 3 10 2 7 4 10 1 10 0 4 0 10 -1
1 10 2 8 7 4 -1
4 9 1 4 1 7 7 1 3 -1
4 9 1 4 1 7 0 8 1 8 7 1 -1
4 0 3 7 4 3 -1
4 8 7 -1
9 10 8 10 11 8 -1
3 0 9 3 9 11 11 9 10 -1
0 1 10 0 10 8 8 10 11 -1
3 1 10 11 3 10 -1
1 2 11 1 11 9 9 11 8 -1
3 0 9 3 9 11 1 2 9 2 11 9 -1
0 2 11 8 0 11 -1
3 2 11 -1
2 3 8 2 8 10 10 8 9 -1
9 10 2 0 9 2 -1
2 3 8 2 8 10 0 1 8 1 10 8 -1
1 10 2 -1
1 3 8 9 1 8 -1
0 9 1 -1
0 3 8 -1
-1
"""


def _build_tri_table():
    rows = [r for r in _TRI_TABLE_SRC.strip().splitlines()]
    assert len(rows) == 256, f"triangle table has {len(rows)} rows, expected 256"
    table = []
    for r in rows:
        vals = [int(v) for v in r.split()]
        assert len(vals) <= 16 and vals[-1] == -1, f"malformed row: {r}"
        table.append(vals + [-1] * (16 - len(vals)))
    return table


_TABLE_CACHE = {}


def _tables(device):
    """Upload the constant tables once per device."""
    key = str(device)
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = (
            torch.tensor(_build_tri_table(), dtype=torch.int64, device=device),
            torch.tensor(_CORNER_OFFSETS, dtype=torch.int64, device=device),
            torch.tensor(_EDGE_CORNERS, dtype=torch.int64, device=device),
        )
    return _TABLE_CACHE[key]


def marching_cubes(grid, iso):
    """Extract the ``iso`` level set of ``grid`` as an unwelded triangle soup.

    :param grid: (n0, n1, n2) scalar field
    :param iso: iso value
    :return: (T, 3, 3) triangle vertices in array-index coordinates, matching
        the frame ``skimage.measure.marching_cubes`` returns (so the caller
        divides by the grid resolution the same way).
    """
    tri_table, corner_off, edge_corners = _tables(grid.device)

    below = grid < iso
    # cube index per cell, from the eight corner signs
    cube_index = torch.zeros(
        (grid.shape[0] - 1, grid.shape[1] - 1, grid.shape[2] - 1),
        dtype=torch.int64, device=grid.device,
    )
    for i, (dx, dy, dz) in enumerate(_CORNER_OFFSETS):
        corner = below[dx:dx + grid.shape[0] - 1,
                       dy:dy + grid.shape[1] - 1,
                       dz:dz + grid.shape[2] - 1]
        cube_index |= corner.to(torch.int64) << i

    # only cells straddling the surface emit geometry. this nonzero() is the one
    # unavoidable device sync in the sampler, but it reads back a single count
    # rather than the whole res^3 grid.
    active = (cube_index != 0) & (cube_index != 255)
    cells = active.nonzero(as_tuple=False)  # (M, 3)
    if cells.shape[0] == 0:
        return torch.zeros((0, 3, 3), dtype=grid.dtype, device=grid.device)

    # (M, 5, 3) edge ids, -1 in the unused triangle slots
    slots = tri_table[cube_index[active]][:, :15].view(-1, 5, 3)
    cell_sel, slot_sel = (slots[:, :, 0] >= 0).nonzero(as_tuple=True)  # (T,)
    edges = slots[cell_sel, slot_sel]  # (T, 3)

    # one interpolated vertex per (triangle, corner) pair
    e = edges.reshape(-1)                                   # (3T,)
    base = cells[cell_sel].repeat_interleave(3, dim=0)      # (3T, 3)
    pa = base + corner_off[edge_corners[e, 0]]              # (3T, 3)
    pb = base + corner_off[edge_corners[e, 1]]

    va = grid[pa[:, 0], pa[:, 1], pa[:, 2]]
    vb = grid[pb[:, 0], pb[:, 1], pb[:, 2]]
    denom = vb - va
    t = torch.where(denom.abs() < 1e-12,
                    torch.full_like(denom, 0.5),
                    (iso - va) / denom).clamp_(0.0, 1.0)

    verts = pa.to(grid.dtype) + t.unsqueeze(-1) * (pb - pa).to(grid.dtype)
    return verts.view(-1, 3, 3)


def sample_surface(tris, n, generator=None):
    """Sample ``n`` points uniformly by area over a triangle soup.

    Same distribution as ``open3d``'s ``sample_points_uniformly``: pick a
    triangle with probability proportional to its area, then a uniform
    barycentric point inside it.

    :param tris: (T, 3, 3) triangle vertices
    :param n: number of samples
    :return: (n, 3)
    """
    device, dtype = tris.device, tris.dtype
    if tris.shape[0] == 0:
        return torch.zeros((0, 3), dtype=dtype, device=device)

    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * torch.linalg.cross(v1 - v0, v2 - v0, dim=-1).norm(dim=-1)
    cdf = area.cumsum(0)
    total = cdf[-1]
    if not torch.isfinite(total) or total <= 0:
        return torch.zeros((0, 3), dtype=dtype, device=device)

    u = torch.rand(n, device=device, dtype=dtype, generator=generator) * total
    idx = torch.searchsorted(cdf, u.contiguous(), right=True).clamp_(max=tris.shape[0] - 1)
    sel = tris[idx]  # (n, 3, 3)

    r = torch.rand((n, 2), device=device, dtype=dtype, generator=generator)
    su = r[:, :1].sqrt()
    r1 = r[:, 1:]
    return (1 - su) * sel[:, 0] + su * (1 - r1) * sel[:, 1] + su * r1 * sel[:, 2]
