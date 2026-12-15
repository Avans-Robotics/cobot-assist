"""Coverage paths for the sanding disc: smooth zigzag sections, joined on the plate.

Pure geometry in the planning frame (mm, x along the track, y across). The disc centre stays
in the free area F: the outline shrunk by c = disc/2 - overhang, minus
each hole of ``min_hole_mm`` or larger grown by c (smaller holes are sanded over).

Edge passes run along every boundary of F (the outline, and around each big hole) as closed
loops, so edges and the sides of holes get the same sanding as the middle. The zigzag fills
the rest, one step inside the edge passes. Its rows run ``step_mm`` apart; a free run on one
row that continues into exactly one run on the next row (and that run only from it) stays in
its section, and a section is sanded as one zigzag whose turns follow the edge of its area.
Every corner is rounded, with a radius up to step/2 (a semicircle at a square row end), so
the tool can keep one speed. The pieces (loops and sections) are joined by links inside F:
the pad stays down (``LINK_SPEED`` x speed, ``LINK_FORCE`` x force). A lift happens only
where F is not connected.

Row directions tried: x, y, the plate's long axis and its normal. The fewest sections win,
then the fewest lifts, then rows across the track (y: the arm makes the strokes, the track
only shifts it), then the shortest path.

:func:`sanding_map` estimates how much each spot is sanded: Preston, amount ~ pressure x
time, pressure = force / contact area. A disc that hangs over an edge presses harder on what
it still touches.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

MIN_ROW_PX = 5          # a row needs F at least this wide
EDGE_ROW_SHARE = 0.9    # an edge row at least this long, relative to the row a step inside
END_SLACK_PX = 2        # row ends this far inside F (disc overhang 2 px short of the max)
# links: this many times the sanding speed and force. ponytail: both 1, the robot keeps one
# force per landing (force_mode called again mid-path is undefined on 5.10, UR forum); a
# faster link only needs the robot to pass LINK_SPEED x speed to its movep
LINK_SPEED = 1.0
LINK_FORCE = 1.0
LIFT_COST_MM = 1e6     # ordering: a lift costs as much as this much link
LINK_GRID_MM = 4.0     # links are searched on a grid this coarse, then pulled straight
TOL_PX = 3             # a rounded corner or a link may leave F by this much (disc overhangs more)
ARC_STEP_MM = 2.0      # rounded corners are sampled this finely
BLEND_SHARE = 0.45     # a blend takes at most this share of a neighbouring segment
MIN_MOVE_MM = 0.5      # waypoints closer than this are merged
MIN_BLEND_MM = 2.0     # inner blends at least this: movep refuses one under 1 mm (URSim 5.10)
MIN_SEG_MM = 5.0       # waypoints of a chain at least this far apart, so MIN_BLEND_MM fits
EXACT_ORDER_MAX = 8    # up to this many pieces ...
EXACT_WAYS_MAX = 48    # ... and ways in all the order is exact (DP), else greedy
EDGE_ENTRY_MM = 100.0  # an edge loop may be entered every this much of its length ...
EDGE_ENTRIES = 12      # ... at up to this many points
PIECE_COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238),
                (23, 138, 0), (226, 76, 106)]  # BGR, fixed order (reference palette)


@dataclass(frozen=True)
class SandParams:
    disc_mm: float = 150.0
    overhang_mm: float = 60.0         # how far the disc may stick out over an edge
    step_mm: float = 50.0             # maximum row spacing
    min_hole_mm: float = 0.0          # holes smaller than this are sanded over (not avoided)

    @property
    def clearance_mm(self) -> float:
        """c: how far the disc centre stays inside the outline and away from the holes."""
        return self.disc_mm / 2 - self.overhang_mm


def hole_size_mm(hole_mm) -> float:
    """Hole size for ``min_hole_mm``: diameter of its minimum enclosing circle.
    ponytail: a long thin slot counts by its length, so it is avoided rather than crossed."""
    return 2 * cv2.minEnclosingCircle(np.asarray(hole_mm, np.float32).reshape(-1, 2))[1]


def _sample(poly, step: float) -> np.ndarray:
    """Points along a polyline, at most ``step`` apart, ends included."""
    poly = np.asarray(poly, float).reshape(-1, 2)
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:], strict=True):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


@dataclass
class _Grid:
    origin: np.ndarray                # mm of pixel (0, 0)
    res: float                        # mm per px
    shape: tuple[int, int]            # (h, w)

    def px(self, pts) -> np.ndarray:
        return (np.asarray(pts, float).reshape(-1, 2) - self.origin) / self.res

    def fill(self, polys) -> np.ndarray:
        """Union of the polygons (one fillPoly each: several in one call fill even-odd)."""
        m = np.zeros(self.shape, np.uint8)
        for p in polys:
            cv2.fillPoly(m, [np.round(self.px(p) * 16).astype(np.int32)], 255, shift=4)
        return m

    def inside(self, mask, poly) -> bool:
        """Every point along ``poly`` (sampled every px) on a set pixel of ``mask``."""
        q = np.round(self.px(_sample(poly, self.res))).astype(int)
        h, w = self.shape
        if (q < 0).any() or (q[:, 0] >= w).any() or (q[:, 1] >= h).any():
            return False
        return bool(mask[q[:, 1], q[:, 0]].all())


MOVE_LAND, MOVE_SAND, MOVE_LINK = 0, 1, 2   # waypoint codes: how the tool gets to the point


@dataclass
class Segment:
    kind: str          # "sand" (zigzag), "edge" (edge pass), "link" (pad down) or "lift"
    piece: int         # run order of the zigzag or edge pass (link, lift: the one they go to)
    pts: np.ndarray    # (K, 2) mm: the path the tool follows, blends drawn as arcs


@dataclass
class CoveragePlan:
    segments: list[Segment]                    # in run order
    angle_deg: float = 0.0                     # row direction
    n_sections: int = 0                        # zigzag sections
    n_edges: int = 0                           # edge loops (outline, big holes)
    warnings: list[str] = field(default_factory=list)
    # robot program: (N, 4) [x mm, y mm, blend radius mm, code]; code MOVE_LAND: land here (the
    # tool lifts off at the point before, if any), MOVE_SAND / MOVE_LINK: move here sanding
    # (zigzag, edge pass) or on a link (pad down)
    waypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))

    @property
    def n_lifts(self) -> int:
        return sum(s.kind == "lift" for s in self.segments)

    def length_mm(self, kind: str) -> float:
        return sum(float(np.linalg.norm(np.diff(s.pts, axis=0), axis=1).sum())
                   for s in self.segments if s.kind == kind)


def _rot(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _free(outline, holes, p: SandParams, res: float):
    """Grid and F (uint8 0/1) around ``outline``."""
    lo = outline.min(0) - 4 * res
    w, h = np.ceil((outline.max(0) + 4 * res - lo) / res).astype(int) + 1
    g = _Grid(lo, res, (int(h), int(w)))
    body = g.fill([outline])
    cv2.polylines(body, [np.round(g.px(outline) * 16).astype(np.int32)], True, 0, 1, shift=4)
    th = max(p.clearance_mm, 0.0) / res
    inner = cv2.distanceTransform(body, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > th
    cut = g.fill([q for q in holes if hole_size_mm(q) >= p.min_hole_mm])
    free = inner & (cv2.distanceTransform(255 - cut, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > th)
    return g, free.astype(np.uint8)


def _row_lines(free, p: SandParams, res: float) -> np.ndarray:
    """Pixel rows of the rows: evenly spaced, at most step apart; an edge row may sit up to
    step/2 inside so it is not much shorter than the next one (a slightly tilted edge)."""
    ys = np.flatnonzero(cv2.erode(free, np.ones((1, MIN_ROW_PX), np.uint8)).any(1))
    if not len(ys):
        return ys
    width, y0, y1 = free.sum(1), ys[0], ys[-1]
    lim, sp = int(min(p.step_mm / 2, max(p.overhang_mm, 0)) / res), int(p.step_mm / res)
    y0 = next((r for r in range(y0, min(y0 + lim, y1) + 1)
               if width[r] >= EDGE_ROW_SHARE * width[min(r + sp, y1)]), y0)
    y1 = next((r for r in range(y1, max(y1 - lim, y0) - 1, -1)
               if width[r] >= EDGE_ROW_SHARE * width[max(r - sp, y0)]), y1)
    n = int(np.ceil((y1 - y0) * res / p.step_mm)) + 1
    return np.unique(np.round(np.linspace(y0, y1, n)).astype(int))


def _runs(row) -> list[tuple[int, int]]:
    """Free runs [a, b] (px, inclusive) of one pixel row, END_SLACK_PX inside F."""
    e = np.flatnonzero(np.diff(np.r_[0, row, 0].astype(np.int8)))
    out = []
    for a, b in zip(e[::2], e[1::2], strict=True):
        if b - a >= 2:
            s = END_SLACK_PX if b - a > 4 * END_SLACK_PX else 0
            out.append((int(a + s), int(b - 1 - s)))
    return out


def _sections(free, rows):
    """Nodes (row index, a, b) and sections (lists of node ids, one per row, in row order),
    plus the band labels between neighbouring rows (for the turns)."""
    nodes = [(k, a, b) for k, r in enumerate(rows) for a, b in _runs(free[r])]
    by_k: dict[int, list[int]] = {}
    for i, (k, _, _) in enumerate(nodes):
        by_k.setdefault(k, []).append(i)
    down: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    up: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    bands = {}
    for k in range(len(rows) - 1):
        _, lab = cv2.connectedComponents(free[rows[k]:rows[k + 1] + 1], connectivity=8)
        bands[k] = lab
        for i in by_k.get(k, []):
            li = lab[0, (nodes[i][1] + nodes[i][2]) // 2]
            for j in by_k.get(k + 1, []):
                if lab[-1, (nodes[j][1] + nodes[j][2]) // 2] == li:
                    down[i].append(j)
                    up[j].append(i)
    parent = list(range(len(nodes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, js in down.items():
        if len(js) == 1 and len(up[js[0]]) == 1:
            parent[root(js[0])] = root(i)
    secs: dict[int, list[int]] = {}
    for i in range(len(nodes)):
        secs.setdefault(root(i), []).append(i)
    return nodes, [sorted(s, key=lambda i: nodes[i][0]) for s in secs.values()], bands


def _side(lab, top, bot, side: int):
    """Turn from row end ``top`` (first band row) to ``bot`` (last band row) along F's edge on
    ``side`` (0 left, 1 right): (x, t) px per band row, simplified."""
    li = lab[0, (top[1] + top[2]) // 2]
    pts = []
    for t in range(lab.shape[0]):
        xs = np.flatnonzero(lab[t] == li)
        if t == 0:
            x = top[1 + side]
        elif t == lab.shape[0] - 1:
            x = bot[1 + side]
        elif not len(xs):
            continue
        elif side == 0:
            x = min(xs[0] + END_SLACK_PX, xs[-1])
        else:
            x = max(xs[-1] - END_SLACK_PX, xs[0])
        pts.append((x, t))
    q = cv2.approxPolyDP(np.array(pts, np.int32).reshape(-1, 1, 2), 1.0, False).reshape(-1, 2)
    return q.astype(float)


def _zigzag(sec, nodes, rows, bands, from_top: bool, side: int) -> np.ndarray:
    """Section ``sec`` as one polyline in px (x, y): rows alternating, turns along the edge.
    Starts on row ``sec[0]`` (from_top) or ``sec[-1]``, at its ``side`` end."""
    order = sec if from_top else sec[::-1]
    pts, s = [], side
    for n, i in enumerate(order):
        k, a, b = nodes[i]
        ends = (a, b) if s == 0 else (b, a)
        if n == 0:
            pts.append((ends[0], rows[k]))
        pts.append((ends[1], rows[k]))
        if n + 1 < len(order):
            j = order[n + 1]
            kt = min(k, nodes[j][0])
            top, bot = (nodes[i], nodes[j]) if k == kt else (nodes[j], nodes[i])
            q = _side(bands[kt], top, bot, 1 - s) + [0, rows[kt]]
            pts += [tuple(p) for p in (q if k == kt else q[::-1])[1:]]
        s = 1 - s
    q = np.array(pts, float)
    keep = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-9]
    return q[keep]


def _arc(p, u, w, th, t):
    """Arc of the blend at corner p (legs u, w unit vectors away from p, angle th between
    them) that leaves each leg ``t`` from p; points from the first leg to the second."""
    rad = t * np.tan(th / 2)
    bis = u + w
    bis = bis / np.linalg.norm(bis) if np.linalg.norm(bis) > 1e-9 else np.array([-u[1], u[0]])
    c = p + bis * rad / np.sin(th / 2)
    t1, t2 = p + u * t, p + w * t
    a1, a2 = np.arctan2(*(t1 - c)[::-1]), np.arctan2(*(t2 - c)[::-1])
    d = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
    n = max(int(np.ceil(abs(d) * rad / ARC_STEP_MM)), 2)
    ang = a1 + d * np.linspace(0, 1, n + 1)
    return c + rad * np.c_[np.cos(ang), np.sin(ang)]


def _blends(vias, r: float, ok):
    """Blend radius per waypoint for the robot (movep: the tool leaves the straight line this
    far before the point) and the arc it is drawn as. The blend rounds a corner with a radius
    up to ``r``, less where the arc would leave F (``ok``), and takes at most BLEND_SHARE of
    each neighbouring segment so neighbouring blends never overlap. Every inner waypoint gets a
    blend, also a straight one: the robot stops where it has none. Ends: 0.
    Returns (radii (K,), arcs: list of (M, 2) or None per waypoint)."""
    k = len(vias)
    radii, arcs = np.zeros(k), [None] * k
    for i in range(1, k - 1):
        a, p, b = vias[i - 1], vias[i], vias[i + 1]
        u, w = a - p, b - p
        lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        u, w = u / lu, w / lw
        cap = BLEND_SHARE * min(lu, lw)
        th = np.arccos(np.clip(u @ w, -1, 1))           # angle between the two legs
        if th > np.pi - 1e-3:                           # straight on
            radii[i] = min(r, cap)
            continue
        th = max(th, 1e-3)
        for rr in (r, r / 2, r / 4, 0.0):               # 0: the smallest blend, leaving F or not
            t = min(max(rr / np.tan(th / 2), MIN_BLEND_MM), cap)
            arc = _arc(p, u, w, th, t)
            if rr == 0 or ok(arc):
                radii[i], arcs[i] = t, arc
                break
    return radii, arcs


def _thin(vias) -> list[int]:
    """Indices of the waypoints of a chain to keep: each at least MIN_SEG_MM from the one
    before, the first and the last kept."""
    keep = [0]
    for i in range(1, len(vias) - 1):
        if np.linalg.norm(vias[i] - vias[keep[-1]]) >= MIN_SEG_MM:
            keep.append(i)
    while len(keep) > 1 and np.linalg.norm(vias[-1] - vias[keep[-1]]) < MIN_SEG_MM:
        keep.pop()
    return [*keep, len(vias) - 1] if len(vias) > 1 else keep


def _clean(vias) -> np.ndarray:
    """Drop waypoints closer than MIN_MOVE_MM to the one before (the robot refuses a move of
    nothing); the last one is kept."""
    q = np.asarray(vias, float)
    keep = [0]
    for i in range(1, len(q)):
        if np.linalg.norm(q[i] - q[keep[-1]]) >= MIN_MOVE_MM:
            keep.append(i)
    if keep[-1] != len(q) - 1:
        keep[-1] = len(q) - 1
    return q[keep]


class _Links:
    """Shortest moves inside F between points: Dijkstra on a coarse grid (8 neighbours),
    pulled straight."""

    def __init__(self, free, g: _Grid, ok):
        f = max(int(round(LINK_GRID_MM / g.res)), 1)
        c = cv2.erode(free, np.ones((f, f), np.uint8))[::f, ::f] > 0
        cells = np.argwhere(c)
        idx = np.full(c.shape, -1, int)
        idx[c] = np.arange(len(cells))
        src, dst, wts = [], [], []
        for dr, dc, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
            r2, c2 = cells[:, 0] + dr, cells[:, 1] + dc
            m = (r2 >= 0) & (r2 < c.shape[0]) & (c2 >= 0) & (c2 < c.shape[1])
            m[m] &= c[r2[m], c2[m]]
            src.append(idx[cells[m, 0], cells[m, 1]])
            dst.append(idx[r2[m], c2[m]])
            wts.append(np.full(int(m.sum()), w * f * g.res))
        n = len(cells)
        self.graph = csr_matrix((np.concatenate(wts), (np.concatenate(src),
                                                       np.concatenate(dst))), shape=(n, n))
        self.cells, self.f, self.g, self.ok, self.maps, self.nodes = cells, f, g, ok, {}, {}

    def _node(self, pt) -> int:
        key = tuple(np.round(pt, 3))
        if key not in self.nodes:
            q = self.g.px(pt)[0] / self.f
            self.nodes[key] = int(np.argmin(((self.cells - [q[1], q[0]]) ** 2).sum(1)))
        return self.nodes[key]

    def _map(self, pt):
        k = self._node(pt)
        if k not in self.maps:
            self.maps[k] = dijkstra(self.graph, directed=False, indices=k,
                                    return_predecessors=True)
        return self.maps[k]

    def cost(self, a, b) -> float:
        d = self._map(a)[0][self._node(b)]
        return float(d) if np.isfinite(d) else LIFT_COST_MM + float(np.linalg.norm(b - a))

    def path(self, a, b) -> np.ndarray | None:
        """Polyline a -> b inside F, None when F does not join them."""
        if self.ok([a, b]):
            return np.array([a, b], float)
        dist, pred = self._map(a)
        k = self._node(b)
        if not np.isfinite(dist[k]):
            return None
        walk = [k]
        while pred[walk[-1]] >= 0:
            walk.append(pred[walk[-1]])
        mid = [self.g.origin + self.g.res * self.f * self.cells[i, ::-1] for i in walk[::-1]]
        pts = [np.asarray(a, float), *mid, np.asarray(b, float)]
        out, i = [pts[0]], 0                            # string pulling
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.ok([pts[i], pts[j]]):
                j -= 1
            out.append(pts[j])
            i = j
        return np.array(out, float)


def _order(ways, links):
    """Order of the pieces, and the way each is run, with the least link cost:
    (cost, [(piece, way), ...]). ``ways[i]`` lists polylines that each run piece i (a zigzag
    in 4 ways, an edge loop from one of its entry points). Exact (Held-Karp) for up to
    EXACT_ORDER_MAX pieces and EXACT_WAYS_MAX ways, else greedy from every start."""
    n = len(ways)
    states = [(i, w) for i in range(n) for w in range(len(ways[i]))]

    def c(a, b):
        return links.cost(ways[a[0]][a[1]][-1], ways[b[0]][b[1]][0])

    if n <= EXACT_ORDER_MAX and len(states) <= EXACT_WAYS_MAX:
        cost = {(a, b): c(a, b) for a in states for b in states if a[0] != b[0]}
        dp = {(1 << a[0], a): (0.0, None) for a in states}
        for mask in range(1, 1 << n):
            for a in states:
                if (mask, a) not in dp:
                    continue
                c0 = dp[mask, a][0]
                for b in states:
                    if mask >> b[0] & 1:
                        continue
                    key, cb = (mask | 1 << b[0], b), c0 + cost[a, b]
                    if key not in dp or cb < dp[key][0]:
                        dp[key] = (cb, a)
        full = (1 << n) - 1
        best, last = min((dp[full, a][0], a) for a in states if (full, a) in dp)
        order, mask = [last], full
        while dp[mask, order[-1]][1] is not None:
            prev = dp[mask, order[-1]][1]
            mask &= ~(1 << order[-1][0])
            order.append(prev)
        return best, order[::-1]
    best = None
    for a0 in states:
        order, left, total = [a0], set(range(n)) - {a0[0]}, 0.0
        while left:
            cb, b = min((c(order[-1], b), b) for b in states if b[0] in left)
            order.append(b)
            left.discard(b[0])
            total += cb
        if best is None or total < best[0]:
            best = (total, order)
    return best


def _loops(free, g: _Grid, n_entry: int) -> list[list[np.ndarray]]:
    """Edge passes: each boundary of F (outer, and around each big hole) as a closed loop,
    run from one of up to ``n_entry`` entry points (back to it)."""
    cs, _ = cv2.findContours(free, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for cnt in cs:
        q = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2).astype(float)
        if len(q) < 3:
            continue
        q = g.origin + q * g.res
        per = float(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1).sum())
        k = int(np.clip(per // EDGE_ENTRY_MM, 1, n_entry))
        starts = np.unique(np.linspace(0, len(q), k, endpoint=False).astype(int))
        out.append([_clean(np.vstack([np.roll(q, -i, 0), q[i:i + 1]])) for i in starts])
    return out


def _pieces(outline, holes, p: SandParams, res: float, deg: float):
    """Zigzag sections (one step inside F) and edge loops (on F's boundary) with rows along
    ``deg``, in the turned frame (rows along x): (grid, F, ok, sections' ways, loops' ways)."""
    turn = _rot(-deg)                                   # planning frame -> rows along x
    o, hs = outline @ turn.T, [h @ turn.T for h in holes]
    g, free = _free(o, hs, p, res)
    loose = cv2.dilate(free, np.ones((2 * TOL_PX + 1,) * 2, np.uint8))

    def ok(poly):
        return g.inside(loose, poly)

    def mm(q):
        return g.origin + np.asarray(q, float) * g.res

    # the zigzag stays a step inside the edge pass, so their spacing is the row spacing
    inner = (cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
             > p.step_mm / res).astype(np.uint8)
    rows = _row_lines(inner, p, res)
    secs = []
    if len(rows):
        nodes, groups, bands = _sections(inner, rows)
        secs = [[_clean(mm(_zigzag(s, nodes, rows, bands, top, side)))
                 for top in (True, False) for side in (0, 1)] for s in groups]
    loops = _loops(free, g, EDGE_ENTRIES)
    return g, free, ok, secs, loops


def plan_coverage(outline_mm, holes_mm=(), params: SandParams = SandParams(),
                  res_mm: float = 1.0, angles_deg=None) -> CoveragePlan:
    """Sanding path over a plate, see the module text. ``angles_deg``: row directions to try
    (default: 0, 90, the plate's long axis and its normal). Raises ValueError on bad input."""
    p = params
    if not 0 < res_mm <= 1:
        raise ValueError(f"res_mm must be in (0, 1], got {res_mm}")
    if not (p.disc_mm > 0 and p.step_mm > 0):
        raise ValueError(f"disc_mm and step_mm must be > 0, got {p.disc_mm}, {p.step_mm}")
    outline = np.asarray(outline_mm, float).reshape(-1, 2)
    holes = [np.asarray(h, float).reshape(-1, 2) for h in holes_mm or ()]
    holes = [q for q in holes if len(q) >= 3]
    if len(outline) < 3 or not all(np.isfinite(q).all() for q in [outline, *holes]):
        raise ValueError("outline needs at least 3 points; outline and holes must be finite")
    if angles_deg is None:
        (_, _), (w, h), a = cv2.minAreaRect(outline.astype(np.float32))
        long = a if w >= h else a + 90
        angles_deg = [0.0, 90.0, long % 180, (long + 90) % 180]
    uniq = []
    for a in angles_deg:
        if all(abs((a - b + 90) % 180 - 90) > 1.0 for b in uniq):
            uniq.append(float(a))

    def score(a, secs):                                 # lifts do not depend on the angle
        across = abs(np.sin(np.radians(a))) >= np.sin(np.radians(45))
        length = sum(float(np.linalg.norm(np.diff(w[0], axis=0), axis=1).sum()) for w in secs)
        return (len(secs), not across, length)

    cands = [(a, _pieces(outline, holes, p, res_mm, a)) for a in uniq]
    deg, (g, free, ok, secs, loops) = min(cands, key=lambda c: score(c[0], c[1][3]))
    ways = loops + secs
    if not ways:
        why = "the holes leave no room" if g.fill([outline]).any() else "the plate is too small"
        return CoveragePlan([], deg, 0, 0, [f"free area is empty: {why} for a {p.disc_mm:g} "
                                            f"mm disc with {p.overhang_mm:g} mm overhang"])
    links = _Links(free, g, ok)
    _, order = _order(ways, links)
    chains, cur, a = [], [], None                       # pad-down stretches: [(kind, piece, vias)]
    for n, (i, w) in enumerate(order):
        q = ways[i][w]
        if a is not None:
            link = links.path(a, q[0])
            if link is None:
                chains.append(cur)
                cur = []
            else:
                cur.append(("link", n, _clean(link)))
        cur.append(("edge" if i < len(loops) else "sand", n, q))
        a = q[-1]
    chains.append(cur)
    back = _rot(deg)
    segs, wps = [], []
    for c, chain in enumerate(chains):
        if c:                                           # pad up between chains: straight
            segs.append(Segment("lift", chain[0][1], np.array([wps[-1][:2], chain[0][2][0]])))
        vias, kinds, spans = [chain[0][2][0]], [MOVE_LAND], []
        for kind, _, q in chain:
            spans.append(len(vias) - 1)
            vias += list(q[1:])
            kinds += [MOVE_LINK if kind == "link" else MOVE_SAND] * (len(q) - 1)
        spans.append(len(vias) - 1)
        keep = _thin(np.array(vias, float))
        vias, kinds = np.array(vias, float)[keep], [kinds[k] for k in keep]
        spans = np.minimum(np.searchsorted(keep, spans), len(keep) - 1).tolist()
        radii, arcs = _blends(vias, p.step_mm / 2, ok)
        wps += [[*v, rr, k] for v, rr, k in zip(vias, radii, kinds, strict=True)]
        for (kind, piece, _), i0, i1 in zip(chain, spans[:-1], spans[1:], strict=True):
            pts = []                                    # a blend at a joint is split in half
            for i in range(i0, i1 + 1):
                arc = arcs[i]
                if arc is None:
                    pts.append(vias[i][None])
                elif i == i0:
                    pts.append(arc[len(arc) // 2:])
                elif i == i1:
                    pts.append(arc[:len(arc) // 2 + 1])
                else:
                    pts.append(arc)
            segs.append(Segment(kind, piece, np.vstack(pts)))
    for sg in segs:
        sg.pts = sg.pts @ back.T
    wp = np.array(wps, float)
    wp[:, :2] = wp[:, :2] @ back.T
    return CoveragePlan(segs, deg, len(secs), len(loops), waypoints=wp)


def _disc(r_px: float) -> np.ndarray:
    n = int(np.ceil(r_px))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return (x * x + y * y <= r_px * r_px).astype(np.float32)


@dataclass
class SandingMap:
    amount: np.ndarray      # (h, w) relative amount, median over the material = 1
    material: np.ndarray    # (h, w) bool: plate minus holes
    grid: _Grid
    coverage: float         # share of the material sanded at all
    uniform: float          # share of the material within +-25 % of the median
    p95: float              # 95th percentile of the amount on the material


def sanding_map(plan: CoveragePlan, outline_mm, holes_mm=(), params: SandParams = SandParams(),
                res_mm: float = 2.0) -> SandingMap:
    """How much each spot of the plate is sanded (Preston: pressure x time) with the plan run at
    one speed and force, links at LINK_SPEED x speed and LINK_FORCE x force. The pressure is
    the force over the disc area that touches material, so overhang and small holes count.
    ponytail: a flat rigid pad; disc rotation, pad tilt and foam give are not modelled."""
    outline = np.asarray(outline_mm, float).reshape(-1, 2)
    holes = [np.asarray(h, float).reshape(-1, 2) for h in holes_mm or ()]
    r = params.disc_mm / 2
    lo = outline.min(0) - r - 4 * res_mm
    w, h = np.ceil((outline.max(0) + r + 4 * res_mm - lo) / res_mm).astype(int) + 1
    g = _Grid(lo, res_mm, (int(h), int(w)))
    material = (g.fill([outline]) > 0) & (g.fill([q for q in holes if len(q) >= 3]) == 0)
    k = _disc(r / res_mm)
    contact = cv2.filter2D(material.astype(np.float32), -1, k / k.sum(),
                           borderType=cv2.BORDER_CONSTANT)
    dens = np.zeros(g.shape, np.float32)
    for s in plan.segments:
        if s.kind not in ("sand", "edge", "link"):
            continue
        q = s.pts
        seg = np.diff(q, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        for (a, v), L in zip(zip(q[:-1], seg, strict=True), ln, strict=True):
            n = max(int(np.ceil(L / res_mm)), 1)
            pts = a + v * ((np.arange(n) + 0.5) / n)[:, None]
            ij = np.round(g.px(pts)).astype(int)
            ij[:, 0] = np.clip(ij[:, 0], 0, w - 1)
            ij[:, 1] = np.clip(ij[:, 1], 0, h - 1)
            wgt = (L / n) * (LINK_FORCE / LINK_SPEED if s.kind == "link" else 1.0)
            np.add.at(dens, (ij[:, 1], ij[:, 0]),
                      wgt / np.maximum(contact[ij[:, 1], ij[:, 0]], 0.05))
    amount = cv2.filter2D(dens, -1, k, borderType=cv2.BORDER_CONSTANT)
    on = amount[material]
    med = float(np.median(on[on > 1e-6])) if (on > 1e-6).any() else 1.0
    amount = amount / med
    on = amount[material]
    return SandingMap(amount, material, g, float((on > 1e-3).mean()),
                      float((np.abs(on - 1) <= 0.25).mean()), float(np.percentile(on, 95)))


def passes_waypoints(waypoints, passes: int) -> np.ndarray:
    """The robot's waypoints for ``passes`` runs over the whole plate: forward, backward,
    forward ... Each pass starts where the one before ended, so no move joins them (the tool
    turns round on the spot). Backward, a point is reached the way the forward run left it:
    the code of the point after it, so a lift-off and landing stay where they were."""
    fwd = np.asarray(waypoints, float).reshape(-1, 4)
    if passes < 1 or not len(fwd):
        return np.zeros((0, 4))
    back = fwd[::-1].copy()
    back[1:, 3] = fwd[:0:-1, 3]                         # point m gets the code of point m + 1
    back[0, 3] = MOVE_LAND
    out = [fwd]
    for k in range(1, passes):
        out.append((back if k % 2 else fwd)[1:])
    return np.vstack(out)


def chunk_end(waypoints, k: int, size: int) -> int:
    """Last waypoint of the robot's fetch that starts at ``k``, at most ``size`` long. The robot
    fetches between its moves, so a fetch ends where it stands still anyway: the end of the
    path, a lift-off point, a pass's turning point (no blend, and not a landing). Without one
    within ``size`` it ends at the size limit, and the robot stops there briefly."""
    wp = np.asarray(waypoints, float).reshape(-1, 4)
    last = min(k + size, len(wp)) - 1
    if last == len(wp) - 1:
        return last
    stops = [e for e in range(k, last + 1) if wp[e, 2] == 0 and wp[e, 3] != MOVE_LAND]
    return stops[-1] if stops else last


def blended_paths(waypoints) -> list[np.ndarray]:
    """The tool's path through the robot's waypoints, one polyline (K x 2) per landing: each
    corner rounded as movep blends it (an arc leaving each leg at the blend radius), straight
    through where the blend is 0."""
    wp = np.asarray(waypoints, float).reshape(-1, 4)
    starts = [*np.flatnonzero(wp[:, 3] == MOVE_LAND).tolist(), len(wp)]
    out = []
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        v, r = wp[a:b, :2], wp[a:b, 2]
        pts = [v[:1]]
        for i in range(1, len(v) - 1):
            u, w = v[i - 1] - v[i], v[i + 1] - v[i]
            lu, lw = np.linalg.norm(u), np.linalg.norm(w)
            th = np.arccos(np.clip(u @ w / max(lu * lw, 1e-12), -1, 1))
            if r[i] > 0 and min(lu, lw) > 1e-9 and th < np.pi - 1e-3:
                pts.append(_arc(v[i], u / lu, w / lw, max(th, 1e-3), min(r[i], lu, lw)))
            else:
                pts.append(v[i:i + 1])
        if len(v) > 1:
            pts.append(v[-1:])
        out.append(np.vstack(pts))
    return out


def draw_coverage(img, plan: CoveragePlan, outline_mm, holes_mm, mm_to_px) -> np.ndarray:
    """Operator plot: outline, holes, the path (edge passes and zigzags numbered in run order,
    one colour each), links thin, lifts dotted, the start circled; ``mm_to_px`` 2x3 or 3x3."""
    m = np.asarray(mm_to_px, float)
    m = m if m.shape == (3, 3) else np.vstack([m, [0, 0, 1]])

    def px(pts):
        q = np.asarray(pts, float).reshape(-1, 1, 2)
        return np.round(cv2.perspectiveTransform(q, m).reshape(-1, 2)).astype(np.int32)

    cv2.polylines(img, [px(outline_mm)], True, (0, 0, 0), 2)
    for hole in holes_mm:
        cv2.polylines(img, [px(hole)], True, (0, 0, 0), 1)
    for s in plan.segments:
        q = px(s.pts)
        col = PIECE_COLORS[s.piece % len(PIECE_COLORS)]
        if s.kind == "link":
            cv2.polylines(img, [q], False, (40, 40, 40), 1, cv2.LINE_AA)
        elif s.kind == "lift":
            for a in np.linspace(0, 1, 12)[::2]:        # dotted
                p0 = q[0] + (q[-1] - q[0]) * a
                cv2.line(img, tuple(np.int32(p0)), tuple(np.int32(p0 + (q[-1] - q[0]) / 12)),
                         (40, 40, 40), 1)
        else:
            cv2.polylines(img, [q], False, col, 2, cv2.LINE_AA)
            cv2.putText(img, str(s.piece + 1), (int(q[0, 0]) + 4, int(q[0, 1]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    if len(plan.waypoints):
        cv2.circle(img, tuple(px(plan.waypoints[:1, :2])[0].tolist()), 8, (0, 0, 255), 2)
    return img
