"""URSim checks of the B1 robot program (Phase 8e): program text, robot
messages and the logged tool path against the coverage path.

``scripts/ursim_b1.py`` sends ``ur/plate2dxf_sand.script`` plus a test body to URSim, logs
the TCP pose, the simulated track position and the program state over RTDE and compares
them here with the plan the scan server made. Apart from the three calls that talk to
URSim, everything here is pure (no robot), so it is unit tested.
"""

from __future__ import annotations

import math
import re
import socket
import struct
import time

import numpy as np

from .coverage import MOVE_LAND, blended_paths

# program state on output integer register p2d_reg (p2d_set_state)
TRAVEL, LANDING, ON_PLATE, LIFT_OFF = 0, 1, 2, 3


# ---------------------------------------------------------------- talking to URSim --

def dashboard(host: str, *cmds: str) -> list[str]:
    with socket.create_connection((host, 29999), timeout=5) as s:
        f = s.makefile("rw")
        f.readline()  # banner
        replies = []
        for cmd in cmds:
            f.write(cmd + "\n")
            f.flush()
            replies.append(f.readline().strip())
        return replies


def power_on(host: str, timeout_s: float = 60) -> None:
    dashboard(host, "close safety popup", "unlock protective stop", "power on")
    end = time.time() + timeout_s
    while time.time() < end:
        mode = dashboard(host, "robotmode")[0]
        if mode.endswith("IDLE"):
            dashboard(host, "brake release")
        if mode.endswith("RUNNING"):
            return
        time.sleep(1)
    raise RuntimeError(f"robot not RUNNING after {timeout_s} s: {mode}")


def send_program(host: str, text: str) -> None:
    with socket.create_connection((host, 30002), timeout=5) as s:
        s.sendall(text.encode())


# ------------------------------------------------------------------ program text --

def urscript_value(v) -> str:
    """Python value -> URScript literal: bool, number, string, or a 6-tuple/list as pose."""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    if isinstance(v, str):
        if '"' in v or "\n" in v:
            raise ValueError(f"URScript string cannot hold {v!r}")
        return f'"{v}"'
    if isinstance(v, (list, tuple)) and len(v) == 6:
        return "p[" + ", ".join(repr(float(x)) for x in v) + "]"
    raise ValueError(f"no URScript literal for {v!r}")


def configure(library: str, **values) -> str:
    """Set configuration variables of the library: each ``name = ...`` line at the start of
    a line gets the new value; its comment stays. Unknown names raise ValueError."""
    for name, v in values.items():
        pat = re.compile(rf"^({re.escape(name)} = )(.*?)(\s+#.*)?$", re.M)
        library, n = pat.subn(lambda m, v=v: m[1] + urscript_value(v) + (m[3] or ""),
                              library, count=1)
        if n == 0:
            raise ValueError(f"no configuration line {name!r} in the library")
    return library


def with_hooks(library: str, track: str | None = None, mirka: str | None = None) -> str:
    """The library with its simulated hooks replaced: ``track`` (the text of
    ur/plate2dxf_hooks_festo.script) and ``mirka`` (ur/plate2dxf_hooks_mirka.script), each
    from its ``# --- <kind> hooks`` line to its ``# --- end of the <kind> hooks ---`` line."""
    for kind, text in (("track", track), ("mirka", mirka)):
        if text is None:
            continue
        part = re.compile(rf"^# --- {kind} hooks.*?^# --- end of the {kind} hooks ---\n",
                          re.M | re.S)
        new = part.search(text)
        if new is None or len(part.findall(library)) != 1:
            raise ValueError(f"{kind} hooks section not found")
        library = part.sub(lambda _, n=new: n.group(0), library)
    return library


def program(name: str, library: str, body: str) -> str:
    """``def name():`` with the library and the body indented one level, as a Script node
    in BeforeStart puts it in a PolyScope program."""
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise ValueError(f"bad program name {name!r}")
    lines = [*library.splitlines(), *body.splitlines()]
    return f"def {name}():\n" + "".join(f"  {ln}\n" if ln.strip() else "\n"
                                         for ln in lines) + "end\n"


# -------------------------------------------------------------- robot messages --

def parse_messages(buf: bytes) -> tuple[list[tuple[int, str]], bytes]:
    """Robot messages (package type 20) from the primary interface stream: ``[(kind,
    text)]`` and the unparsed rest. Kinds seen in URSim 5.10: 0 textmsg, 6 error code
    (``C<code>A<argument>``, e.g. a protective stop), 7 key message
    (title + text, e.g. ``PROGRAM_XXX_STOPPED<name>``), 9 pop-up, 10 runtime exception
    (``<text>:<line>:<column>``)."""
    out = []
    while len(buf) >= 5:
        size, kind = struct.unpack(">iB", buf[:5])
        if size < 5:
            raise ValueError(f"bad package size {size}")
        if len(buf) < size:
            break
        pkt, buf = buf[:size], buf[size:]
        if kind != 20 or size < 15:
            continue
        mtype, data = pkt[14], pkt[15:]
        if mtype == 6 and len(data) >= 8:          # error code: code, argument, ...
            code, arg = struct.unpack(">ii", data[:8])
            data = f"C{code}A{arg}".encode()
        elif mtype == 7 and len(data) >= 9:        # code, argument, title size, title, text
            data = data[9:]
        elif mtype == 10 and len(data) >= 8:       # line, column, text
            line, col = struct.unpack(">ii", data[:8])
            data = data[8:] + f"{line}:{col}".encode()
        elif mtype == 9 and len(data) >= 8:        # id, flags, [title size, title], text
            data = data[8:]
            if len(data) >= 4 and data[:3] == b"\0\0\0" and data[3] <= len(data) - 4:
                data = data[4:4 + data[3]] + b": " + data[4 + data[3]:]
        out.append((mtype, data.decode("utf-8", "replace")))
    return out, buf


# ------------------------------------------------------------------- geometry --

def rotvec_matrix(rv) -> np.ndarray:
    """Axis-angle (UR rx, ry, rz) -> 3x3 rotation matrix."""
    rv = np.asarray(rv, float)
    a = float(np.linalg.norm(rv))
    if a < 1e-12:
        return np.eye(3)
    k = rv / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx


def table_points(tcp, table, track_mm, track_ref_mm: float = 0.0,
                 track_dir: int = 1) -> np.ndarray:
    """TCP poses in base (N x 6, m, rad) -> table frame points (N x 3, mm), x shifted by
    the track travel (``p2d_track_dir``): the table point the tool is over,
    z = -height."""
    tcp = np.asarray(tcp, float).reshape(-1, 6)
    r, t = rotvec_matrix(table[3:]), np.asarray(table[:3], float)
    p = (tcp[:, :3] - t) @ r * 1000.0        # r.T @ (p - t) per row
    p[:, 0] += track_dir * (np.asarray(track_mm, float) - track_ref_mm)
    return p


def fetch_waypoints(rpc, passes: int = 1) -> np.ndarray:
    """All waypoints (N x 4) as the robot fetches them from the scan server (or a
    :class:`~plate2dxf.cobot.ScanService`): blend 0 where a fetch ends included."""
    n, out = int(rpc.n_waypoints(passes)), []
    while len(out) < 4 * n:
        part = rpc.waypoints(len(out) // 4, passes)
        if not part:
            break
        out += part
    return np.asarray(out, float).reshape(-1, 4)


def _unit(d) -> np.ndarray:
    n = float(np.linalg.norm(d))
    return np.asarray(d, float) / n if n > 1e-9 else np.array([1.0, 0.0])


def diagonals(waypoints, run_mm: float, rise_mm: float, work_h_mm: float):
    """Planned landing and lift-off of each piece (from one landing waypoint to the next),
    table frame (z = -height): ``(landings, lift_offs)``, each a list of 2 x 3 arrays from
    start to end. As ``p2d_land`` / ``p2d_lift``: along the first and the last leg of the
    piece, ``run_mm`` long, ``rise_mm`` up."""
    wp = np.asarray(waypoints, float).reshape(-1, 4)
    starts = np.flatnonzero(wp[:, 3] == MOVE_LAND).tolist()
    landings, lifts = [], []
    for a, e in zip(starts, [*(s - 1 for s in starts[1:]), len(wp) - 1], strict=True):
        p, q = wp[a, :2], wp[e, :2]
        u = _unit(wp[a + 1, :2] - p) if e > a else np.array([1.0, 0.0])
        landings.append(np.array([[*(p - u * run_mm), -work_h_mm - rise_mm], [*p, -work_h_mm]]))
        u = _unit(q - wp[e - 1, :2]) if e > a else u
        lifts.append(np.array([[*q, -work_h_mm], [*(q + u * run_mm), -work_h_mm - rise_mm]]))
    return landings, lifts


def distance_to_polylines(pts, polylines) -> np.ndarray:
    """Shortest distance of each point to any segment of the polylines (same dimension)."""
    pts = np.asarray(pts, float)
    best = np.full(len(pts), np.inf)
    for poly in polylines:
        poly = np.asarray(poly, float)
        if len(poly) == 1:
            poly = np.vstack([poly, poly])
        a, b = poly[:-1], poly[1:]
        ab = b - a
        ll = np.maximum((ab * ab).sum(1), 1e-12)
        t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(2) / ll, 0, 1)
        d = np.linalg.norm(pts[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)
        best = np.minimum(best, d.min(1))
    return best


def resample(poly, step_mm: float) -> np.ndarray:
    """Points along a polyline at most ``step_mm`` apart, ends included."""
    poly = np.asarray(poly, float)
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:], strict=True):
        n = max(int(math.ceil(np.linalg.norm(b - a) / step_mm)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def _stats(d) -> dict:
    d = np.asarray(d, float)
    if not len(d):
        return {"n": 0}
    return {"n": int(len(d)), "max_mm": round(float(d.max()), 2),
            "p99_mm": round(float(np.percentile(d, 99)), 2),
            "mean_mm": round(float(d.mean()), 2)}


def speed_report(t_s, pts_mm, state, waypoints, speed_mm_s: float, *,
                 ramp_mm: float = 15.0, band: float = 0.2, still_mm_s: float = 5.0) -> dict:
    """Tool speed on the plate (design: smooth, even sanding) from the logged table points.

    - ``speed``: percentiles of the xy speed on the plate, away from the points where the
      plan stops (blend 0: piece ends, a pass's turning point, a fetch's end) by
      ``ramp_mm``; ``in_band``: the share of that time within ``band`` of ``speed_mm_s``;
    - ``stops``: the longest time the tool stood still (below ``still_mm_s``) on the plate,
      and how often it stood still at all."""
    t, pts, state = np.asarray(t_s, float), np.asarray(pts_mm, float), np.asarray(state)
    wp = np.asarray(waypoints, float).reshape(-1, 4)
    if len(t) < 3:
        return {"speed": {"n": 0}, "stops": {"n": 0, "longest_s": 0.0}}
    v = np.linalg.norm(np.gradient(pts[:, :2], t, axis=0), axis=1)
    on = state == ON_PLATE
    stop_pts = wp[wp[:, 2] == 0, :2]
    far = distance_to_polylines(pts[:, :2], [p[None] for p in stop_pts]) > ramp_mm \
        if len(stop_pts) else np.ones(len(t), bool)
    cruise = v[on & far]
    rep = {"speed": {"n": int(len(cruise))}}
    if len(cruise):
        p1, p50, p99 = np.percentile(cruise, [1, 50, 99])
        rep["speed"] |= {"p1_mm_s": round(float(p1), 1), "median_mm_s": round(float(p50), 1),
                         "p99_mm_s": round(float(p99), 1),
                         "in_band": round(float((np.abs(cruise / speed_mm_s - 1) <= band)
                                                .mean()), 4)}
    still = on & (v < still_mm_s)
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    spans = [float(t[e - 1] - t[s]) for s, e in zip(edges[::2], edges[1::2], strict=True)]
    rep["stops"] = {"n": len(spans), "longest_s": round(max(spans, default=0.0), 3)}
    return rep


def follow_report(t_s, pts_mm, state, waypoints, *, work_h_mm: float, land_mm: float,
                  land_deg: float, speed_mm_s: float | None = None) -> dict:
    """Logged tool path (times, table points N x 3, states) against the waypoints the robot
    fetched (:func:`fetch_waypoints`).

    - ``on_plate``: xy distance of every on-plate sample to the planned path, corners
      rounded as movep blends them; ``height``: its height error;
    - ``missed``: how far each point of the plan (every 2 mm) is from the nearest
      on-plate sample (a skipped piece shows here);
    - ``landing`` / ``lift_off``: 3D distance to the planned diagonals;
    - with ``speed_mm_s``: :func:`speed_report`."""
    t_s, pts, state = np.asarray(t_s, float), np.asarray(pts_mm, float), np.asarray(state)
    paths = blended_paths(waypoints)
    on = state == ON_PLATE
    rep = {"on_plate": _stats(distance_to_polylines(pts[on, :2], paths)),
           "height": _stats(np.abs(pts[on, 2] + work_h_mm))}
    plan_pts = np.vstack([resample(p, 2.0) for p in paths])
    rep["missed"] = _stats(distance_to_polylines(plan_pts, [pts[on, :2]]) if on.sum() > 1
                           else np.full(len(plan_pts), np.inf))
    a = math.radians(land_deg)
    landings, lifts = diagonals(waypoints, land_mm * math.cos(a), land_mm * math.sin(a),
                                work_h_mm)
    rep["landing"] = _stats(distance_to_polylines(pts[state == LANDING], landings))
    rep["lift_off"] = _stats(distance_to_polylines(pts[state == LIFT_OFF], lifts))
    busy = np.flatnonzero(state != TRAVEL)
    rep["sanding_s"] = round(float(t_s[busy[-1]] - t_s[busy[0]]), 1) if len(busy) else 0.0
    rep["pieces"] = len(paths)
    if speed_mm_s:
        rep |= speed_report(t_s, pts, state, waypoints, speed_mm_s)
    return rep
