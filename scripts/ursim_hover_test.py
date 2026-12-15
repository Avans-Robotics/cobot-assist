"""URSim check of ur/plate2dxf_test_sim.script, run the way the pendant runs it.

Starts the scan server with the same command as docs/robot-guide.md, loads a .urp with
the two Script (File) nodes into PolyScope over the dashboard server and presses play. Checks:
no halt, the path follows the plan, the tool never goes below the parked height, nothing in
the programs folder changes, and the active TCP is still the installation's.

Dashboard loading is for URSim only: on a robot, build the program on the pendant.

    docker run -d --name ursim-ur5-511 -e ROBOT_MODEL=UR5 -p 29999:29999 \
        -p 30001-30004:30001-30004 --add-host host.docker.internal:host-gateway \
        universalrobots/ursim_e-series:5.11.11
    python scripts/ursim_hover_test.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import xmlrpc.client
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from scipy.spatial.transform import Rotation

from plate2dxf.cobot.ursim import (
    configure,
    dashboard,
    fetch_waypoints,
    follow_report,
    power_on,
    send_program,
    table_points,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ursim_b1 import LIBRARY, Messages, execute  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TEST_SCRIPT = REPO / "ur" / "plate2dxf_test_sim.script"
PARK_R, PARK_Z = 0.42, 0.08  # where the checklist parks the flange
THICKNESS_MM, HOVER_MM = 10.0, 20.0


def urp(name: str, library: str, test: str) -> bytes:
    """A .urp as PolyScope saves it, reduced to the two Script (File) nodes."""
    def node(text, file):
        return (f'<Script type="File"><cachedContents>{escape(text)}</cachedContents>'
                f"<file>/programs/plate2dxf_test/{file}</file></Script>")
    return gzip.compress((
        f'<URProgram name="{name}" installation="default" installationRelativePath="../default" '
        'directory="/programs/plate2dxf_test" createdIn="5.11.11" lastSavedIn="5.11.11">'
        '<children><InitVariablesNode/><SpecialSequence type="BeforeStart"><children>'
        f'{node(library, "plate2dxf_sand.script")}</children></SpecialSequence>'
        '<MainProgram runOnlyOnce="false" InitVariablesNode="true"><children>'
        f'{node(test, "plate2dxf_test_sim.script")}</children></MainProgram>'
        "</children></URProgram>").encode())


def docker(args, *cmd, **kw):
    return subprocess.run(["docker", "exec", args.container, *cmd], check=True, text=True,
                          capture_output=True, timeout=30, **kw).stdout


def checksums(args) -> str:
    """Program folder and controller settings; .variables without PolyScope's timestamp line."""
    return docker(args, "sh", "-c", "cd /ursim/programs/ && sha256sum default.installation "
                  "license.p7b; grep -v '^#' default.variables | sha256sum; find . -type f | "
                  "grep -v plate2dxf_test | sort; cd /ursim; "
                  "sha256sum .urcontrol/safety.conf.* .urcontrol/.tcp.conf")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--robot", default="localhost")
    ap.add_argument("--container", default="ursim-ur5-511")
    ap.add_argument("--port", type=int, default=50010)
    ap.add_argument("--plot-port", type=int, default=8090)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--park-deg", type=float, default=-90.0,
                    help="direction of the parked flange seen from the base axis; -90 is base -y")
    ap.add_argument("--max-dev", type=float, default=5.0)
    args = ap.parse_args()
    out = Path(tempfile.mkdtemp(prefix="ursim_hover_"))

    test = TEST_SCRIPT.read_text()
    default = 'global p2d_url = "http://192.168.1.10:50000/RPC2"'
    assert default in test
    test = test.replace(default, f'global p2d_url = "http://host.docker.internal:{args.port}/RPC2"')
    library = configure(LIBRARY.read_text(), p2d_auto_accept=True)  # no operator in URSim
    (out / "t.urp").write_bytes(urp("plate2dxf_test", library, test))

    # what the checklist tells the operator to run
    server = subprocess.Popen(
        [sys.executable, "-m", "plate2dxf.cli.scan_server", "--camera", "sim", "--sim-shape",
         "small", "--sim-top-mm", "10", "--method", "markers", "--port", str(args.port),
         "--plot-port",
         str(args.plot_port), "--out", str(out / "scans")])
    try:
        rpc = xmlrpc.client.ServerProxy(f"http://localhost:{args.port}/RPC2", allow_none=True)
        for _ in range(60):
            try:
                rpc.ping()
                break
            except OSError:
                time.sleep(0.5)
        dashboard(args.robot, "stop", "close popup")  # what an earlier run left open
        power_on(args.robot)
        a = np.radians(args.park_deg)
        park = [PARK_R * np.cos(a), PARK_R * np.sin(a), PARK_Z, 3.14159, 0.0, 0.0]
        q = (f"get_inverse_kin(p{[float(v) for v in park]}, "
             f"qnear={[float(np.arctan2(-np.sin(a), -np.cos(a))), -1.6, 1.6, -1.57, -1.57, 0.0]})")
        send_program(args.robot, f"def park():\n  movej({q}, a=1.0, v=1.0)\nend\n")
        time.sleep(8)
        before = checksums(args)
        docker(args, "mkdir", "-p", "/ursim/programs/plate2dxf_test")
        subprocess.run(["docker", "cp", str(out / "t.urp"), f"{args.container}:/ursim/programs/"
                        "plate2dxf_test/plate2dxf_test.urp"], check=True, timeout=30)
        reply = dashboard(args.robot, "load plate2dxf_test/plate2dxf_test.urp")
        print(reply, flush=True)
        if reply[0].startswith("Error"):
            raise SystemExit("PolyScope refused the program")
        time.sleep(3)
        run = execute("", args, send=lambda: print(dashboard(args.robot, "play"), flush=True))
        log = run["log"]

        start = log[0, 1:7]
        turn = Rotation.from_rotvec([0, 0, np.arctan2(start[1], start[0]) + np.pi / 2])
        rot = turn * Rotation.from_rotvec([np.pi, 0, 0])
        origin = start[:3] + rot.apply([-0.305, -0.205, 0.0])
        origin[2] = start[2] - (THICKNESS_MM + HOVER_MM) / 1000
        table = [*origin, *rot.as_rotvec()]
        wps = fetch_waypoints(rpc, 1)  # the test program's p2d_test_passes
        rep = follow_report(log[:, 0], table_points(log[:, 1:7], table, log[:, 7], 0.0, 1),
                            log[:, 8], wps, work_h_mm=THICKNESS_MM + HOVER_MM, land_mm=60.0,
                            land_deg=30.0)
        below_mm = float((start[2] - log[:, 3].min()) * 1000)
        reach_mm = (log[:, 1:3].max(0) - log[:, 1:3].min(0)) * 1000
        tilt = float(np.abs(log[:, 4:7] - start[3:6]).max())

        msgs = Messages(args.robot)
        msgs.start()
        send_program(args.robot, "def t():\n  textmsg(\"tcp_offset \", get_tcp_offset())\nend\n")
        time.sleep(2)
        tcp = next((x for _, _, x in msgs.items if "tcp_offset" in x), "not seen")
        page = urllib.request.urlopen(f"http://localhost:{args.plot_port}/", timeout=5).read()
        changed = before != checksums(args)
        res = {"finished": run["finished"], "halts": run["halts"], "result": rpc.status(),
               "waypoints": len(wps), "program_s": round(float(log[-1, 0] - log[0, 0]), 1),
               "lowest_below_parked_mm": round(below_mm, 2),
               "footprint_mm": [round(float(v)) for v in reach_mm],
               "tool_rotation_change_rad": round(tilt, 3), "files_changed": changed,
               "tcp_after": tcp.strip(), "plot_page_bytes": len(page)} | rep
        res["ok"] = bool(run["finished"] and not run["halts"] and len(wps) and below_mm < 1.0
                         and not changed and "p[0,0,0,0,0,0]" in tcp
                         and rep["on_plate"].get("max_mm", 1e9) <= args.max_dev)
        print(json.dumps(res, indent=1), flush=True)
        return 0 if res["ok"] else 1
    finally:
        server.terminate()
        docker(args, "rm", "-rf", "/ursim/programs/plate2dxf_test")


if __name__ == "__main__":
    raise SystemExit(main())
