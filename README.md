# cobot-assist

Scan a flat plate with a depth camera on a cobot, get its outline and holes as DXF and STEP,
and sand it along a path that follows its real shape.

The operator lays a plate anywhere on the table and presses Play. The robot moves an Intel
RealSense D435 over the table, the PC finds the plate by its height above the table, writes
the DXF and STEP and plans a sanding path. After the operator accepts the plan on the pendant,
the robot sands the plate with a Mirka sander. Nobody types in sizes, and the plate may have
any outline, with holes.

```
 robot program (pendant)                        PC: plate2dxf-scan-server
   calibrate on marker sheets (once)     -->      camera and table in the robot base
   photo and depth at every scan pose    -->      plate, holes, height  ->  DXF, STEP
   check the whole path, ask "Accept"    <--      sanding path, plot on a web page
   land, sand, lift off                  <--      waypoints
```

The robot program is in charge of all motion. The PC only answers its calls (XML-RPC), so
everything also runs against a simulated robot and a simulated camera.

## Status (December 2026)

Tested for one day on a UR10e (PolyScope 5.10) on a linear track, with a Mirka sander and
plates on vacuum pots.

| Works on the real cell | Does not work yet |
|---|---|
| Calibration on printed marker sheets | A failed scan stops the program, the operator has to start again |
| Scan of a 2000 x 1000 mm table from 10 poses | Glossy plates: lamps mirrored in the plate give false holes |
| A U-shaped plate (710 x 330 mm) scanned five times in different places and sanded | A small curved plate and a glossy white plate gave no usable path: too few, quickly chosen scan poses |
| Path in one movement: edge pass, zigzag, no lifting | Plates longer than the arm's reach from one track position |

Open work is in the [issues](../../issues), limits with numbers are in
[docs/known-limitations.md](docs/known-limitations.md).

> **Safety.** This is a research prototype, not a product. A cobot's force limits do not
> protect anyone from a spinning sanding disc. Do a risk assessment of your own cell first,
> start every new setup in hover mode, and keep a hand near the emergency stop.

## Install

Python 3.10 or later. Developed and used on Linux; not tried on Windows yet.

```bash
python -m venv .venv
. .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -e ".[dev,markers,step]"     # add realsense (D435), robot (ur_rtde) or gui (PySide6)
```

Do not install `opencv-python` next to `opencv-contrib-python` in one environment: the marker
detection needs the second one.

If ROS is active in your terminal, run `unset PYTHONPATH` first: its packages break the tests.

## Try it without hardware

```bash
python -m pytest                                  # about 3 minutes
python scripts/plot_coverage.py --examples --out data/coverage   # sanding paths on 8 shapes
plate2dxf-run --overlay data/overlay.png          # synthetic photo pair -> data/plate.dxf
```

The whole robot program in UR's own simulator (Docker):

```bash
docker compose -f sim/ursim/docker-compose.yml up -d     # http://localhost:6080/vnc.html
python scripts/ursim_b1.py --shape holes --modes notrack
```

A fresh simulator refuses to move until you confirm its safety configuration once in
PolyScope.

## Use it on a robot

Follow [docs/robot-guide.md](docs/robot-guide.md): backup, network, camera, calibration, scan,
hover, and only then sanding. In short:

```bash
plate2dxf-make-markers --sheets 6                 # print at 100 %, measure the 100 mm line
plate2dxf-scan-server --camera d435 --boards data/markers/boards.json --out data/cell/scans
plate2dxf-sweep teach data/cell/poses.json --robot <robot-ip>
python scripts/make_robot_program.py data/cell/poses.json \
    --url http://<pc-ip>:50000/RPC2 --out data/cell/plate2dxf.script
```

## Photo tools, without a robot program

The project started with ordinary photos: one of the empty table, one with the plate, and the
difference is the plate. These tools still work and need no depth camera. How they work:
[docs/pipeline.md](docs/pipeline.md).

| Command | Does |
|---|---|
| `plate2dxf-hello-camera` | one photo from the D435, to check the camera |
| `plate2dxf-two-shot` | take the photo pair |
| `plate2dxf-run` | photo pair to DXF and STEP |
| `plate2dxf-gui` | the same in a window, with review before export |
| `plate2dxf-sweep` | several photo pairs stitched, for plates larger than one photo ([docs/sweep-design.md](docs/sweep-design.md)) |

Every command explains its options with `--help` (the GUI has none).

```bash
plate2dxf-two-shot --source realsense --out-dir data/job1
plate2dxf-run --source file --empty data/job1/empty.png --plate data/job1/plate.png \
    --board data/markers/board.json --overlay data/job1/overlay.png --out data/job1/plate.dxf --step
```

## Output

- **DXF** (R2010, mm): one closed `LWPOLYLINE` per contour, the outline on layer
  `PLATE_OUTLINE`, holes on `PLATE_HOLES`. Origin at the reference marker.
- **STEP** (AP214, mm): the same outline as a solid, extruded by the plate thickness.

## Continue with this project

Start with [CONTRIBUTING.md](CONTRIBUTING.md): a map of the code, how to test, and how changes
get into `main`.

| Document | For |
|---|---|
| [docs/robot-guide.md](docs/robot-guide.md) | running it on a robot, step by step |
| [docs/robot-program.md](docs/robot-program.md) | the URScript library: settings, calls, track and sander hooks |
| [docs/robot-design.md](docs/robot-design.md) | what runs where, the path planner, the calls between robot and PC |
| [docs/depth-scan.md](docs/depth-scan.md) | how the plate is found, and what that tolerates |
| [docs/requirements.md](docs/requirements.md) | what the software was asked to do (R1.1 and so on) |
| [docs/known-limitations.md](docs/known-limitations.md) | measured limits |
| [docs/how-to-change-camera.md](docs/how-to-change-camera.md) | using another camera |

## License

[GNU AGPL v3](LICENSE): you may use, change and share this, also commercially. If you
distribute a changed version, or let others use one over a network, you must share its source
under the same license.
