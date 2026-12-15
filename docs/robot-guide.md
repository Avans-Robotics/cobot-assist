# Robot guide: from an empty table to a sanded plate

Step by step, for a UR e-Series robot with a D435 next to the sanding tool. Every step ends
with a check: go on only when it holds. Background: [robot-program.md](robot-program.md) (the
URScript library), [depth-scan.md](depth-scan.md) (how the plate is found).

Run on a UR10e with a linear track and a Mirka sander (PolyScope 5.10, December 2026), and on
a UR5e in hover mode (PolyScope 5.11, November 2026).

**Rules for every session**

- Everything that moves the robot starts on the pendant. The PC only answers calls.
- A hand near the emergency stop whenever the robot moves.
- A new setup runs in hover mode first: the tool follows the path above the plate, without
  force and with the sander off.
- Look at the plot on the PC before every Accept.
- With a track: the speed slider slows the arm, not the track. Leave it at 100 % and type a
  lower speed instead.
- PolyScope keeps its own copy of a script file. After every change, pick the files again in
  the Script nodes.

The commands below put everything of one session in one folder: `D=data/cell`.

## 1. Leave the robot as you found it

On a robot with production programs on it, work only in your own folder and on your own copy
of the installation. Read each dialog, never click through it.

Before touching anything:

1. Photograph the program and installation names in the header, the TCP, the network settings
   and the mounted tool. A `*` in the header means unsaved changes: ask the robot's owner first.
2. Copy the whole programs folder to a USB stick (file dialog, Copy). On a PC, inside the copy:
   `find . -type f -exec sha256sum {} + | sort -k2 > ../before.sha256`
3. If PolyScope shows **Confirm Safety Configuration** or asks for the safety password: stop and
   ask the robot's owner.

Set up your own copy:

4. New program, so that no existing program is loaded. Do not save the old one if it asks.
5. **Save Installation As**: make a folder `plate2dxf`, go into it and type a **new** file name.
   Start from the cell's own installation when you need its URCaps (track, sander).
6. Save the program with **Save Program As** in the same folder. Use **Save All** only when
   the header shows your own program and installation.

Put it back at the end:

7. Open the original installation, then the original program. Delete your folder after that.
8. Copy the programs folder to USB again, and inside that copy run
   `sha256sum -c ../before.sha256`. Nothing may be added, removed or changed, except the time
   stamp in an installation's `.variables` file.

**Check:** `before.sha256` exists and the header shows your own installation.

## 2. Network

Read the robot's IP address under Settings > System > Network. Connect the PC by Ethernet and
give it a free address in the same subnet. The robot calls the PC on port 50000, so open that
port in the firewall (Linux: `sudo ufw allow 50000/tcp`).

```bash
printf 'PolyscopeVersion\nquit\n' | nc -w 2 <robot-ip> 29999
```

**Check:** it prints the PolyScope version.

## 3. Camera

Mount the D435 next to the tool, looking along it, with slack in the cable at every joint and
strain relief at the plug. It must not move on its bracket: the calibration is only valid for
one mounting. USB 3 is best; on USB 2 the camera runs slower (colour 15 fps, depth 10 fps) and
that is enough.

```bash
pip install -e ".[realsense]"
plate2dxf-hello-camera            # writes data/hello_camera.png
```

On Linux, if no camera is found, add the device rule once and replug the camera:

```bash
echo 'SUBSYSTEMS=="usb", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0b07", MODE="0666"' \
  | sudo tee /etc/udev/rules.d/99-d435.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

**Check:** the picture is sharp, and the camera does not move when you push it.

## 4. Marker sheets

```bash
plate2dxf-make-markers --sheets 6        # data/markers/sheets.pdf and boards.json
```

Print at **100 %** (never "fit to page") on matte paper and measure the 100 mm line on every
page. If it is off, correct the printer and print again. Keep the sheets flat and whole.

**Check:** the line is 100 mm on every page.

## 5. Scan server

In its own terminal, running for the whole session:

```bash
plate2dxf-scan-server --camera d435 --boards data/markers/boards.json --out $D/scans
```

The page `http://localhost:8080` shows the plot of the latest scan. For a glossy plate, or
under ceiling lamps, see step 9.

**Check:** the log says it is listening, with method depth.

## 6. Teach the calibration poses

Lay the sheets on the table where the plates will lie, with the reference sheet (markers 0 to
3) in view. Move the arm by hand; the PC only reads the joints.

```bash
pip install -e ".[robot]"
plate2dxf-sweep teach $D/poses_calib.json --robot <robot-ip>     # add --track on a track
```

Enter records a pose, `q` ends. With `--track` it also asks the track position that the
pendant shows.

- The camera 500 to 700 mm above the sheets.
- **Turn the wrist clearly between poses.** One pose straight down, then wrist 1 and wrist 2
  about 15 degrees both ways and wrist 3 about 30 degrees both ways worked well. With 12
  degrees on wrists 1 and 2 only, the camera position was 13 mm off.
- Every pose sees at least one complete sheet, and neighbouring poses share one.
- On a track: at least three poses at one track position, and one pose about 250 mm to either
  side. The PC finds the direction of the track from these.

## 7. Teach the scan poses

The scan poses need not be the calibration poses. Teach them the same way into
`$D/poses_scan.json`.

- Every part of the table where a plate may lie must be seen in **several** shots from
  different positions. Too few shots was the main reason plates were refused on the real cell.
- Ten poses covered a table of 2000 x 1000 mm: two rows of five, 400 mm apart, with 400 mm
  between the track positions.
- At least 300 mm between the camera and the top of the plate.

## 8. Write and load the programs

One program calibrates, another scans and works on a plate. Both start in hover mode.

```bash
URL=http://<pc-ip>:50000/RPC2

# calibration, followed by a first plate with the same poses
python scripts/make_robot_program.py $D/poses_calib.json --url $URL --out $D/p2d_calib.script \
  --tcp-mm <flange to disc, mm> --hover-mm 50 --safe-mm 150

# every plate after that
python scripts/make_robot_program.py $D/poses_scan.json --url $URL --out $D/p2d_plate.script \
  --tcp-mm <flange to disc, mm> --hover-mm 50 --safe-mm 150 --skip-calib
```

Add what your cell has:

| Option | When |
|---|---|
| `--track --track-range <min> <max>` | a Festo track under the robot; the range in mm that it may use |
| `--mirka` | a Mirka sander with the Mirka Controller URCap |
| `--vacuum-do <n>` | vacuum pots on digital output n. They stay on when the program ends |

With `--track` or `--mirka` the command also writes `plate2dxf_sand.script` in `$D`; without
them use the one in `ur/`. Check the settings at the top of that file, and the input and
output numbers in the Mirka part, against your own cell
([robot-program.md](robot-program.md) section 1 and 6).

Copy the files to your folder on the robot and build this program:

```
Robot Program        (untick "Program Loops Forever", tick "Add Before Start Sequence")
  BeforeStart
    Script (File): plate2dxf_sand.script
  Script (File): p2d_calib.script           (or p2d_plate.script)
```

## 9. Calibrate and hover

Play `p2d_calib`. It asks for speed, force and passes (start with 50 mm/s, 20 N, 1 pass; the
force is not used while hovering), then visits the poses.

**Check the calibration pop-up:** `OK calibrated <n> poses, residual <r> mm rms`, with r under
1 mm and no warning about the wrist or the fit. On a track it adds `track at <a> deg to the
sheet, 1.00x mm per mm`. If not: turn the wrist further, or a pose sees no sheet. Teach again.

Then take the sheets away and lay the plate down, on pots or blocks of 30 mm or more.

**Check at Accept:** the text reads `OK <w>x<h> mm at top <t> mm (depth, table at <n>)`.

- Size and top within 10 mm of a tape measure, `table at` within 5 mm of 0.
- On the plot, the outline and the holes are where they are on the plate, and the path covers
  all of it.

After Yes the tool runs the whole path 50 mm above the plate. It should not stop on the way.

For later plates use `p2d_plate`. It has no "place the plate" pop-up: lay the plate down
before Play. The calibration holds as long as the camera stays on its bracket and the robot
and table stay where they are.

| If you see | Then |
|---|---|
| `Image(s) [n] cannot be tied to the other images` | that pose sees no sheet, or shares none with another pose |
| `Nothing higher than 20 mm above the table` | the plate lies too low or out of view: put it on blocks |
| `The table is seen at <n> mm instead of 0` | the calibration or the depth is off by that much: calibrate again |
| the shots disagree | a reflection, or something moved. Look at the shots in `$D/scans/` |
| false holes, or a glossy plate is refused | switch off the lamps above the table, and start the server with `--depth-tol-mm 8 --max-depth-mm <less than camera to floor> --max-disagree 10` |
| `no depth for shot` | the server got no depth from the camera: check the cable |
| `waypoint <k>: cannot reach` | the plate is out of the arm's reach: move it closer. Nothing has moved yet |
| a track message | the pop-up names the cause and the fix |
| an XML-RPC error, or nothing happens after the questions | the robot cannot reach the PC: address in the program, server, firewall |
| a protective stop | write down the code and the pose, do not just resume |

If depth does not work at all, the marker method is the fallback: an empty scan, a scan with the
plate, and a typed thickness, all from the calibration poses. Start the server and write the
program with `--method markers`, give the height of the pots with `--pot-mm`, and lay something
under the plate that contrasts with it (a black cloth worked).

## 10. Before the first sanding

With the disc in the air:

1. Start the sander from a program and press Stop. It must stop. Try Pause too. If it does not
   stop, keep a hand on the sander's own switch and find out why first.
2. On a track: start a small move and press Stop. The track must stop.
3. Time a track move and correct `p2d_festo_full_mm_s` (the speed at 100 %) in the library.

The script cannot switch the sander off when the program is stopped from outside; that is up
to the sander's URCap ([robot-program.md](robot-program.md) section 6.4).

A soft dummy tool (a sponge on a bracket) is a good way to try the landing and the force
without a sander: the same program with `--sand` and without `--mirka`.

## 11. Sand a scrap plate

Write the program again with `--sand` added, copy both files and pick them again. Start with
50 mm/s, 10 to 15 N, 1 pass. The force must be above the 10 N at which contact is detected.

**Check, at the landing:** it stops 30 mm above the plate, goes down slowly until it touches,
the pendant log shows `contact at <n> mm from the measured top` with n within 10, the sander
starts, and the disc moves on without stopping. Then press Stop once, halfway.

| If you see | Then |
|---|---|
| `No contact with the plate` | the measured height or `--tcp-mm` is off |
| `contact` far from 0, the same in two runs | correct it with the server's `--top-offset-mm` |
| a protective stop | write down the code, lower the force |

Optional, after a good run: `--spin-land --spin-lift` lets the sander land and lift off while
spinning. Run in the simulator only, UNVERIFIED on a real plate.

Then sand the real plate with the same program.
