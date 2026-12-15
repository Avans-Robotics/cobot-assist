"""Simulated Festo track drive for URSim, as its URCap looks from a robot program.

Runs inside the URSim container:

    docker cp sim/ursim/fake_festo.py <container>:/tmp/ && docker exec -d <container> \
        python3 /tmp/fake_festo.py

- Text commands on TCP port 59898, one per line: ``<Move|Enable|Home>|<position um>|<speed
  %>|<mode>|Absolute|false``; 100 % is ``--full-mm-s``. The answer is three bytes when the command is done, the
  first one the status: 1 done, 2 the drive did not become ready (Enable without load supply,
  after ``--enable-timeout``), 3 the command server's own timeout (``--server-timeout``, the
  URCap's 130 s; the command runs on), 4 movement interrupted (a new Move while moving), 5
  drive in error (Move while not enabled or not homed). ``--early-done``: a Move is answered 1
  as soon as it is accepted, while the track still runs (the real URCap may answer this early).
- Position and speed must be Java integers
  and a line needs six fields, else the connection is closed without an answer; a line that
  contains "true" is answered 1 at once and clears a left-over answer (``--stale N``: the
  first other command is answered N at once, as a status kept from earlier).
- The position goes to the robot's own Modbus server (127.0.0.1:502): register 200 in whole
  mm at ``--rate`` Hz (the program reads it as signal "trackpos"), register 201 the status
  word (bit 2 motion complete, bit 4 busy, bit 7 homed, bit 8 enabled, bit 9 open, bit 12
  load supply), register 202 the true position in 0.1 mm at 125 Hz (for the test log only;
  the real drive has no such register). ``--dead-link``: 200 and 201 read 0, as when the
  URCap's link to the drive is dead. ``--not-ready``: no load supply (bit 12 off).

Python 3 standard library only.
"""

import argparse
import socket
import struct
import threading
import time

FULL_MM_S = 250.0
OPT = {"stale": 0, "enable_timeout": 10.0, "server_timeout": 130.0, "home_mm_s": 200.0,
       "dead_link": False}


class Drive:
    def __init__(self, pos_mm, accel, homed):
        self.pos, self.target, self.speed, self.v = float(pos_mm), float(pos_mm), 0.0, 0.0
        self.accel, self.enabled, self.homed = accel, False, homed
        self.ready, self.homing = True, False
        self.lock = threading.Lock()

    def step(self, dt):
        with self.lock:
            d = self.target - self.pos
            if abs(d) < 1e-6:
                self.v = 0.0
                if self.homing:
                    self.homing, self.homed = False, True
                return
            brake = (2 * self.accel * abs(d)) ** 0.5          # speed from which we can still stop
            want = min(self.speed, brake)
            self.v = min(want, self.v + self.accel * dt)
            move = min(self.v * dt, abs(d))
            self.pos += move if d > 0 else -move

    def moving(self):
        return abs(self.target - self.pos) > 1e-6

    def status(self):
        busy = self.moving()
        return (0 if busy else 1 << 2) | (1 << 4 if busy else 0) | \
            (1 << 7 if self.homed else 0) | (3 << 8 if self.enabled else 0) | \
            (1 << 12 if self.ready else 0)


def modbus_writer(drive, host, rate):
    """Registers 200 (mm, at ``rate`` Hz), 201 (status) and 202 (0.1 mm, every cycle)."""
    sock, tid, last = None, 0, 0.0
    while True:
        try:
            if sock is None:
                sock = socket.create_connection((host, 502), timeout=2)
            now = time.time()
            slow = now - last >= 1.0 / rate
            if slow:
                last = now
            regs = [(200, 0 if OPT["dead_link"] else int(round(drive.pos))),
                    (201, 0 if OPT["dead_link"] else drive.status())] if slow else []
            for reg, val in [*regs, (202, int(round(drive.pos * 10)))]:
                tid = (tid + 1) & 0xFFFF
                sock.sendall(struct.pack(">HHHBBHH", tid, 0, 6, 255, 6, reg, val & 0xFFFF))
                sock.recv(64)
        except OSError:
            sock = None
            time.sleep(0.5)
        time.sleep(0.008)


def serve(conn, drive, early=False):
    try:
        _serve(conn, drive, early)
    except OSError:                               # the client went away
        pass


def _serve(conn, drive, early):
    buf = b""
    conn.settimeout(0.02)
    pending, kind, since = False, "", 0.0
    while True:
        try:
            data = conn.recv(1024)
            if not data:
                return
            buf += data
        except TimeoutError:
            pass
        except OSError:
            return
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            text = line.decode("ascii", "replace").strip()
            if not text:
                continue
            parts = text.split("|")
            print(time.strftime("%H:%M:%S"), parts, f"at {drive.pos:.1f}", flush=True)
            try:                                  # MotorCommand: Integer.parseInt, 6 fields
                pos_um, pct = int(parts[1]), int(parts[2])
                parts[5]
            except (ValueError, IndexError):
                conn.close()                      # the handler dies: no answer
                return
            if "true" in text:                    # answered at once
                time.sleep(0.05)
                OPT["stale"] = 0
                conn.sendall(bytes([1, 0, 0]))
                continue
            if OPT["stale"]:                      # the URCap's status string from earlier
                time.sleep(0.05)
                conn.sendall(bytes([OPT["stale"], 0, 0]))
                OPT["stale"] = 0
            if pending:                           # a command while one runs: the old one ends
                conn.sendall(bytes([4, 0, 0]))
            with drive.lock:
                if parts[0] == "Enable":
                    drive.enabled = drive.ready
                elif parts[0] == "Home":
                    drive.homed, drive.homing = False, True
                    drive.target, drive.speed = 0.0, OPT["home_mm_s"]
                elif parts[0] == "Move" and drive.enabled and drive.homed:
                    drive.target = pos_um / 1000.0
                    drive.speed = FULL_MM_S * min(max(pct, 0), 100) / 100.0
                    if early:
                        conn.sendall(bytes([1, 0, 0]))
                        continue
                elif parts[0] == "Move":
                    conn.sendall(bytes([5, 0, 0]))  # drive in error: not enabled or not homed
                    continue
            pending, kind, since = True, parts[0], time.time()
        if not pending:
            continue
        waited = time.time() - since
        if kind == "Enable" and not drive.enabled:
            if waited > OPT["enable_timeout"]:
                conn.sendall(bytes([2, 0, 0]))    # "Command not Successful"
                pending = False
        elif waited > OPT["server_timeout"]:
            conn.sendall(bytes([3, 0, 0]))        # the handler gives up; the drive runs on
            pending = False
        elif not drive.moving() and not drive.homing:
            time.sleep(0.05)                      # the drive reports "done" a little late
            conn.sendall(bytes([1, 0, 0]))
            pending = False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=59898)
    ap.add_argument("--modbus", default="127.0.0.1")
    ap.add_argument("--start-mm", type=float, default=1000.0)
    ap.add_argument("--accel", type=float, default=500.0, help="mm/s^2")
    ap.add_argument("--rate", type=float, default=10.0, help="Hz of the position register")
    ap.add_argument("--not-homed", action="store_true")
    ap.add_argument("--full-mm-s", type=float, default=250.0, help="speed at 100 %%")
    ap.add_argument("--early-done", action="store_true",
                    help="answer a Move with 1 when accepted, not when the track stands")
    ap.add_argument("--stale", type=int, default=0,
                    help="answer the first command with this byte at once (left over)")
    ap.add_argument("--enable-timeout", type=float, default=10.0)
    ap.add_argument("--server-timeout", type=float, default=130.0)
    ap.add_argument("--home-mm-s", type=float, default=200.0)
    ap.add_argument("--dead-link", action="store_true")
    ap.add_argument("--not-ready", action="store_true", help="no load supply (bit 12 off)")
    a = ap.parse_args()
    global FULL_MM_S
    FULL_MM_S = a.full_mm_s
    OPT.update(stale=a.stale, enable_timeout=a.enable_timeout, server_timeout=a.server_timeout,
               home_mm_s=a.home_mm_s, dead_link=a.dead_link)
    drive = Drive(a.start_mm, a.accel, not a.not_homed)
    drive.ready = not a.not_ready

    def run():
        t = time.time()
        while True:
            time.sleep(0.002)
            now = time.time()
            drive.step(now - t)
            t = now

    threading.Thread(target=run, daemon=True).start()
    threading.Thread(target=modbus_writer, args=(drive, a.modbus, a.rate), daemon=True).start()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port))
    srv.listen(2)
    print("fake Festo on port", a.port, flush=True)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=serve, args=(conn, drive, a.early_done), daemon=True).start()


if __name__ == "__main__":
    main()
