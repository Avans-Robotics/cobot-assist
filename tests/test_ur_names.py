"""Our URScript must not reuse a name that an installed URCap already declares.

URCaps put their own global variables and functions in every program next to our library. A
Robotiq ``global r`` (a list) made PolyScope reject ``r = p2d_rpc.process(...)`` (a string);
URSim, without that URCap, never showed it. Every name our scripts assign, take as a
parameter or define is checked here against tests/data/urcap_names.txt."""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
URCAP_NAMES = {line.strip() for line in (REPO / "tests/data/urcap_names.txt").read_text()
             .splitlines() if line.strip() and not line.startswith("#")}

ASSIGN = re.compile(r"^\s*(?:global\s+|local\s+)?([A-Za-z_]\w*)\s*=(?!=)", re.M)
DEFINE = re.compile(r"^\s*(?:def|thread)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", re.M)


def names(script: str) -> set[str]:
    found = set(ASSIGN.findall(script))
    for name, params in DEFINE.findall(script):
        found.add(name)
        found.update(p.split("=")[0].strip() for p in params.split(",") if p.strip())
    return found


def generated_program() -> str:
    sys.path.insert(0, str(REPO / "scripts"))
    from make_robot_program import program

    poses = [{"q": [0, -90, 90, -90, -90, 0], "track_mm": 1000.0},
             {"q": [10, -90, 90, -90, -90, 0], "track_mm": 1300.0}]
    return "\n".join(program(poses, "http://pc:50000/RPC2", 50, 150, 0, skip_calib=skip,
                             track_range=(350, 4055), sand=sand, tcp_mm=125, vacuum_do=4)
                     for skip in (False, True) for sand in (False, True))


def test_names_finds_assignments_definitions_and_parameters():
    s = "def f(a, b=2):\n  global g = 1\n  x = [1]\n  if x == y:\n  end\nend\nthread t():\nend\n"
    assert names(s) == {"f", "a", "b", "g", "x", "t"}


def test_no_name_of_ours_is_declared_by_a_urcap():
    assert "r" in URCAP_NAMES  # the clash that happened
    ours = {f.name: names(f.read_text()) for f in sorted((REPO / "ur").glob("*.script"))}
    ours["make_robot_program.py program"] = names(generated_program())
    clashes = {f: sorted(n & URCAP_NAMES) for f, n in ours.items() if n & URCAP_NAMES}
    assert not clashes, f"names a URCap already declares: {clashes}"
