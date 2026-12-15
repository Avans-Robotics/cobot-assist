"""Scan server (Phase 8a): the XML-RPC calls the UR Scan subprogram makes, over real HTTP."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import xmlrpc.client

import pytest

from plate2dxf import __version__
from plate2dxf.cobot import ScanService, make_server, pose_to_list

# What URScript's get_actual_tool_flange_pose() arrives as (struct, m and rad)
POSE = {"x": 0.1, "y": -0.4, "z": 0.9, "rx": 3.1, "ry": 0.05, "rz": -0.02}


@pytest.fixture
def rpc(tmp_path):
    service = ScanService(tmp_path)
    server = make_server(service, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    yield xmlrpc.client.ServerProxy(f"http://127.0.0.1:{port}/RPC2"), tmp_path
    server.shutdown()
    server.server_close()


def test_ping(rpc):
    proxy, _ = rpc
    assert proxy.ping() == f"plate2dxf {__version__}"


def test_scan_logs_poses(rpc):
    proxy, out = rpc
    assert proxy.begin_scan("plate") == "OK"
    scan_id = proxy.status().split()[1]
    assert scan_id.startswith("plate-")
    assert proxy.capture("p0", POSE, 1200) == "OK"
    assert proxy.capture("p1", [0.2, -0.4, 0.9, 3.1, 0.0, 0.0], 1500.5) == "OK"

    rows = [json.loads(line) for line in (out / scan_id / "poses.jsonl").read_text().splitlines()]
    assert [r["pose_name"] for r in rows] == ["p0", "p1"]
    assert rows[0]["flange_pose"] == [0.1, -0.4, 0.9, 3.1, 0.05, -0.02]
    assert rows[1]["track_mm"] == 1500.5
    assert proxy.status().startswith("capture p1")


def test_errors_are_strings_not_faults(rpc):
    proxy, _ = rpc
    assert proxy.capture("p0", POSE, 0).startswith("ERROR no scan")
    assert proxy.process(10).startswith("ERROR no scan")
    assert proxy.begin_scan("foo").startswith("ERROR unknown scan kind")
    proxy.begin_scan("calib")
    assert proxy.capture("p0", {"x": 1}, 0).startswith("ERROR pose misses")
    assert proxy.capture("p0", POSE, "abc").startswith("ERROR")
    assert proxy.status().startswith("ERROR")


def test_process_stub_reports_shots(rpc):
    proxy, _ = rpc
    proxy.begin_scan("plate")
    proxy.capture("p0", POSE, 0)
    assert proxy.process(12.5) == "ERROR no camera (1 shots, thickness 12.5 mm)"


def test_new_scan_resets_shot_count(rpc):
    proxy, out = rpc
    proxy.begin_scan("plate")
    first = proxy.status().split()[1]
    proxy.capture("p0", POSE, 0)
    proxy.begin_scan("plate")
    second = proxy.status().split()[1]
    assert second != first
    assert "(0 shots" in proxy.process(10)
    assert not (out / second / "poses.jsonl").exists()


@pytest.mark.parametrize(
    "bad", [None, [1, 2, 3], "p[0,0,0,0,0,0]", [0, 0, float("nan"), 0, 0, 0]]
)
def test_pose_to_list_rejects(bad):
    with pytest.raises(ValueError):
        pose_to_list(bad)


def test_unexpected_failure_is_error_string(rpc):
    proxy, out = rpc
    proxy.begin_scan("plate")
    scan_id = proxy.status().split()[1]
    (out / scan_id).rmdir()
    (out / scan_id).write_text("not a folder")  # capture cannot write poses.jsonl
    reply = proxy.capture("p0", POSE, 0)
    assert reply.startswith("ERROR NotADirectoryError")
    assert proxy.status() == reply
    assert proxy.process().startswith("ERROR TypeError")  # wrong argument count


def test_private_attributes_not_callable(rpc):
    proxy, _ = rpc
    with pytest.raises(xmlrpc.client.Fault):
        proxy._set("x")


def test_scan_ids_unique_within_a_second(tmp_path):
    service = ScanService(tmp_path)
    ids = set()
    for _ in range(50):
        service.begin_scan("plate")
        ids.add(service.scan_id)
    assert len(ids) == 50


def test_stalled_client_does_not_block_robot(rpc):
    proxy, _ = rpc
    host, port = proxy._ServerProxy__host.split(":")
    with socket.create_connection((host, int(port))) as stalled:
        stalled.sendall(b"POST /RPC2 HTTP/1.1\r\nContent-Length: 1000\r\n\r\n<half")
        conn = http.client.HTTPConnection(host, int(port), timeout=2)  # fail, never hang
        conn.request("POST", "/RPC2", xmlrpc.client.dumps((), "ping"))
        assert "plate2dxf" in conn.getresponse().read().decode()


def test_status_answers_while_process_runs(tmp_path):
    service = ScanService(tmp_path)
    server = make_server(service, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/RPC2"
    try:
        xmlrpc.client.ServerProxy(url).begin_scan("plate")
        with service._lock:  # process waits here, as behind a long calculation
            call = threading.Thread(target=xmlrpc.client.ServerProxy(url).process, args=(10,))
            call.start()
            time.sleep(0.2)
            t0 = time.time()
            xmlrpc.client.ServerProxy(url).status()
            assert call.is_alive() and time.time() - t0 < 0.5
        call.join(5)
        assert not call.is_alive()
    finally:
        server.shutdown()
        server.server_close()
