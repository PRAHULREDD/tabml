"""Sandbox limits and API failure paths."""
import time

import pytest
from fastapi.testclient import TestClient

from tabml import sandbox
from tabml.api import create_app


def _run(tmp_path, code, **lim):
    i, o = tmp_path / "in", tmp_path / "out"
    i.mkdir(exist_ok=True)
    (i / "s.py").write_text(code)
    return sandbox.run(["/in/s.py"], i, o, sandbox.Limits(**lim), mode="local")


def test_local_limits(tmp_path):
    assert _run(tmp_path, "print('hi')", seconds=5).ok
    t = time.time()
    r = _run(tmp_path, "while True: pass", seconds=2)
    assert not r.ok and time.time() - t < 15, "infinite loop must be killed"
    if sandbox.resource:  # Unix only: Windows local mode has no memory or file limits
        assert not _run(tmp_path, "x = bytearray(2*1024**3)", seconds=5, memory_mb=300).ok, "huge allocation must fail"
        assert not _run(tmp_path, "open('big','wb').write(b'0'*(50*1024*1024))", seconds=5, file_mb=1).ok, "huge file write must fail"


@pytest.mark.skipif(not sandbox.docker_ready(), reason="needs Docker + built tabml-sandbox image")
def test_docker_isolation(tmp_path):
    def d(code, **lim):
        i, o = tmp_path / "in", tmp_path / "out"
        i.mkdir(exist_ok=True)
        (i / "s.py").write_text(code)
        return sandbox.run(["/in/s.py"], i, o, sandbox.Limits(**lim), mode="docker")
    assert not d("import socket; socket.create_connection(('1.1.1.1', 53), 3)").ok, "network must be blocked"
    assert not d("open('/etc/x','w').write('1')").ok, "root fs must be read-only"
    assert not d("open('/in/x','w').write('1')").ok, "input mount must be read-only"
    assert d("open('/out/x','w').write('1')").ok, "/out must be writable"
    assert not d("while True: pass", seconds=3).ok
    assert not d("x = bytearray(2*1024**3)", memory_mb=300).ok


def test_api_failures(tmp_path):
    c = TestClient(create_app(tmp_path))
    r = c.post("/v1/experiments/run", files={"file": ("d.csv", b"a,b\n1,2\n3,4\n")}, data={"target": "missing"})
    jid = r.json()["job_id"]
    for _ in range(50):
        s = c.get(f"/v1/experiments/{jid}").json()
        if s["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert s["status"] == "failed" and "missing" in s["error"]
    assert c.get(f"/v1/experiments/{jid}/leaderboard").status_code == 409
    assert c.get(f"/v1/experiments/{jid}/models/..%2Fjob.json").status_code in (404, 409)
    assert c.post("/v1/experiments/run", files={"file": ("x.exe", b"a")}, data={"target": "t"}).status_code == 400
    assert c.post("/v1/experiments/run", files={"file": ("d.csv", b"a\n1\n")}, data={"target": "a", "llm": "gemini"}).status_code == 400
    assert c.get("/v1/experiments/zzzz").status_code == 404


def test_inspect_leak_and_drop(tmp_path):
    import random
    random.seed(1)
    rows = ["id,age,noise,grade,label"]
    for i in range(300):
        y = i % 2
        rows.append(f"{i},{random.randint(20, 60)},{random.random():.3f},{'hi' if y else 'lo'},{y}")
    csv = "\n".join(rows).encode()
    c = TestClient(create_app(tmp_path))
    r = c.post("/v1/inspect", files={"file": ("d.csv", csv)})
    assert r.status_code == 200
    info = r.json()
    assert info["guessed_target"] == "label" and info["rows"] == 300 and len(info["columns"]) == 5
    fid = info["file_id"]
    lk = c.get(f"/v1/inspect/{fid}/leak", params={"target": "label"}).json()["scores"]
    assert lk["id"]["status"] == "id-like" and lk["grade"]["status"] == "drop" and lk["noise"]["status"] == "ok"
    assert c.get(f"/v1/inspect/{fid}/leak", params={"target": "nope"}).status_code == 400
    assert c.get("/v1/inspect/zzzzzzzzzzzz/leak", params={"target": "label"}).status_code == 404
    assert c.post("/v1/inspect", files={"file": ("x.exe", b"a")}).status_code == 400
    # run from file_id, user drops 'noise'
    both = c.post("/v1/experiments/run", files={"file": ("d.csv", csv)}, data={"target": "label", "file_id": fid})
    assert both.status_code == 400
    assert c.post("/v1/experiments/run", data={"target": "label", "file_id": fid, "drop": "not json"}).status_code == 400
    jid = c.post("/v1/experiments/run", data={"target": "label", "file_id": fid, "drop": '["noise"]', "top_k": 1}).json()["job_id"]
    for _ in range(300):
        s = c.get(f"/v1/experiments/{jid}").json()
        if s["status"] in ("done", "failed"):
            break
        time.sleep(0.3)
    assert s["status"] == "done", s
    assert "noise" in s["params"]["drop"]
    assert "noise" in c.get(f"/v1/experiments/{jid}/leaderboard").json()["dropped_columns"]
    assert c.get("/").status_code == 200
    # insight, history and predict on the finished job
    lb = c.get(f"/v1/experiments/{jid}/leaderboard").json()
    assert lb["insight"]["importance"] and lb["auto"]["metric"] and "confusion" in lb["insight"]
    assert c.get("/v1/runs").json()[0]["job_id"] == jid
    mid = lb["recommended"]["accuracy"]
    p = c.post(f"/v1/experiments/{jid}/predict", data={"model_id": mid}, files={"file": ("n.csv", b"age,grade,id\n30,hi,1\n40,lo,2\n")}).json()
    assert len(p["prediction"]) == 2 and set(p["prediction"]) <= {"0", "1"} and len(p["probability"]) == 2
    assert c.post(f"/v1/experiments/{jid}/predict", data={"model_id": mid}, files={"file": ("n.csv", b"zzz\n30\n")}).status_code == 400
    assert c.post(f"/v1/experiments/{jid}/predict", data={"model_id": "nope"}, files={"file": ("n.csv", b"age\n30\n")}).status_code == 404
