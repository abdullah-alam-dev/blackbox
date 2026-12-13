import pytest
from fastapi.testclient import TestClient

import app as app_module
from demo.seed import seed


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = str(tmp_path_factory.mktemp("api") / "t.db")
    summary = seed(db, per_day=6, simulate_latency=False)
    assert summary["traces"] == 42 and summary["write_errors"] == 0
    with TestClient(app_module.create_app(db_path=db, autoseed=False)) as c:
        yield c


def test_index_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and "BLACK BOX" in r.text
    h = client.get("/api/health").json()
    assert h["ok"] and h["traces"] == 42 and h["seeding"] is False


def test_summary_and_timeseries(client):
    s = client.get("/api/summary").json()
    assert s["summary"]["requests"] == 42 and s["versions"] == ["1.3.0", "1.4.0"]
    assert s["by_version"]["1.3.0"]["flagged"] > 0
    assert s["summary"]["latency_p95_ms"] >= s["summary"]["latency_p50_ms"]
    days = client.get("/api/timeseries").json()
    assert len(days) == 7 and sum(d["requests"] for d in days) == 42
    assert client.get("/api/timeseries?version=1.4.0").json()[0]["day"] == "2026-12-10"


def test_trace_list_filters(client):
    flagged = client.get("/api/traces?status=flagged").json()
    assert flagged and all(t["n_unsupported"] > 0 for t in flagged)
    assert all(t["status"] == "error" for t in client.get("/api/traces?status=error").json())
    assert client.get("/api/traces?status=bogus").status_code == 422
    assert len(client.get("/api/traces?limit=5").json()) == 5


def test_trace_detail_and_reexecute(client):
    tid = client.get("/api/traces?status=flagged").json()[0]["id"]
    d = client.get(f"/api/traces/{tid}").json()
    assert d["trace"]["id"] == tid and any(not c["supported"] for c in d["claims"])
    assert d["timeline"][0]["kind"] == "request"
    r = client.post(f"/api/traces/{tid}/reexecute").json()
    assert r["replayable"] and r["identical"]
    assert client.get("/api/traces/nope").status_code == 404


def test_ask_records_a_new_trace(client):
    before = client.get("/api/health").json()["traces"]
    r = client.post("/api/ask", json={"question": "How many charts can a dashboard have?", "preset": "v2"})
    assert r.status_code == 200 and "50 charts" in r.json()["answer"]
    assert client.get("/api/health").json()["traces"] == before + 1
    assert client.get(f"/api/traces/{r.json()['trace_id']}").status_code == 200
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_eval_runs_are_real_scorecards(client):
    runs = client.get("/api/evals").json()
    assert [r["label"] for r in runs][:2] == ["release 1.3.0", "release 1.4.0"]
    assert runs[1]["metrics"]["answer_accuracy"] > runs[0]["metrics"]["answer_accuracy"]
    assert runs[1]["n_cases"] == 60
