"""End-to-end through the HTTP API with the scripted stub LLM (no network)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import llm as llm_module
from app.llm import LLMError
from tests.fake_llm import FakeLLM

SAMPLE = Path(__file__).resolve().parent.parent / "static" / "samples" / "quadratic_sign_error.jpg"


@pytest.fixture()
def fake():
    f = FakeLLM()
    llm_module.set_llm(f)
    yield f
    llm_module.set_llm(None)


@pytest.fixture()
def client(fake):
    from app.main import app
    with TestClient(app) as c:
        yield c


def start(client):
    with open(SAMPLE, "rb") as fh:
        r = client.post("/api/sessions", files=[("images", ("q.jpg", fh, "image/jpeg"))], data={"language": "english"})
    assert r.status_code == 200, r.text
    data = r.json()
    lines = [{"n": l["n"], "text": l["text"], "crossed_out": l["crossed_out"]} for l in data["read"]["lines"]]
    r = client.post(f"/api/sessions/{data['session_id']}/confirm", json={"problem_statement": data["read"]["problem_statement"], "lines": lines})
    assert r.status_code == 200, r.text
    return data["session_id"], r.json()


def say(client, sid, text):
    r = client.post(f"/api/sessions/{sid}/messages", data={"text": text})
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    assert client.get("/api/health").json()["llm_configured"] is True


def test_index_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "Seekho" in r.text
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_diagnosis_highlights_line_and_hides_answer(client):
    sid, data = start(client)
    d = data["diagnosis"]
    assert d["first_error_line"] == 4 and d["highlight"] is not None
    blob = str(data)
    for secret in ("reference", "corrected_step", "x = (5 ± 1) / 2", "When b is negative", "x = 2 or x = 3"):
        assert secret not in blob, secret
    assert data["state"]["takeaway_rule"] is None
    assert data["state"]["stage"] == "fixing"


def test_quick_student_path(client):
    sid, _ = start(client)
    r = say(client, sid, "oh it should be x = (5 ± 1)/2 because -b = 5")
    assert r["state"]["stage"] == "continue"
    r = say(client, sid, "so x = 3 or x = 2")
    assert r["state"]["stage"] == "done"
    assert r["state"]["takeaway_rule"]


def test_confused_student_path_escalates_to_show_step(client):
    sid, _ = start(client)
    moves = [say(client, sid, "I don't understand")["state"]["move"] for _ in range(4)]
    assert moves == ["FOCUS", "CONCEPT", "PARALLEL_EXAMPLE", "SHOW_STEP"]


def test_leak_guard_replaces_leaking_reply(client, fake):
    sid, _ = start(client)
    fake.leak_mode = True
    r = say(client, sid, "just tell me the answer")
    assert "x = 3" not in r["message"]
    assert "[offline stub" not in r["message"]  # fell back to the safe template


def test_unknown_session_404(client):
    r = client.post("/api/sessions/nope/messages", data={"text": "hi"})
    assert r.status_code == 404


def test_message_before_confirm_409(client):
    with open(SAMPLE, "rb") as fh:
        sid = client.post("/api/sessions", files=[("images", ("q.jpg", fh, "image/jpeg"))]).json()["session_id"]
    r = client.post(f"/api/sessions/{sid}/messages", data={"text": "hi"})
    assert r.status_code == 409


def test_empty_and_too_long_messages(client):
    sid, _ = start(client)
    assert client.post(f"/api/sessions/{sid}/messages", data={"text": "  "}).status_code == 400
    assert client.post(f"/api/sessions/{sid}/messages", data={"text": "x" * 5000}).status_code == 400


def test_non_image_upload_rejected(client):
    r = client.post("/api/sessions", files=[("images", ("a.txt", b"hello", "text/plain"))])
    assert r.status_code == 400 and "error" in r.json()


def test_too_many_images(client):
    data = SAMPLE.read_bytes()
    files = [("images", (f"{i}.jpg", data, "image/jpeg")) for i in range(4)]
    assert client.post("/api/sessions", files=files).status_code == 400


def test_llm_error_is_friendly(client, fake):
    fake.fail_with = LLMError("The tutor is very busy right now.", 429)
    with open(SAMPLE, "rb") as fh:
        r = client.post("/api/sessions", files=[("images", ("q.jpg", fh, "image/jpeg"))])
    assert r.status_code == 429 and "busy" in r.json()["error"]


def test_no_lines_is_not_gradable(client):
    with open(SAMPLE, "rb") as fh:
        sid = client.post("/api/sessions", files=[("images", ("q.jpg", fh, "image/jpeg"))]).json()["session_id"]
    r = client.post(f"/api/sessions/{sid}/confirm", json={"problem_statement": "Solve x^2 = 4", "lines": []})
    assert r.json()["state"]["stage"] == "not_gradable"


def test_correct_verdict_path(client, fake):
    fake.diagnosis_overrides = {"verdict": "correct", "first_error_line": None, "error_type": "none",
                                "student_final_answer": [{"variable": "x", "value": "2"}, {"variable": "x", "value": "3"}],
                                "step_sympy": []}
    sid, data = start(client)
    assert data["state"]["stage"] == "correct"
    assert data["diagnosis"]["verdict"] == "correct"


def test_hallucinated_correct_verdict_triggers_rediagnosis(client, fake):
    # Model says "correct" but SymPy sees the student's -2, -3 do not match 2, 3 -> re-diagnose once.
    fake.diagnosis_overrides = {"verdict": "correct"}
    sid, data = start(client)
    assert sum(1 for c in fake.calls if c["kind"] == "Diagnosis") == 2
    second = [c for c in fake.calls if c["kind"] == "Diagnosis"][1]["messages"][0]["content"]
    assert "SymPy" in second
