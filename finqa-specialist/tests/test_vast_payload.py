"""Payload transport over the instance log (scripts/cloud/vast_run.py): several payloads may appear in one log."""
import base64
import io
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "cloud"))
import vast_run  # noqa: E402


def _payload_lines(files: dict) -> list:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(f"payload/{name}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    b64 = base64.b64encode(buf.getvalue()).decode()
    rows = [b64[i:i + 76] for i in range(0, len(b64), 76)]
    return ([f"[finqa-rl 00:00:00] PAYLOAD_BEGIN {len(buf.getvalue())} bytes"]
            + [f"@P@ {i + 1:06d} {r}" for i, r in enumerate(rows)] + ["[finqa-rl 00:00:00] PAYLOAD_END"])


def test_last_complete_payload_wins(tmp_path, monkeypatch):
    early = _payload_lines({"a.json": b"early" * 50})
    final = _payload_lines({"a.json": b"final", "b.json": b"x" * 3000})
    log = "\n".join(["noise"] + early + ["more noise"] + final + ["[finqa-rl] FINQA_JOB_DONE"])
    monkeypatch.setattr(vast_run, "ROOT", tmp_path)
    monkeypatch.setattr(vast_run, "PAYLOAD_DIR", "out")
    assert vast_run.extract_payload(log)
    assert (tmp_path / "out" / "a.json").read_bytes() == b"final"
    assert (tmp_path / "out" / "b.json").exists()


def test_truncated_final_falls_back_to_previous_complete(tmp_path, monkeypatch):
    early = _payload_lines({"a.json": b"early"})
    final = _payload_lines({"a.json": b"final" * 500})
    log = "\n".join(early + final[1:])        # the log tail cut off the final payload's BEGIN line
    monkeypatch.setattr(vast_run, "ROOT", tmp_path)
    monkeypatch.setattr(vast_run, "PAYLOAD_DIR", "out")
    block = vast_run.last_payload_block(log)
    assert block.splitlines()[-1].endswith("PAYLOAD_END") and len(block.splitlines()) == len(early)
    assert vast_run.extract_payload(log)
    assert (tmp_path / "out" / "a.json").read_bytes() == b"early"


def test_incomplete_payload_rejected(tmp_path, monkeypatch):
    lines = _payload_lines({"a.json": b"y" * 5000})
    del lines[3]                               # a missing chunk
    monkeypatch.setattr(vast_run, "ROOT", tmp_path)
    monkeypatch.setattr(vast_run, "PAYLOAD_DIR", "out")
    assert not vast_run.extract_payload("\n".join(lines))
    assert not vast_run.extract_payload("no payload here")


def test_last_chance_payload_never_raises(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("network down")
    monkeypatch.setattr(vast_run, "fetch_logs", boom)
    monkeypatch.setattr(vast_run, "ROOT", tmp_path)
    assert vast_run.last_chance_payload(1) is False


def test_destroy_retries_then_records(tmp_path, monkeypatch):
    calls = []

    class R:
        def __init__(self, code):
            self.status_code, self.ok = code, 200 <= code < 300

    def api(method, path, **k):
        calls.append(method)
        if len(calls) < 3:
            raise ConnectionError("transient")
        return R(200)
    state = {"instance_id": 1}
    monkeypatch.setattr(vast_run, "api", api)
    monkeypatch.setattr(vast_run, "load_state", lambda: dict(state))
    monkeypatch.setattr(vast_run, "save_state", lambda s: state.update(s))
    monkeypatch.setattr(vast_run.time, "sleep", lambda s: None)
    vast_run.destroy(1, "test")
    assert len(calls) == 3 and state["destroyed"] is True
