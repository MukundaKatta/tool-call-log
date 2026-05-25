"""Tests for tool-call-log."""

import json
import sys
import os
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from tool_call_log import (
    ToolCallLogError,
    ToolCallLogger,
    ToolCallRecord,
    load_tool_log,
)


def tmp_path_fn():
    f = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=True)
    p = Path(f.name)
    f.close()
    return p


# ---------------------------------------------------------------------------
# log() — basic
# ---------------------------------------------------------------------------

def test_log_creates_file():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        lg.log("search", {"q": "hello"}, result="ok")
        assert p.exists()
    finally:
        p.unlink(missing_ok=True)


def test_log_returns_record():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        rec = lg.log("search", {"q": "test"}, result=42)
        assert isinstance(rec, ToolCallRecord)
        assert rec.name == "search"
        assert rec.args == {"q": "test"}
        assert rec.result == 42
    finally:
        p.unlink(missing_ok=True)


def test_log_appends_multiple():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        lg.log("a", {}, result=1)
        lg.log("b", {}, result=2)
        recs = lg.records()
        assert len(recs) == 2
        assert recs[0].name == "a"
        assert recs[1].name == "b"
    finally:
        p.unlink(missing_ok=True)


def test_log_error_field():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        rec = lg.log("failing_tool", {}, error="timeout")
        assert rec.error == "timeout"
        assert rec.ok is False
    finally:
        p.unlink(missing_ok=True)


def test_log_ok_when_no_error():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        rec = lg.log("tool", {}, result="done")
        assert rec.ok is True
    finally:
        p.unlink(missing_ok=True)


def test_log_call_id():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        rec = lg.log("tool", {}, call_id="toolu_abc123")
        assert rec.call_id == "toolu_abc123"
    finally:
        p.unlink(missing_ok=True)


def test_log_duration_ms_positive():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        rec = lg.log("tool", {})
        assert rec.duration_ms is not None
        assert rec.duration_ms >= 0
    finally:
        p.unlink(missing_ok=True)


def test_log_duration_ms_custom_timestamps():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        rec = lg.log("tool", {}, started_at=1000.0, ended_at=1001.5)
        assert rec.duration_ms == pytest.approx(1500.0)
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# meta
# ---------------------------------------------------------------------------

def test_instance_meta_merged():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p, meta={"run_id": "r1"})
        rec = lg.log("tool", {})
        assert rec.meta["run_id"] == "r1"
    finally:
        p.unlink(missing_ok=True)


def test_call_meta_merged():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p, meta={"run_id": "r1"})
        rec = lg.log("tool", {}, meta={"turn": 3})
        assert rec.meta["run_id"] == "r1"
        assert rec.meta["turn"] == 3
    finally:
        p.unlink(missing_ok=True)


def test_call_meta_overrides_instance():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p, meta={"x": "default"})
        rec = lg.log("tool", {}, meta={"x": "override"})
        assert rec.meta["x"] == "override"
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# context manager record()
# ---------------------------------------------------------------------------

def test_record_logs_on_exit():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        with lg.record("search", {"q": "foo"}) as r:
            r.result = "bar"
        recs = lg.records()
        assert len(recs) == 1
        assert recs[0].result == "bar"
    finally:
        p.unlink(missing_ok=True)


def test_record_measures_duration():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        with lg.record("slow_tool", {}) as r:
            time.sleep(0.01)
            r.result = "done"
        recs = lg.records()
        assert recs[0].duration_ms is not None
        assert recs[0].duration_ms >= 10
    finally:
        p.unlink(missing_ok=True)


def test_record_logs_error_on_exception():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        with pytest.raises(ValueError):
            with lg.record("bad_tool", {}) as r:
                raise ValueError("boom")
        recs = lg.records()
        assert len(recs) == 1
        assert recs[0].error == "boom"
        assert recs[0].ok is False
    finally:
        p.unlink(missing_ok=True)


def test_record_reraises_exception():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        with pytest.raises(RuntimeError, match="fail"):
            with lg.record("tool", {}) as r:
                raise RuntimeError("fail")
    finally:
        p.unlink(missing_ok=True)


def test_record_args_accessible():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        with lg.record("tool", {"key": "val"}) as r:
            assert r.args["key"] == "val"
            r.result = "ok"
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# records() / load_tool_log
# ---------------------------------------------------------------------------

def test_records_empty_when_no_file():
    p = tmp_path_fn()
    lg = ToolCallLogger(p)
    assert lg.records() == []


def test_file_is_valid_jsonl():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        lg.log("tool_a", {"x": 1}, result=True)
        lg.log("tool_b", {"y": 2}, result=False)
        lines = [l for l in p.read_text().splitlines() if l.strip()]
        for line in lines:
            obj = json.loads(line)
            assert "name" in obj
            assert "args" in obj
    finally:
        p.unlink(missing_ok=True)


def test_load_tool_log_convenience():
    p = tmp_path_fn()
    try:
        lg = ToolCallLogger(p)
        lg.log("search", {"q": "hello"}, result=["r1", "r2"])
        recs = load_tool_log(p)
        assert len(recs) == 1
        assert recs[0].result == ["r1", "r2"]
    finally:
        p.unlink(missing_ok=True)


def test_load_tool_log_empty():
    p = tmp_path_fn()
    assert load_tool_log(p) == []


def test_invalid_json_raises():
    p = tmp_path_fn()
    p.write_text("not json\n")
    try:
        lg = ToolCallLogger(p)
        with pytest.raises(ToolCallLogError, match="invalid record"):
            lg.records()
    finally:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# ToolCallRecord properties
# ---------------------------------------------------------------------------

def test_duration_ms_none_when_not_ended():
    rec = ToolCallRecord(name="t", args={})
    assert rec.duration_ms is None


def test_ok_false_when_error():
    rec = ToolCallRecord(name="t", args={}, error="oops")
    assert rec.ok is False


def test_ok_false_when_not_ended():
    rec = ToolCallRecord(name="t", args={})
    assert rec.ok is False


def test_ok_true_when_ended_no_error():
    rec = ToolCallRecord(name="t", args={}, ended_at=time.time())
    assert rec.ok is True


# ---------------------------------------------------------------------------
# Parent dir creation
# ---------------------------------------------------------------------------

def test_parent_dirs_created(tmp_path):
    nested = tmp_path / "a" / "b" / "tools.jsonl"
    lg = ToolCallLogger(nested)
    lg.log("tool", {}, result="ok")
    assert nested.exists()
