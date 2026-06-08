"""Tests for tool-call-log.

These tests use only the Python standard library (``unittest``) so they run
with no third-party dependencies::

    python3 -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Make the package importable when running straight from a checkout.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from tool_call_log import (  # noqa: E402
    ToolCallLogError,
    ToolCallLogger,
    ToolCallRecord,
    load_tool_log,
)


class _TempLogTest(unittest.TestCase):
    """Base class that gives each test a fresh temp directory."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def log_path(self, name: str = "tools.jsonl") -> Path:
        return self.tmp_path / name


# ---------------------------------------------------------------------------
# log() — basic
# ---------------------------------------------------------------------------

class TestLog(_TempLogTest):
    def test_log_creates_file(self):
        p = self.log_path()
        lg = ToolCallLogger(p)
        lg.log("search", {"q": "hello"}, result="ok")
        self.assertTrue(p.exists())

    def test_log_returns_record(self):
        lg = ToolCallLogger(self.log_path())
        rec = lg.log("search", {"q": "test"}, result=42)
        self.assertIsInstance(rec, ToolCallRecord)
        self.assertEqual(rec.name, "search")
        self.assertEqual(rec.args, {"q": "test"})
        self.assertEqual(rec.result, 42)

    def test_log_appends_multiple(self):
        lg = ToolCallLogger(self.log_path())
        lg.log("a", {}, result=1)
        lg.log("b", {}, result=2)
        recs = lg.records()
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0].name, "a")
        self.assertEqual(recs[1].name, "b")

    def test_log_error_field(self):
        lg = ToolCallLogger(self.log_path())
        rec = lg.log("failing_tool", {}, error="timeout")
        self.assertEqual(rec.error, "timeout")
        self.assertFalse(rec.ok)

    def test_log_ok_when_no_error(self):
        lg = ToolCallLogger(self.log_path())
        rec = lg.log("tool", {}, result="done")
        self.assertTrue(rec.ok)

    def test_log_call_id(self):
        lg = ToolCallLogger(self.log_path())
        rec = lg.log("tool", {}, call_id="toolu_abc123")
        self.assertEqual(rec.call_id, "toolu_abc123")

    def test_log_duration_ms_positive(self):
        lg = ToolCallLogger(self.log_path())
        rec = lg.log("tool", {})
        self.assertIsNotNone(rec.duration_ms)
        self.assertGreaterEqual(rec.duration_ms, 0)

    def test_log_duration_ms_custom_timestamps(self):
        lg = ToolCallLogger(self.log_path())
        rec = lg.log("tool", {}, started_at=1000.0, ended_at=1001.5)
        self.assertAlmostEqual(rec.duration_ms, 1500.0)

    def test_logger_path_property(self):
        p = self.log_path()
        lg = ToolCallLogger(p)
        self.assertEqual(lg.path, p)


# ---------------------------------------------------------------------------
# meta
# ---------------------------------------------------------------------------

class TestMeta(_TempLogTest):
    def test_instance_meta_merged(self):
        lg = ToolCallLogger(self.log_path(), meta={"run_id": "r1"})
        rec = lg.log("tool", {})
        self.assertEqual(rec.meta["run_id"], "r1")

    def test_call_meta_merged(self):
        lg = ToolCallLogger(self.log_path(), meta={"run_id": "r1"})
        rec = lg.log("tool", {}, meta={"turn": 3})
        self.assertEqual(rec.meta["run_id"], "r1")
        self.assertEqual(rec.meta["turn"], 3)

    def test_call_meta_overrides_instance(self):
        lg = ToolCallLogger(self.log_path(), meta={"x": "default"})
        rec = lg.log("tool", {}, meta={"x": "override"})
        self.assertEqual(rec.meta["x"], "override")

    def test_call_meta_does_not_mutate_instance_meta(self):
        # Per-call meta must not leak back into the logger's default meta.
        lg = ToolCallLogger(self.log_path(), meta={"run_id": "r1"})
        lg.log("tool", {}, meta={"turn": 1})
        rec2 = lg.log("tool", {})
        self.assertNotIn("turn", rec2.meta)


# ---------------------------------------------------------------------------
# context manager record()
# ---------------------------------------------------------------------------

class TestRecordContext(_TempLogTest):
    def test_record_logs_on_exit(self):
        lg = ToolCallLogger(self.log_path())
        with lg.record("search", {"q": "foo"}) as r:
            r.result = "bar"
        recs = lg.records()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].result, "bar")

    def test_record_measures_duration(self):
        lg = ToolCallLogger(self.log_path())
        with lg.record("slow_tool", {}) as r:
            time.sleep(0.01)
            r.result = "done"
        recs = lg.records()
        self.assertIsNotNone(recs[0].duration_ms)
        self.assertGreaterEqual(recs[0].duration_ms, 10)

    def test_record_logs_error_on_exception(self):
        lg = ToolCallLogger(self.log_path())
        with self.assertRaises(ValueError):
            with lg.record("bad_tool", {}) as r:
                raise ValueError("boom")
        recs = lg.records()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].error, "boom")
        self.assertFalse(recs[0].ok)

    def test_record_reraises_exception(self):
        lg = ToolCallLogger(self.log_path())
        with self.assertRaisesRegex(RuntimeError, "fail"):
            with lg.record("tool", {}) as r:  # noqa: F841
                raise RuntimeError("fail")

    def test_record_args_accessible(self):
        lg = ToolCallLogger(self.log_path())
        with lg.record("tool", {"key": "val"}) as r:
            self.assertEqual(r.args["key"], "val")
            r.result = "ok"

    def test_record_result_roundtrips_through_property(self):
        lg = ToolCallLogger(self.log_path())
        with lg.record("tool", {}) as r:
            r.result = {"k": "v"}
            self.assertEqual(r.result, {"k": "v"})


# ---------------------------------------------------------------------------
# records() / load_tool_log
# ---------------------------------------------------------------------------

class TestReadBack(_TempLogTest):
    def test_records_empty_when_no_file(self):
        lg = ToolCallLogger(self.log_path())
        self.assertEqual(lg.records(), [])

    def test_file_is_valid_jsonl(self):
        p = self.log_path()
        lg = ToolCallLogger(p)
        lg.log("tool_a", {"x": 1}, result=True)
        lg.log("tool_b", {"y": 2}, result=False)
        lines = [l for l in p.read_text().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2)
        for line in lines:
            obj = json.loads(line)
            self.assertIn("name", obj)
            self.assertIn("args", obj)

    def test_records_skips_blank_lines(self):
        p = self.log_path()
        lg = ToolCallLogger(p)
        lg.log("tool", {}, result=1)
        # Append a blank line; it must be ignored, not raise.
        with p.open("a", encoding="utf-8") as f:
            f.write("\n   \n")
        recs = lg.records()
        self.assertEqual(len(recs), 1)

    def test_load_tool_log_convenience(self):
        p = self.log_path()
        lg = ToolCallLogger(p)
        lg.log("search", {"q": "hello"}, result=["r1", "r2"])
        recs = load_tool_log(p)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].result, ["r1", "r2"])

    def test_load_tool_log_empty(self):
        self.assertEqual(load_tool_log(self.log_path()), [])

    def test_invalid_json_raises(self):
        p = self.log_path()
        p.write_text("not json\n")
        lg = ToolCallLogger(p)
        with self.assertRaisesRegex(ToolCallLogError, "invalid record"):
            lg.records()

    def test_invalid_json_error_includes_line_number(self):
        p = self.log_path()
        lg = ToolCallLogger(p)
        lg.log("good", {}, result=1)
        with p.open("a", encoding="utf-8") as f:
            f.write("{ broken json\n")
        with self.assertRaisesRegex(ToolCallLogError, ":2:"):
            lg.records()


# ---------------------------------------------------------------------------
# ToolCallRecord properties + serialization
# ---------------------------------------------------------------------------

class TestRecord(unittest.TestCase):
    def test_duration_ms_none_when_not_ended(self):
        rec = ToolCallRecord(name="t", args={})
        self.assertIsNone(rec.duration_ms)

    def test_ok_false_when_error(self):
        rec = ToolCallRecord(name="t", args={}, error="oops")
        self.assertFalse(rec.ok)

    def test_ok_false_when_not_ended(self):
        rec = ToolCallRecord(name="t", args={})
        self.assertFalse(rec.ok)

    def test_ok_true_when_ended_no_error(self):
        rec = ToolCallRecord(name="t", args={}, ended_at=time.time())
        self.assertTrue(rec.ok)

    def test_to_dict_omits_duration_when_not_ended(self):
        rec = ToolCallRecord(name="t", args={})
        self.assertNotIn("duration_ms", rec.to_dict())

    def test_to_dict_includes_duration_when_ended(self):
        rec = ToolCallRecord(name="t", args={}, started_at=1.0, ended_at=2.0)
        d = rec.to_dict()
        self.assertIn("duration_ms", d)
        self.assertAlmostEqual(d["duration_ms"], 1000.0)

    def test_from_dict_roundtrip(self):
        original = ToolCallRecord(
            name="search",
            args={"q": "x"},
            result=["a", "b"],
            started_at=10.0,
            ended_at=11.0,
            call_id="id-1",
            error="",
            meta={"run_id": "r1"},
        )
        restored = ToolCallRecord.from_dict(original.to_dict())
        self.assertEqual(restored.name, original.name)
        self.assertEqual(restored.args, original.args)
        self.assertEqual(restored.result, original.result)
        self.assertEqual(restored.started_at, original.started_at)
        self.assertEqual(restored.ended_at, original.ended_at)
        self.assertEqual(restored.call_id, original.call_id)
        self.assertEqual(restored.meta, original.meta)

    def test_from_dict_handles_null_ended_at(self):
        rec = ToolCallRecord.from_dict({"name": "t", "args": {}, "ended_at": None})
        self.assertIsNone(rec.ended_at)
        self.assertIsNone(rec.duration_ms)


# ---------------------------------------------------------------------------
# Parent dir creation
# ---------------------------------------------------------------------------

class TestParentDirs(_TempLogTest):
    def test_parent_dirs_created(self):
        nested = self.tmp_path / "a" / "b" / "tools.jsonl"
        lg = ToolCallLogger(nested)
        lg.log("tool", {}, result="ok")
        self.assertTrue(nested.exists())


if __name__ == "__main__":
    unittest.main()
