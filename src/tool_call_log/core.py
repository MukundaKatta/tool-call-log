"""Log every LLM tool call and result to a JSONL file."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ToolCallLogError(Exception):
    """Raised on unrecoverable log failures."""


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

@dataclass
class ToolCallRecord:
    """A single tool call + result record.

    Attributes:
        name: tool name (e.g. "web_search").
        call_id: optional tool call ID from the LLM response.
        args: dict of tool arguments.
        result: tool result (any JSON-serializable value).
        started_at: Unix timestamp when the call started.
        ended_at: Unix timestamp when the call ended (None if not yet finished).
        error: error message if the call failed.
        meta: additional metadata (run_id, turn, lane, etc.).
    """

    name: str
    args: dict[str, Any]
    result: Any = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    call_id: str = ""
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        """Duration in milliseconds, or None if not ended."""
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at) * 1000

    @property
    def ok(self) -> bool:
        """True if the call completed without an error."""
        return self.error == "" and self.ended_at is not None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "args": self.args,
            "result": self.result,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "call_id": self.call_id,
            "error": self.error,
            "meta": self.meta,
        }
        if self.ended_at is not None:
            d["duration_ms"] = round(self.duration_ms, 3)  # type: ignore[arg-type]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolCallRecord":
        return cls(
            name=d["name"],
            args=d.get("args", {}),
            result=d.get("result"),
            started_at=float(d.get("started_at", 0.0)),
            ended_at=float(d["ended_at"]) if d.get("ended_at") is not None else None,
            call_id=d.get("call_id", ""),
            error=d.get("error", ""),
            meta=d.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

class ToolCallLogger:
    """Log LLM tool calls and results to a JSONL file.

    Args:
        path: path to the log file. Parent dirs created automatically.
        meta: default metadata merged into every record.

    Usage::

        logger = ToolCallLogger("logs/tools.jsonl")

        # Inline (call + result together)
        logger.log("web_search", {"query": "climate change"}, result={"hits": [...]})

        # Or wrap an existing call
        with logger.record("web_search", {"query": "..."}) as rec:
            rec.result = my_search_fn(rec.args["query"])
    """

    def __init__(
        self,
        path: str | Path,
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._meta = meta or {}

    @property
    def path(self) -> Path:
        return self._path

    # ------------------------------------------------------------------
    # Direct log
    # ------------------------------------------------------------------

    def log(
        self,
        name: str,
        args: dict[str, Any],
        *,
        result: Any = None,
        call_id: str = "",
        error: str = "",
        started_at: float | None = None,
        ended_at: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> ToolCallRecord:
        """Log a completed tool call.

        Args:
            name: tool name.
            args: tool arguments dict.
            result: tool result value.
            call_id: optional tool call ID from the LLM.
            error: error message if the call failed.
            started_at: Unix timestamp of call start (default: now).
            ended_at: Unix timestamp of call end (default: now).
            meta: extra metadata merged with instance-level meta.

        Returns:
            The written ToolCallRecord.
        """
        now = time.time()
        merged_meta = {**self._meta, **(meta or {})}
        rec = ToolCallRecord(
            name=name,
            args=args,
            result=result,
            started_at=started_at if started_at is not None else now,
            ended_at=ended_at if ended_at is not None else now,
            call_id=call_id,
            error=error,
            meta=merged_meta,
        )
        self._write(rec)
        return rec

    # ------------------------------------------------------------------
    # Context manager for wrapping a call
    # ------------------------------------------------------------------

    def record(
        self,
        name: str,
        args: dict[str, Any],
        *,
        call_id: str = "",
        meta: dict[str, Any] | None = None,
    ) -> "_RecordContext":
        """Context manager that times a tool call and logs it on exit.

        Usage::

            with logger.record("web_search", {"query": "foo"}) as rec:
                rec.result = search("foo")

            # If an exception is raised inside the block, it is re-raised
            # and the record is logged with error set to str(exc).
        """
        merged_meta = {**self._meta, **(meta or {})}
        rec = ToolCallRecord(
            name=name,
            args=args,
            call_id=call_id,
            meta=merged_meta,
        )
        return _RecordContext(rec, self)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def records(self) -> list[ToolCallRecord]:
        """Return all logged records in order."""
        if not self._path.exists():
            return []
        result: list[ToolCallRecord] = []
        for lineno, line in enumerate(
            self._path.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = line.strip()
            if not line:
                continue
            try:
                result.append(ToolCallRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                raise ToolCallLogError(
                    f"{self._path}:{lineno}: invalid record: {e}"
                ) from e
        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _write(self, rec: ToolCallRecord) -> None:
        line = json.dumps(rec.to_dict(), separators=(",", ":"))
        with self._path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class _RecordContext:
    """Context manager returned by ToolCallLogger.record()."""

    def __init__(self, rec: ToolCallRecord, logger: ToolCallLogger) -> None:
        self._rec = rec
        self._logger = logger

    @property
    def result(self) -> Any:
        return self._rec.result

    @result.setter
    def result(self, value: Any) -> None:
        self._rec.result = value

    @property
    def args(self) -> dict[str, Any]:
        return self._rec.args

    def __enter__(self) -> "_RecordContext":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._rec.ended_at = time.time()
        if exc_type is not None:
            self._rec.error = str(exc_val)
        self._logger._write(self._rec)
        return False  # never suppress exceptions


# ---------------------------------------------------------------------------
# Convenience: load records from a file
# ---------------------------------------------------------------------------

def load_tool_log(path: str | Path) -> list[ToolCallRecord]:
    """Load all records from a tool call log file."""
    return ToolCallLogger(path).records()
