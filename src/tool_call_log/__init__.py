"""tool-call-log: log every LLM tool call and result to JSONL.

Public API:
    ToolCallLogger(path, *, meta={})
    ToolCallRecord  — name, args, result, started_at, ended_at, call_id, error, meta
    ToolCallLogError — base exception
    load_tool_log(path) -> list[ToolCallRecord]
"""

from .core import (
    ToolCallLogError,
    ToolCallLogger,
    ToolCallRecord,
    load_tool_log,
)

__all__ = [
    "ToolCallLogger",
    "ToolCallRecord",
    "ToolCallLogError",
    "load_tool_log",
]
__version__ = "0.1.0"
