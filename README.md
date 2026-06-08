# tool-call-log

[![CI](https://github.com/MukundaKatta/tool-call-log/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/tool-call-log/actions/workflows/ci.yml)

Log every LLM tool call and result to JSONL for audit, debug, and replay.

Zero dependencies. Python 3.10+. MIT.

## Install

```bash
pip install tool-call-log
```

## Usage

### Inline log

```python
from tool_call_log import ToolCallLogger

logger = ToolCallLogger("logs/tools.jsonl", meta={"run_id": "run-001"})

# After a tool call completes
result = web_search(query)
logger.log("web_search", {"query": query}, result=result)
```

### Context manager (auto-times the call)

```python
with logger.record("web_search", {"query": "climate change"}) as r:
    r.result = web_search(r.args["query"])
# Logged with duration_ms automatically
```

If an exception is raised inside the block, the error is logged and the exception re-raised:

```python
with logger.record("flaky_tool", {"x": 1}) as r:
    r.result = flaky_call()  # raises ValueError("timeout")
# Record logged with error="timeout", ok=False; ValueError propagates
```

### Read back

```python
from tool_call_log import load_tool_log

records = load_tool_log("logs/tools.jsonl")
for rec in records:
    print(f"{rec.name}: {rec.duration_ms:.1f}ms, ok={rec.ok}")
```

## File format

Each record is a compact JSON line:

```json
{"name":"web_search","args":{"query":"foo"},"result":["r1","r2"],"started_at":1716566401.2,"ended_at":1716566402.8,"call_id":"","error":"","meta":{"run_id":"run-001"},"duration_ms":1600.0}
```

## API

### `ToolCallLogger(path, *, meta={})`

Create a logger backed by `path`. `meta` is merged into every record.

#### `logger.log(name, args, *, result=None, call_id="", error="", started_at=None, ended_at=None, meta={}) -> ToolCallRecord`

Log a completed tool call.

#### `logger.record(name, args, *, call_id="", meta={}) -> context manager`

Context manager that times the call and logs on exit. Set `rec.result` inside the block.

#### `logger.records() -> list[ToolCallRecord]`

Return all logged records.

### `ToolCallRecord`

```python
@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: Any
    started_at: float
    ended_at: float | None
    call_id: str
    error: str
    meta: dict

    @property
    def duration_ms(self) -> float | None: ...
    @property
    def ok(self) -> bool: ...
```

### `load_tool_log(path) -> list[ToolCallRecord]`

Load records without creating a logger.

## Development

The test suite uses only the Python standard library (`unittest`), so no
extra packages are required:

```bash
python3 -m unittest discover -s tests
```

CI runs these tests on Python 3.10–3.13 (see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## License

MIT
