# openevolve-mcp

An MCP server that lets Claude Code drive
[OpenEvolve](https://github.com/codelion/openevolve) as an evolutionary
coding loop. Claude Code authors each mutation in-session (with full tool
access), runs the user's markdown specs / JSONL session traces / tests
itself, and submits the results through MCP tools. OpenEvolve's controller
and LLM loop are bypassed — only its library primitives
(`ProgramDatabase`, `Program`, `PromptSampler`, `code_utils` diff parsers)
are reused.

**No LLM access required.** `openevolve.database.ProgramDatabase.__init__`
only needs a `DatabaseConfig`, which has no network-backed fields. Both
`novelty_llm` and `embedding_model` default to `None`, so instantiating
the database creates zero clients — we verified this in the test suite
by monkey-patching `EmbeddingClient.__init__` and asserting it is never
called (`tests/unit/test_config_builder.py`).

## Install

Requires Python ≥ 3.10.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

This installs `openevolve==0.2.27`, `fastmcp>=3.0`, `pydantic>=2.0`, and
the dev tooling (`pytest`, `black`, `ruff`).

## Wire into Claude Code

Add to your MCP server config (e.g. `~/.claude/mcp_servers.json`):

```json
{
  "mcpServers": {
    "openevolve-mcp": {
      "command": "/abs/path/openevolve-mcp/.venv/bin/openevolve-mcp",
      "env": {
        "OPENEVOLVE_MCP_ROOT": "/abs/path/.openevolve_mcp_sessions"
      }
    }
  }
}
```

Or call `python -m openevolve_mcp` if the venv's `bin` is already on
PATH.

`OPENEVOLVE_MCP_ROOT` (optional) controls where sessions are stored.
Defaults to `~/.openevolve_mcp_sessions/`.

## Tool surface

All tools take a `session_id` except `evolve_init`, `evolve_resume`, and
`evolve_list_sessions`.

| Tool | Purpose |
|---|---|
| `evolve_init` | Create a new session. Seeds the DB with an initial program + optional `seed_metrics`. `feature_dimensions` is authoritative. |
| `evolve_propose` | Sample a parent from the current (or requested) island. Returns parent code, inspirations, top programs, and current best. |
| `evolve_commit` | Submit a child. Metrics must cover every feature dimension. Auto-advances island generation and auto-checks migration. |
| `evolve_best` | Best program by combined fitness or a specific metric. |
| `evolve_inspect_program` | Full `Program` record by id. |
| `evolve_status` | Session stats: program count, island sizes, iteration, current best. |
| `evolve_migrate` | Force island migration now. |
| `evolve_list_sessions` | Every session this server has loaded. |
| `evolve_apply_diff` | Apply a `SEARCH/REPLACE` diff to a parent and return the resulting child code (pure helper, no commit). |
| `evolve_checkpoint` | Write db + session.json to the session's output_dir (staged swap). |
| `evolve_resume` | Rehydrate a session from a checkpoint directory. |
| `evolve_close` | Drop session from memory. Checkpoints first by default. |

## Example session

A typical interaction looks like this:

1. **User asks**: "Evolve my `summarize` function to handle edge cases better."
2. **Claude** reads `src/summarize.py`, looks at existing tests/specs, and calls:
   ```jsonc
   evolve_init({
     "initial_program_path": "/abs/path/src/summarize.py",
     "feature_dimensions": ["spec_pass_rate", "complexity"],
     "output_dir": "/abs/path/.evolve",
     "config": {"num_islands": 3},
     "seed_metrics": {"spec_pass_rate": 0.5, "complexity": 0.4}
   })
   ```
3. **Claude** enters the loop:
   - `evolve_propose(session_id)` → reads parent + inspirations.
   - Writes a mutation in-session (with full `Bash`/`Edit` access).
   - Runs the user's markdown specs + pytest against the candidate.
   - Computes metrics (`spec_pass_rate`, `complexity`, maybe a
     non-feature `score`).
   - `evolve_commit(session_id, parent_id, child_code, metrics)`.
4. **Claude** checks `evolve_status` / `evolve_best` to see progress,
   and decides whether to keep iterating.
5. **Close**: `evolve_close(session_id, checkpoint=True)` saves state so
   a later conversation can `evolve_resume(checkpoint_path)`.

## Using the helper modules

### Markdown specs

```python
from openevolve_mcp.helpers.specs import load_spec, format_as_context

spec = load_spec("specs/summarize.md")
spec.assertions   # list of task-list items + MUST/SHOULD bullets
spec.title        # first H1 heading if present
format_as_context(spec)  # pretty-printed for inclusion in a prompt
```

Assertions are pulled from `- [ ]` / `- [x]` task-list items and bullets
starting with `MUST`, `SHOULD`, `SHALL`, `MUST NOT`, or `SHALL NOT`. The
full raw markdown is preserved in `spec.context`.

### JSONL session traces

```python
from pathlib import Path
from openevolve_mcp.helpers.traces import Trace, diff_outputs, replay

trace = Trace.from_path("traces/summarize_golden.jsonl")

def run_candidate(program_path: Path, event_input):
    # Whatever works for your project — import, subprocess, HTTP, etc.
    ns: dict = {}
    exec(compile(program_path.read_text(), str(program_path), "exec"), ns)
    return ns["summarize"](event_input)

actual = replay(Path("candidate.py"), trace, run_candidate)
report = diff_outputs(trace.expected_outputs, actual, tolerance=1e-6)
metrics = report.as_metrics()
# {"pass_rate": 0.87, "total_events": 30.0, "matches": 26.0, "mismatches": 4.0}
```

Trace events are expected to be one JSON object per line, with at least
an `input` field and one of `expected_output` / `output` / `expected`.
The comparison walks nested dicts / lists recursively with numeric
tolerance.

Both helpers are pure stdlib. Claude can read, tweak, or replace them
without touching the server.

## Running tests

```bash
make test                 # all unit + integration
make test-unit
make test-integration
```

55 tests cover config loading, session management, all 12 MCP tools,
checkpoint/resume, concurrency, shutdown hooks, and the spec / trace
helpers. Integration tests drive the server via FastMCP's in-process
`Client`, so no subprocess / stdio plumbing is needed.

## Layout

```
src/openevolve_mcp/
  server.py          FastMCP app + tool registrations + shutdown hooks
  manager.py         SessionManager: create / resume / close / checkpoint_all
  session.py         EvolutionSession dataclass (per-session asyncio.Lock)
  config_builder.py  DatabaseConfig from dict / YAML / defaults (no LLM)
  _oe.py             single import surface for OpenEvolve symbols
  errors.py          exception hierarchy
  helpers/
    specs.py         markdown spec loader
    traces.py        JSONL trace replay + diff
```

## License

Apache-2.0 (matches OpenEvolve).
