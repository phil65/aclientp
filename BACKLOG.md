# Backlog

Findings of the 2026-12 bug review that are still open. The rest of the review was
verified and fixed on main (2026-12-06; see the commits after `c312f21`).

---

## Deferred: breaking changes

### 1. `ACPFileSystem.open()` overrides `open()` instead of `_open()`
- **Location:** `src/aclientp/filesystem.py` (`ACPFileSystem.open`)
- **Issue:** Overriding `open()` bypasses `fsspec.AbstractFileSystem.open()` (protocol stripping, `io.TextIOWrapper`, `compression`, `block_size`, `cache_options`). `open(path, "w")` returns a binary `ACPFile`, so `f.write("hello")` and `UPath.write_text(...)` raise `TypeError`; `"rt"`/`"wt"` raise `NotImplementedError`; `"ab"`/`"xb"` overwrite existing files via `pipe_file` without appending or checking existence.
- **Why deferred:** Text modes returning text streams breaks callers that rely on `"r"`/`"w"` giving bytes (`tests/test_filesystem.py::test_open` asserts `mode == "rb"`).
- **Planned fix:** Implement `_open()`, support `"ab"` (preload existing bytes) and `"xb"` (check existence first), update the tests.

### 2. Version-blind registry binary cache in `prepare_binary()`
- **Location:** `src/aclientp/registry/prepare.py`
- **Issue:** Binaries are cached at `bin_dir / binary_name` (default `~/.local/bin/<name>`), ignoring `agent.version` and `dist.archive`: registry upgrades never replace a cached binary, and an unrelated binary of the same name in `~/.local/bin` shadows the registry agent.
- **Why deferred:** Keying the cache by agent id + version (or archive hash) changes the executable path and the `bin_dir` contract for callers.
- **Planned fix:** Version- or hash-keyed cache directory, or version metadata next to the binary; refresh when the version or archive URL changes.

---

## Upstream (anyenv)

- **`ProcessManager.wait_for_exit()` after `kill_process()` raises `CancelledError`**: `kill_process()` cancels the output task but leaves it in `_output_tasks`; `wait_for_exit()` then awaits the cancelled task. `HeadlessACPClient` passes this through for `terminal/kill` followed by `terminal/wait_for_exit`. Fix belongs in anyenv (drop the task after cancelling it, or suppress the cancellation in `wait_for_exit()`).

---

## Reviewed, kept as is

- **v1 `RequestPermissionOutcome` / `ToolCallContent` are undiscriminated unions with defaulted tags** (`src/aclientp/schema/tool_call.py`): checked: tagged input always resolves to the right variant (a wrong literal fails the others); untagged input resolves sensibly (`{"optionId": ...}` → selected, `{}` → cancelled). Strict discrimination would reject inputs the lenient v1 parsing accepts today.
- **v1 `UnknownStateUpdate.state` defaults to `"unknown"`** (`src/aclientp/schema/session_updates.py`): an untagged state update reads as "cannot determine activity", which is what `unknown` means; requiring the tag would fail the whole update instead.
