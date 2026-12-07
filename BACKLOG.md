# Backlog

Findings of the 2026-12 bug review. All of them were verified and fixed on main
(2026-12-06/07; see the commits after `c312f21`); none is open. The two below were
checked and kept on purpose.

---

## Reviewed, kept as is

- **v1 `RequestPermissionOutcome` / `ToolCallContent` are undiscriminated unions with defaulted tags** (`src/aclientp/schema/tool_call.py`): checked: tagged input always resolves to the right variant (a wrong literal fails the others); untagged input resolves sensibly (`{"optionId": ...}` → selected, `{}` → cancelled). Strict discrimination would reject inputs the lenient v1 parsing accepts today.
- **v1 `UnknownStateUpdate.state` defaults to `"unknown"`** (`src/aclientp/schema/session_updates.py`): an untagged state update reads as "cannot determine activity", which is what `unknown` means; requiring the tag would fail the whole update instead.
