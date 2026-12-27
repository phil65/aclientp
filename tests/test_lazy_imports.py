"""Lazy re-exports in the package ``__init__`` modules (``aclientp._lazy``).

``aclientp`` and ``aclientp.schema`` load their exports on first access, so
``import aclientp.schema.v2`` does not pay for the v1 models, clients and transports.
These tests keep the public API of both packages as it was with eager imports
(``public_api_snapshot.json``: every public name of a fresh import before the switch),
keep the ``TYPE_CHECKING`` block, the export table and ``__all__`` in step, and check
the import costs in fresh interpreters.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import aclientp


LAZY_PACKAGES = ["aclientp", "aclientp.schema"]
SNAPSHOT = json.loads((Path(__file__).parent / "public_api_snapshot.json").read_text())
# Public names that are neither re-exports nor in ``__all__``.
EXTRA_PUBLIC = {"aclientp": {"SPEC_SYNCED_COMMIT", "version"}, "aclientp.schema": set()}
# Defined in the package itself, not re-exported.
OWN_NAMES = {"aclientp": set(), "aclientp.schema": {"PROTOCOL_VERSION"}}
# Shared with v2 (``DefaultOnError`` & co.): the one v1-side module a v2 import may load.
V2_SHARED = {"aclientp.schema", "aclientp.schema.lenient"}


def _run(code: str) -> str:
    env = {**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__"}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _declared(package: str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The ``TYPE_CHECKING`` imports and the ``lazy_exports`` table, module -> names."""
    path = Path(importlib.import_module(package).__file__ or "")
    tree = ast.parse(path.read_text())
    type_checking: dict[str, list[str]] = {}
    table: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom) and stmt.module:
                    names = type_checking.setdefault(stmt.module, [])
                    names.extend(alias.name for alias in stmt.names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "lazy_exports":
            exports = node.args[1]
            assert isinstance(exports, ast.Dict)
            for key, value in zip(exports.keys, exports.values, strict=True):
                assert isinstance(key, ast.Constant)
                assert isinstance(value, ast.Tuple)
                table[key.value] = [ast.literal_eval(elt) for elt in value.elts]
    return type_checking, table


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_type_checking_block_matches_export_table(package: str) -> None:
    """Type checkers see exactly the names the package resolves at runtime."""
    type_checking, table = _declared(package)
    assert table
    assert {m: sorted(n) for m, n in type_checking.items()} == {
        m: sorted(n) for m, n in table.items()
    }


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_all_matches_exports(package: str) -> None:
    module = importlib.import_module(package)
    _, table = _declared(package)
    exported = {name for names in table.values() for name in names}
    assert len(module.__all__) == len(set(module.__all__))
    assert set(module.__all__) == (exported | OWN_NAMES[package]) - EXTRA_PUBLIC[package]
    assert set(module.__all__) <= set(dir(module))


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_exports_resolve_to_their_source(package: str) -> None:
    module = importlib.import_module(package)
    _, table = _declared(package)
    for source, names in table.items():
        origin = importlib.import_module(source)
        for name in names:
            if hasattr(origin, name):
                expected = getattr(origin, name)
            else:  # ``from aclientp.agent import acp_requests``: a submodule
                expected = importlib.import_module(f"{source}.{name}")
            assert getattr(module, name) is expected, f"{package}.{name}"


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_snapshot_names_still_resolve(package: str) -> None:
    """Every public name of the eager ``__init__`` still works, attribute and from-import."""
    module = importlib.import_module(package)
    for name in SNAPSHOT[package]:
        assert getattr(module, name) is not None, f"{package}.{name}"
    # From a cold start: ``from package import a, b, ...`` for all of them at once.
    names = ", ".join(SNAPSHOT[package])
    _run(f"from {package} import {names}")


def test_unknown_names_raise_attribute_error() -> None:
    import aclientp.schema

    assert not hasattr(aclientp.schema, "NoSuchModel")
    assert not hasattr(aclientp, "no_such_module")
    assert getattr(aclientp, "__wrapped__", None) is None
    with pytest.raises(ImportError):
        exec("from aclientp.schema import NoSuchModel", {})


def test_submodules_resolve_as_attributes() -> None:
    """``aclientp.schema.base`` worked when the eager ``__init__`` had imported it."""
    out = _run(
        "import aclientp.schema; print(aclientp.schema.base.__name__, aclientp.stdio.__name__)"
    )
    assert out.split() == ["aclientp.schema.base", "aclientp.stdio"]


def test_import_aclientp_is_light() -> None:
    out = _run(
        "import sys, aclientp\n"
        "print(sorted(m for m in sys.modules if m.startswith(('aclientp.', 'pydantic', 'anyenv'))))"
    )
    assert out.strip() == "['aclientp._lazy']"


def test_v2_schema_import_skips_v1() -> None:
    out = _run(
        "import sys, aclientp.schema.v2\n"
        "print(sorted(m for m in sys.modules if m.startswith(('aclientp', 'anyenv'))"
        " and not m.startswith('aclientp.schema.v2')))"
    )
    assert set(ast.literal_eval(out)) == {
        "aclientp",
        "aclientp._lazy",
        "aclientp._pydantic_plugin",
        *V2_SHARED,
    }


def test_v1_and_v2_round_trips_from_a_cold_start() -> None:
    code = """
from aclientp.schema import InitializeRequest, SessionNotification
from aclientp.schema.v2 import InitializeRequest as V2InitializeRequest
from aclientp.schema.v2 import UpdateSessionNotification

def round_trip(cls, data):
    dumped = cls.model_validate(data).model_dump(mode="json", by_alias=True, exclude_unset=True)
    assert dumped == data, (cls, dumped)

round_trip(InitializeRequest, {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": True}},
})
round_trip(SessionNotification, {
    "sessionId": "s1",
    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hi"}},
})
round_trip(V2InitializeRequest, {
    "protocolVersion": 2,
    "info": {"name": "c", "version": "1"},
    "capabilities": {},
})
round_trip(UpdateSessionNotification, {
    "sessionId": "s1",
    "update": {"sessionUpdate": "available_commands_update", "availableCommands": []},
})
"""
    _run(code)


def _standalone_modules() -> list[str]:
    """v1 schema modules and the modules ``aclientp`` re-exports from."""
    schema_dir = Path(aclientp.__file__ or "").parent / "schema"
    schema = [f"aclientp.schema.{p.stem}" for p in schema_dir.glob("*.py") if p.stem != "__init__"]
    _, table = _declared("aclientp")
    return sorted({*schema, *(m for m in table if m.startswith("aclientp."))})


def test_modules_import_standalone() -> None:
    """Each module imports on its own, with complete models, in a fresh interpreter.

    The eager ``__init__`` fixed one import order for everything; lazy loading must
    not uncover import cycles or models that only built because a sibling loaded first.
    """
    code = (
        "import importlib, inspect, sys, pydantic\n"
        "m = importlib.import_module(sys.argv[1])\n"
        "for obj in vars(m).values():\n"
        "    if inspect.isclass(obj) and issubclass(obj, pydantic.BaseModel)"
        " and obj.__module__ == m.__name__ and not obj.__pydantic_complete__:\n"
        "        obj.model_rebuild(raise_errors=True)\n"
    )
    env = {**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__"}

    def check(module: str) -> tuple[str, str] | None:
        result = subprocess.run(
            [sys.executable, "-c", code, module],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        return (module, result.stderr) if result.returncode else None

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        failures = [f for f in pool.map(check, _standalone_modules()) if f]
    assert not failures, failures
