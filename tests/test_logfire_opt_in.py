"""logfire is only used by programs that use it themselves: each case in a fresh interpreter."""

import os
import subprocess
import sys

import pytest


pytest.importorskip("logfire")

VARIABLES = ("PYDANTIC_DISABLE_PLUGINS", "LOGFIRE_PYDANTIC_PLUGIN_RECORD")
BUILD_MODELS = """
from aclientp.schema import InitializeRequest as V1
from aclientp.schema.v2 import InitializeRequest as V2
V1.model_rebuild()
V2.model_rebuild()
import os, sys
"""
PLUGIN = "print('logfire.integrations.pydantic' in sys.modules)"


def _run(code: str, **variables: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in VARIABLES} | variables
    cmd = [sys.executable, "-c", code]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.parametrize(
    "first",
    ["aclientp.agent, aclientp.client", "aclientp.registry", "aclientp.schema.slash_commands"],
)
def test_an_installed_logfire_is_not_imported(first: str) -> None:
    code = f"import {first}\n" + BUILD_MODELS
    code += "print('logfire' in sys.modules, 'PYDANTIC_DISABLE_PLUGINS' in os.environ)"
    assert _run(code) == "False False"


@pytest.mark.parametrize("variable", ["", "LOGFIRE_PYDANTIC_PLUGIN_RECORD"])
def test_a_program_can_ask_for_the_pydantic_plugin(variable: str) -> None:
    if variable:
        assert _run(BUILD_MODELS + PLUGIN, **{variable: "all"}) == "True"
    else:
        assert _run("import logfire\n" + BUILD_MODELS + PLUGIN) == "True"


def test_logfires_own_off_is_no_request() -> None:
    assert _run(BUILD_MODELS + PLUGIN, LOGFIRE_PYDANTIC_PLUGIN_RECORD="off") == "False"


def test_spans_once_the_program_uses_logfire() -> None:
    """Also if it imports logfire after aclientp and after the first call."""
    code = """
import asyncio
from aclientp._tracing import instrument

@instrument("Handle {method}")
async def handle(method):
    return method

import inspect
assert inspect.iscoroutinefunction(handle)
assert asyncio.run(handle("first")) == "first"
import logfire
from logfire.testing import TestExporter
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
exporter = TestExporter()
processors = [SimpleSpanProcessor(exporter)]
logfire.configure(send_to_logfire=False, console=False, additional_span_processors=processors)
assert asyncio.run(handle("second")) == "second"
print([s["attributes"]["logfire.msg"] for s in exporter.exported_spans_as_dict()])
"""
    assert _run(code) == "['Handle second']"
