"""Leaves out logfire's pydantic plugin unless the program asks for it.

Pydantic loads every installed plugin with the first model it builds, so an installed logfire
costs each agent its import, although the plugin records nothing by default. Imported by the
packages with models, before the first one is built.

Pydantic picks its plugins once per process, so this counts for the program's own models too.
The plugin stays if the program imported logfire before, if `LOGFIRE_PYDANTIC_PLUGIN_RECORD`
asks for it, or if `PYDANTIC_DISABLE_PLUGINS` is set: then that alone decides.
"""

import os
import sys

from pydantic import TypeAdapter


_DISABLE = "PYDANTIC_DISABLE_PLUGINS"
_asked_for = os.environ.get("LOGFIRE_PYDANTIC_PLUGIN_RECORD", "off") not in ("", "off")


if "logfire" not in sys.modules and _DISABLE not in os.environ and not _asked_for:
    os.environ[_DISABLE] = "logfire-plugin"
    try:
        TypeAdapter(int)  # pydantic now picks its plugins, once for the whole process
    finally:
        os.environ.pop(_DISABLE, None)  # processes we start decide for themselves
