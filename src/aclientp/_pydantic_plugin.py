"""Leaves out logfire's pydantic plugin unless the program asks for it.

Pydantic loads every installed plugin with the first model it builds, so an installed logfire
costs each agent its import, although the plugin records nothing by default. Imported by the
modules with the base classes of the models, before the first one is built.

The plugin stays if logfire is already imported or one of the variables below is set.
"""

import os
import sys

from pydantic import TypeAdapter


_DISABLE = "PYDANTIC_DISABLE_PLUGINS"
_OPT_IN = "LOGFIRE_PYDANTIC_PLUGIN_RECORD"


if "logfire" not in sys.modules and _DISABLE not in os.environ and _OPT_IN not in os.environ:
    os.environ[_DISABLE] = "logfire-plugin"
    try:
        TypeAdapter(int)  # pydantic now picks its plugins, once for the whole process
    finally:
        del os.environ[_DISABLE]  # processes we start decide for themselves
