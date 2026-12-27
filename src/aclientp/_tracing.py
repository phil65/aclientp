"""Optional tracing: spans via logfire if the program uses it, no-ops otherwise."""

import functools
import inspect
import sys
from typing import TYPE_CHECKING, LiteralString


if TYPE_CHECKING:
    from collections.abc import Callable


def instrument[**P, R](message: LiteralString) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Trace calls of the decorated function with ``logfire.instrument`` if logfire is in use.

    Checked on each call: a program that never imported logfire can't have configured it, so
    aclientp doesn't import it either (that takes about as long as aclientp itself).
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        traced: Callable[P, R] | None = None

        @functools.wraps(func)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            nonlocal traced
            if traced is None:
                # No attribute yet: another thread is still importing it
                logfire_instrument = getattr(sys.modules.get("logfire"), "instrument", None)
                if logfire_instrument is None:
                    return func(*args, **kwargs)
                traced = logfire_instrument(message)(func)
            return traced(*args, **kwargs)

        return inspect.markcoroutinefunction(call) if inspect.iscoroutinefunction(func) else call

    return decorate
