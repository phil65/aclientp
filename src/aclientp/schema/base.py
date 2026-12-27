"""Base class for generated models."""

from typing import Any

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

import aclientp._pydantic_plugin  # noqa: F401
from aclientp.schema.lenient import DefaultOnError


def convert(text: str) -> str:
    if text == "field_meta":
        return "_meta"
    return to_camel(text)


class Schema(BaseModel):
    """Base class for generated models."""

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=convert,
        use_attribute_docstrings=True,
        defer_build=True,  # An agent uses few of the models: build each on first use
    )


class AnnotatedObject(Schema):
    """Base class for generated models."""

    field_meta: DefaultOnError[dict[str, Any] | None] = None
    """Extension point for implementations."""


class Request(AnnotatedObject):
    """Base request model."""


class Response(AnnotatedObject):
    """Base request model."""
