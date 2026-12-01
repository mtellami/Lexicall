"""Validated input records and scalar function arguments."""

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Schema(BaseModel):
    """Describe the type of a scalar argument or return value."""

    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["string", "number", "integer", "boolean", "null"]
    description: str = ""


class FunctionDefinition(BaseModel):
    """An available function; every parameter is required."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, Schema]
    returns: Schema


class Prompt(BaseModel):
    """One natural-language request."""

    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str


class FunctionCall(BaseModel):
    """The exact public result shape."""

    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str
    name: str
    parameters: dict[str, Any]


def validate_value(value: Any, schema: Schema) -> None:
    """Check the declared type without coercion and reject non-JSON values."""
    kind = schema.type
    valid = {
        "string": isinstance(value, str),
        "number": type(value) in (int, float),
        "integer": type(value) is int,
        "boolean": type(value) is bool,
        "null": value is None,
    }[kind]
    if not valid:
        raise ValueError(f"expected {kind}, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("numbers must be finite")
    if isinstance(value, str):
        value.encode("utf-8", errors="strict")


def validate_call(
    call: FunctionCall, definitions: list[FunctionDefinition]
) -> None:
    """Check the selected function, exact argument keys, and argument types."""
    definition = next((d for d in definitions if d.name == call.name), None)
    if definition is None:
        raise ValueError(f"unknown function: {call.name}")
    if call.parameters.keys() != definition.parameters.keys():
        raise ValueError("argument keys do not match the function definition")
    for key, schema in definition.parameters.items():
        validate_value(call.parameters[key], schema)
