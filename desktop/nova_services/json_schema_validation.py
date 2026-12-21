"""Small fail-closed JSON-schema subset for model-generated tool inputs."""

from __future__ import annotations

import json
import math
from typing import Any

MAX_TOOL_STRING_CHARS = 32_000
MAX_TOOL_ARRAY_ITEMS = 100
MAX_TOOL_OBJECT_KEYS = 100
MAX_TOOL_NESTING = 8
MAX_TOOL_ABS_NUMBER = 1_000_000_000_000


def validate_json_value(
    value: Any,
    schema: Any,
    *,
    path: str = "arguments",
    depth: int = 0,
) -> str | None:
    """Validate the schema subset used by Physiogazing tool definitions."""
    if not isinstance(schema, dict):
        return f"'{path}' has an invalid schema"
    if depth > MAX_TOOL_NESTING:
        return f"'{path}' exceeds the nesting limit"

    expected = schema.get("type")
    if expected is None:
        if isinstance(value, dict):
            inferred = {
                "type": "object",
                "properties": {},
                "additionalProperties": {},
            }
        elif isinstance(value, list):
            inferred = {"type": "array", "items": {}}
        elif isinstance(value, str):
            inferred = {"type": "string", "minLength": 0}
        elif isinstance(value, bool):
            inferred = {"type": "boolean"}
        elif isinstance(value, int):
            inferred = {"type": "integer"}
        elif isinstance(value, float):
            inferred = {"type": "number"}
        elif value is None:
            inferred = {"type": "null"}
        else:
            return f"'{path}' contains an unsupported value"
        return validate_json_value(
            value,
            inferred,
            path=path,
            depth=depth,
        )
    if expected == "object":
        if not isinstance(value, dict):
            return f"'{path}' must be an object"
        max_properties = schema.get("maxProperties", MAX_TOOL_OBJECT_KEYS)
        if len(value) > max_properties:
            return f"'{path}' has too many fields"
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            return f"'{path}' has an invalid object schema"
        required = schema.get("required", [])
        if not isinstance(required, list):
            return f"'{path}' has an invalid required-field schema"
        for field in required:
            if field not in value:
                return f"missing required field '{field}'"
        additional = schema.get("additionalProperties", False)
        for field, item in value.items():
            if not isinstance(field, str):
                return f"'{path}' field names must be strings"
            child_schema = properties.get(field)
            if child_schema is None:
                if additional is True:
                    child_schema = {}
                elif isinstance(additional, dict):
                    child_schema = additional
                else:
                    return (
                        f"'{path}' has unknown field '{field}'"
                        if path else f"unknown field '{field}'"
                    )
            error = validate_json_value(
                item,
                child_schema,
                path=f"{path}.{field}" if path else field,
                depth=depth + 1,
            )
            if error:
                return error
    elif expected == "array":
        if not isinstance(value, list):
            return f"'{path}' must be an array"
        min_items = schema.get("minItems", 0)
        max_items = schema.get("maxItems", MAX_TOOL_ARRAY_ITEMS)
        if len(value) < min_items:
            return f"'{path}' must contain at least {min_items} item(s)"
        if len(value) > max_items:
            return f"'{path}' must contain at most {max_items} item(s)"
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            error = validate_json_value(
                item,
                item_schema,
                path=f"{path}[{index}]",
                depth=depth + 1,
            )
            if error:
                return error
        if schema.get("uniqueItems"):
            encoded_items: list[str] = []
            try:
                encoded_items = [
                    json.dumps(
                        item,
                        sort_keys=True,
                        default=str,
                        separators=(",", ":"),
                    )
                    for item in value
                ]
            except (TypeError, ValueError, OverflowError):
                return f"'{path}' contains an invalid item"
            if len(set(encoded_items)) != len(encoded_items):
                return f"'{path}' items must be unique"
    elif expected == "string":
        if not isinstance(value, str):
            return f"'{path}' must be a string"
        min_length = schema.get("minLength", 1)
        max_length = schema.get("maxLength", MAX_TOOL_STRING_CHARS)
        if len(value) < min_length or (min_length > 0 and not value.strip()):
            return f"'{path}' must not be empty"
        if len(value) > max_length:
            return f"'{path}' exceeds the {max_length}-character limit"
    elif expected == "boolean":
        if not isinstance(value, bool):
            return f"'{path}' must be a boolean"
    elif expected in {"number", "integer"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"'{path}' must be an {expected}"
        if expected == "integer" and not isinstance(value, int):
            return f"'{path}' must be an integer"
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return f"'{path}' must be finite"
        if not math.isfinite(numeric):
            return f"'{path}' must be finite"
        for keyword, operator, label in (
            ("minimum", lambda a, b: a < b, ">="),
            ("exclusiveMinimum", lambda a, b: a <= b, ">"),
            ("maximum", lambda a, b: a > b, "<="),
            ("exclusiveMaximum", lambda a, b: a >= b, "<"),
        ):
            bound = schema.get(keyword)
            if bound is not None and operator(numeric, bound):
                return f"'{path}' must be {label} {bound}"
        if abs(numeric) > MAX_TOOL_ABS_NUMBER:
            return f"'{path}' exceeds the numeric safety limit"
    elif expected == "null":
        if value is not None:
            return f"'{path}' must be null"
    else:
        return f"'{path}' uses unsupported schema type '{expected}'"

    allowed = schema.get("enum")
    if isinstance(allowed, list) and value not in allowed:
        return f"'{path}' must be one of: {', '.join(map(str, allowed))}"
    return None
