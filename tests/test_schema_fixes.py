"""Schema edge cases from the 2026-12 review."""

from datetime import UTC, datetime, timedelta, timezone

from pydantic import TypeAdapter, ValidationError
import pytest

from aclientp.schema import (
    Annotations,
    InitialSessionConfigOption,
    SetSessionConfigOptionRequest,
)
from aclientp.schema.config_options import SessionConfigOptionValue
from aclientp.schema.messages import ClientResponseMessage
from aclientp.schema.v2 import common as v2_common
from aclientp.schema.v2.config_options import SelectSessionConfigOption
from aclientp.schema.v2.elicitation import MultiSelectItems, TitledMultiSelectItems


def test_v2_error_data_keeps_unknown_keys() -> None:
    raw = {"code": -32002, "message": "m", "data": {"sessionId": "s", "hint": "x"}}
    error = v2_common.Error.model_validate(raw)
    assert error.data == {"sessionId": "s", "hint": "x"}


def test_v2_error_data_of_a_known_shape_is_typed() -> None:
    raw = {"code": -32002, "message": "m", "data": {"sessionId": "s"}}
    error = v2_common.Error.model_validate(raw)
    assert isinstance(error.data, v2_common.SessionNotFoundErrorData)


def test_v1_envelope_keeps_unknown_result_keys() -> None:
    raw = {"jsonrpc": "2.0", "id": 1, "result": {"content": "x", "extraKey": 5}}
    assert ClientResponseMessage.model_validate(raw).result == {"content": "x", "extraKey": 5}


@pytest.mark.parametrize("request_id", [True, 1.0, None])
def test_v2_request_id_is_strict(request_id: object) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(v2_common.RequestId).validate_python(request_id)


def test_v2_select_options_need_at_least_one() -> None:
    with pytest.raises(ValidationError):
        SelectSessionConfigOption.model_validate({
            "configId": "c",
            "name": "n",
            "currentValue": "v",
            "options": [],
        })


def test_v2_titled_multi_select_by_field_name() -> None:
    items = TypeAdapter(MultiSelectItems).validate_python({
        "any_of": [{"const": "a", "title": "A"}]
    })
    assert isinstance(items, TitledMultiSelectItems)


def test_annotations_convert_aware_datetimes_to_utc() -> None:
    cest = timezone(timedelta(hours=2))
    annotations = Annotations.optionally_create(
        last_modified=datetime(2026, 6, 1, 14, 0, tzinfo=cest)
    )
    assert annotations is not None
    assert annotations.last_modified == "2026-06-01T12:00:00Z"
    naive = Annotations.optionally_create(last_modified=datetime(2026, 6, 1, 14, 0))
    assert naive is not None
    assert naive.last_modified == "2026-06-01T14:00:00Z"
    utc = Annotations.optionally_create(last_modified=datetime(2026, 6, 1, 14, 0, tzinfo=UTC))
    assert utc is not None
    assert utc.last_modified == "2026-06-01T14:00:00Z"


def test_initial_config_option_reads_unknown_types_with_string_values() -> None:
    option = InitialSessionConfigOption.model_validate({
        "configId": "c",
        "type": "future",
        "value": "v",
    })
    assert option.value == "v"


@pytest.mark.parametrize(
    "raw",
    [
        {"configId": "c", "value": True},  # A bool needs type "boolean"
        {"configId": "c", "type": "boolean", "value": "yes"},
    ],
)
def test_config_values_match_their_type(raw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        InitialSessionConfigOption.model_validate(raw)
    with pytest.raises(ValidationError):
        SetSessionConfigOptionRequest.model_validate({"sessionId": "s", **raw})


def test_boolean_typed_value_is_no_value_id() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(SessionConfigOptionValue).validate_python({"type": "boolean", "value": "x"})
