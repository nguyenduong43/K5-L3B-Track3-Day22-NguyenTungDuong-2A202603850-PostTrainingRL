"""Unit tests for Bonus S3 strict JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_valid_json_net_quantity(text, answer):
    assert parse_json_net_quantity(text) == int(answer)
    assert verify_json_net_quantity(text, answer, truncated=False) == 1.0


def test_rejects_duplicate_keys():
    # Standard json.loads would silently keep the last value (12)
    payload = '{"net_quantity": 99, "net_quantity": 12}'
    assert parse_json_net_quantity(payload) is None
    assert verify_json_net_quantity(payload, "12", truncated=False) == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_rejects_bool_values(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"net_quantity": 13}', "12", False),          # wrong value
    ('{"net_quantity": 12.0}', "12", False),        # float instead of int
    ('{"net_quantity": "12"}', "12", False),        # string instead of int
    ('{"net_quantity": null}', "0", False),         # null
    ('{"net_quantity": 12, "extra": 1}', "12", False),  # extra key
    ('{"answer": 12}', "12", False),                # wrong key
    ('[12]', "12", False),                          # array instead of object
    ('{"net_quantity": 12}', "12", True),           # truncated
    ('not json 12', "12", False),                   # invalid JSON
])
def test_rejects_wrong_values_and_invalid_contracts(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0
