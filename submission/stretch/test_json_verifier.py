"""Unit tests for S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_net_quantity_json


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -24} \n', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_net_quantity_json(text, answer, truncated=False) == expected


def test_rejects_duplicate_keys():
    # Standard json.loads silently takes the last key ("12"); S3 must reject it.
    text = '{"net_quantity": 99, "net_quantity": 12}'
    assert parse_net_quantity_json(text) is None
    assert verify_net_quantity_json(text, "12", truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": 12, "extra": 1}', "12"),
        ('{"wrong_key": 12}', "12"),
        ('Kết quả: {"net_quantity": 12}', "12"),
        ('{"net_quantity": NaN}', "0"),
        ('{"net_quantity": 13}', "12"),
    ],
)
def test_rejects_invalid_types_values_and_prose(text, answer):
    assert verify_net_quantity_json(text, answer, truncated=False) == 0.0


def test_rejects_truncated():
    assert verify_net_quantity_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
