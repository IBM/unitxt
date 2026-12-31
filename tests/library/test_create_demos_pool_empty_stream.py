# SPDX-License-Identifier: Apache-2.0
"""Regression tests for an empty demo source stream."""

from unitxt.standard import CreateDemosPool
from unitxt.stream import MultiStream


def _streams() -> MultiStream:
    return MultiStream.from_iterables(
        {
            "validation": [],
            "test": [{"input_fields": {"question": "Example"}}],
        }
    )


def test_empty_pool_with_removal_preserves_test_stream() -> None:
    pool = CreateDemosPool(
        from_stream="validation", demos_pool_size=2, demos_removed_from_data=True
    )

    result = pool(_streams())

    rows = list(result["test"])
    assert len(rows) == 1
    assert rows[0]["input_fields"] == {"question": "Example"}
    assert rows[0]["_demos_pool_"] == []
    assert list(result["validation"]) == []


def test_empty_pool_without_removal_defers_error_to_sampling() -> None:
    pool = CreateDemosPool(
        from_stream="validation", demos_pool_size=2, demos_removed_from_data=False
    )

    result = pool(_streams())

    rows = list(result["test"])
    assert len(rows) == 1
    assert rows[0]["input_fields"] == {"question": "Example"}
    assert rows[0]["_demos_pool_"] == []
