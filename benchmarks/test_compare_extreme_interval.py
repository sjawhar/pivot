from __future__ import annotations

import decimal
import math
import re
from typing import TYPE_CHECKING

import compare_test_helpers as helpers

if TYPE_CHECKING:
    import pathlib

    import pytest


def test_finite_interval_endpoint_remains_finite_in_the_report(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = helpers.rows([1.0] * 48, [1.0] * 48)
    head_values = [1.2] * 39 + [1e308] * 9
    head = helpers.rows(head_values, head_values)

    assert helpers.run_compare(tmp_path, base, head) == 1
    out, err = capsys.readouterr()
    assert err == "", err
    bounds = re.findall(r"nominal 95% CI ([^%]+)% to ([^%]+)%", out)
    assert len(bounds) == 2, out
    for lower_text, upper_text in bounds:
        lower = decimal.Decimal(lower_text)
        upper = decimal.Decimal(upper_text)
        assert lower == decimal.Decimal(20), out
        assert upper.is_finite(), "a finite ratio endpoint must not print as an infinite bound"
        assert math.isclose(float(upper / 100), 1e308, rel_tol=1e-12), upper
