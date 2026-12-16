"""The R2 guard: on the shared-key probes' and the c-r2 corpus's value shapes
(`r2_guard_forms.SHAPES`), `fingerprint._form`'s text and reports, replaying and recording,
equal those of 90a763ee, whose `_Form` is its text and its reports only. The expected outputs
in `r2_guard_forms.json` come from 90a763ee's pivot, written from `packages/pivot` by

    python -m tests.fingerprint.r2_guard_forms tests/fingerprint/r2_guard_forms.json
"""

import json
import pathlib

import pytest
from tests.fingerprint import r2_guard_forms

_EXPECTED: dict[str, object] = json.loads(
    (pathlib.Path(__file__).parent / "r2_guard_forms.json").read_text()
)


def test_the_expected_outputs_cover_every_shape() -> None:
    assert sorted(_EXPECTED) == sorted(r2_guard_forms.SHAPES), (
        "Regenerate r2_guard_forms.json under 90a763ee after a shape is added or removed"
    )


@pytest.mark.parametrize("name", sorted(r2_guard_forms.SHAPES))
def test_form_text_and_reports_equal_the_base_forms(name: str) -> None:
    assert r2_guard_forms.observe(r2_guard_forms.SHAPES[name]) == _EXPECTED[name], (
        f"_form's text or reports for {name} differ from 90a763ee's"
    )
