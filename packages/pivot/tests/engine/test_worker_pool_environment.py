"""A prediction's check of what its run's workers would import (``cli.helpers.
refuse_as_the_pool_start``, through ``engine.worker_pool.refuse_hidden_dependencies``) leaves the
environment of the process that predicts as it found it: a notebook that predicts gets no
``PYTHONHASHSEED`` in its ``os.environ``, and keeps its own. Each row predicts in a new
interpreter, which, as such a notebook, has started no executor."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

# A prediction's check at the pool start of a run of an empty pipeline in the working directory,
# which holds no file that could hide a module; then the hash seed `os.environ` holds.
_PREDICT = """\
import os

from pivot import compose, status
from pivot.cli import helpers
from pivot.storage import cache, lock, workspace

stores = lock.ForeseenStores(cache.Published(None), workspace.Foreseen.empty())
walked = status.no_walk()._replace(pool_start_state=status.no_walk()._replace(stores=stores))
helpers.refuse_as_the_pool_start(compose.Pipeline("p"), walked)
print(os.environ.get("PYTHONHASHSEED"))
"""


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        pytest.param({}, "None", id="unset"),
        pytest.param({"PYTHONHASHSEED": "5"}, "5", id="set-by-the-user"),
    ],
)
def test_a_prediction_leaves_the_hash_seed_of_the_process_that_predicts_as_it_was(
    tmp_path: pathlib.Path, given: dict[str, str], kept: str
) -> None:
    (tmp_path / ".pivot").mkdir()
    environ = {k: v for k, v in helpers.clean_env().items() if k != "PYTHONHASHSEED"}

    done = subprocess.run(
        [sys.executable, "-c", _PREDICT],
        cwd=tmp_path,
        env={**environ, **given},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == kept, "the prediction changed PYTHONHASHSEED in os.environ"
