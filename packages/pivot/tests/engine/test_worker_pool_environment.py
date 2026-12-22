"""A prediction's check of what its run's workers would import (``cli.helpers.
refuse_as_the_pool_start``, through ``engine.worker_pool.refuse_hidden_dependencies``) leaves the
environment of the process that predicts as it found it: a notebook that predicts gets no
``PYTHONHASHSEED`` in its ``os.environ``, and keeps its own. The probe children the check starts
get the hash seed a worker starts with: ``0`` where the user set none, else the user's. Each row
predicts in a new interpreter, which, as such a notebook, has started no executor."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

# A prediction's check at the pool start of a run of an empty pipeline in the working directory,
# which holds `tabnanny.py`: it hides a module of Python's own that no child imports, so the
# check starts its probe children and refuses nothing. Then this process's id and the hash seed
# its `os.environ` holds.
_PREDICT = """\
import os

from pivot import compose, status
from pivot.cli import helpers
from pivot.storage import cache, lock, workspace

stores = lock.ForeseenStores(cache.Published(None), workspace.Foreseen.empty())
walked = status.no_walk()._replace(pool_start_state=status.no_walk()._replace(stores=stores))
helpers.refuse_as_the_pool_start(compose.Pipeline("p"), walked)
print(os.getpid(), os.environ.get("PYTHONHASHSEED"))
"""

# Run at the startup of every interpreter with `startup` on `PYTHONPATH`: its id and the hash seed
# its environment gives it, one line each, in the file `SEED_LOG` names.
_SITECUSTOMIZE = """\
import os

with open(os.environ["SEED_LOG"], "a") as log:
    log.write(f"{os.getpid()} {os.environ.get('PYTHONHASHSEED')}\\n")
"""


@pytest.mark.parametrize(
    ("given", "kept", "probed"),
    [
        pytest.param({}, "None", "0", id="unset"),
        pytest.param({"PYTHONHASHSEED": "5"}, "5", "5", id="set-by-the-user"),
    ],
)
def test_a_prediction_leaves_the_hash_seed_of_the_process_that_predicts_as_it_was(
    tmp_path: pathlib.Path, given: dict[str, str], kept: str, probed: str
) -> None:
    (tmp_path / ".pivot").mkdir()
    (tmp_path / "tabnanny.py").write_text("")
    (tmp_path / "startup").mkdir()
    (tmp_path / "startup" / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    log = tmp_path / "seeds.log"
    environ = {k: v for k, v in helpers.clean_env().items() if k != "PYTHONHASHSEED"}

    done = subprocess.run(
        [sys.executable, "-c", _PREDICT],
        cwd=tmp_path,
        env={**environ, **given, "PYTHONPATH": str(tmp_path / "startup"), "SEED_LOG": str(log)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    predicting, seed = done.stdout.split()
    assert seed == kept, "the prediction changed PYTHONHASHSEED in os.environ"
    started = [line.split() for line in log.read_text().splitlines()]
    probes = [child_seed for pid, child_seed in started if pid != predicting]
    assert len(probes) == len(started) - 1, "the startup hook did not run in the predicting process"
    assert probes, "the check started no probe child"
    assert set(probes) == {probed}, probes
