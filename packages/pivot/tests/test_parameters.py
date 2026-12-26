import pathlib

import pytest
import xxhash

from pivot import exceptions, parameters, stage_def, types
from pivot.compose import Pipeline, stage
from pivot.storage import lock, restore_record


class _ReadParams(stage_def.StageParams):
    lr: float = 0.01


@stage
def _read_stage(params: _ReadParams) -> None:
    pass


def _helper_pipeline(root: pathlib.Path) -> Pipeline:
    """A pipeline with the one stage 'p/_read_stage'."""
    with Pipeline("p", root=root) as pipeline:
        _read_stage(params=_ReadParams())
    return pipeline


_MALFORMED = b"p/_read_stage:\n  lr: [1\n"


def test_a_params_file_a_restore_writes_is_refused_as_the_run_refuses_the_file(
    tmp_path: pathlib.Path,
) -> None:
    """A prediction whose run first restores a malformed ``params.yaml`` gives the run's own
    refusal of it: the run reads the file the restore wrote, the prediction that file's object,
    and both parse its bytes alike, YAML's error mark naming the file's path for either."""
    pipeline = _helper_pipeline(tmp_path)
    params = tmp_path / "params.yaml"
    params.write_bytes(_MALFORMED)
    with pytest.raises(exceptions.ParamsError) as ran:
        parameters.load_params_yaml(pipeline, params, foresee=None)
    params.unlink()
    key = xxhash.xxh64(_MALFORMED).hexdigest()
    cache_dir = tmp_path / "cache"
    cache_object = cache_dir / key[:2] / key[2:]
    cache_object.parent.mkdir(parents=True)
    cache_object.write_bytes(_MALFORMED)
    foresee = lock.ForeseenStores.empty(cache_dir)
    foresee.view.restore(
        params, restore_record.Restored(types.FileHash(hash=key, isexec=False), None)
    )

    with pytest.raises(exceptions.ParamsError) as predicted:
        parameters.load_params_yaml(pipeline, params, foresee=foresee)

    assert str(predicted.value) == str(ran.value)
    assert f'in "{params}", line 2' in str(ran.value), ran.value
