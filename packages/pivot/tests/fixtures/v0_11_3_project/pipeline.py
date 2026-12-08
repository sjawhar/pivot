import os
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    if os.environ.get("FIXTURE_STAGES_MUST_NOT_RUN"):
        raise RuntimeError("fmt/plan ran")
    return {"a.txt": "a\n", "b.txt": "b\n"}


@stage
def count(plan: dict[str, str]) -> str:
    if os.environ.get("FIXTURE_STAGES_MUST_NOT_RUN"):
        raise RuntimeError("fmt/count ran")
    return str(len(plan))


with Pipeline("fmt") as pipeline:
    count(plan())
