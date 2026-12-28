import os


def test_planted_failure_on_the_first_attempt() -> None:
    assert os.environ["GITHUB_RUN_ATTEMPT"] != "1", "planted"
