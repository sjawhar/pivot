"""What the S3 tests of `tests/remote/` share: an S3 remote on moto (`s3`), the AWS profile it
reads (`use_profile`; `MFA_PROFILES` asks an MFA code, whose prompt is `MFA_PROMPT`), a project
whose one stage names it as its remote (`one_stage_project`), and calls of it whose `RemoteError`
is dropped (`calls`)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import aiobotocore.session
import yaml

from pivot import exceptions
from pivot.remote import storage

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Coroutine, Mapping

    import pytest

# An assume-role profile that asks an MFA code, over the profile `pivot-source`
MFA_ROLE = """\
[profile pivot-mfa]
role_arn = arn:aws:iam::123456789012:role/pivot
source_profile = pivot-source
mfa_serial = arn:aws:iam::123456789012:mfa/pivot
"""
# `MFA_ROLE` with its source profile's keys in the config
MFA_PROFILES = (
    "[profile pivot-source]\naws_access_key_id = a\naws_secret_access_key = b\n" + MFA_ROLE
)
# The prompt botocore gives for the MFA device of `MFA_ROLE`
MFA_PROMPT = "Enter MFA code for arn:aws:iam::123456789012:mfa/pivot: "

# A pipeline whose one stage, p/first, reads `in.txt`
ONE_STAGE = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    first(pipeline.input("in.txt", t=str))
"""


def s3(
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    credentials: Callable[[], object] | None = None,
) -> storage.S3Remote:
    """An S3 remote on moto; where `credentials` is given, each session resolves its credentials
    once, as `credentials` makes them."""
    monkeypatch.setenv("AWS_ENDPOINT_URL", moto_services["s3"])
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    if credentials is not None:
        made = dict[aiobotocore.session.AioSession, object]()

        async def get_credentials(session: aiobotocore.session.AioSession) -> object:
            if session not in made:
                made[session] = credentials()
            return made[session]

        monkeypatch.setattr(aiobotocore.session.AioSession, "get_credentials", get_credentials)
    return storage.S3Remote("s3://vr-relay-bucket/prefix")


def use_profile(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, profiles: str, profile: str
) -> None:
    """The AWS config file `profiles`, written under `root`, `profile` the profile in use, with
    no shared credentials file and no keys in the environment."""
    config, shared = root / "config", root / "credentials"
    config.write_text(profiles)
    shared.write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared))
    monkeypatch.setenv("AWS_PROFILE", profile)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def one_stage_project(root: pathlib.Path, url: str) -> None:
    """A project at `root` whose one stage, p/first (`ONE_STAGE`), reads `in.txt`, with one
    remote at `url`."""
    (root / "pipeline.py").write_text(ONE_STAGE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump({"remotes": {"origin": url}}))


async def calls(*made: Callable[[], Coroutine[object, object, object]]) -> None:
    """Await each of `made` in turn, each one's `RemoteError` (the bucket stands nowhere)
    dropped: what is counted is the credentials each resolves."""
    for call in made:
        with contextlib.suppress(exceptions.RemoteError):
            await call()
