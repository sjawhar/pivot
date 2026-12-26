"""A moto bucket that is a project's remote (``s3_bucket``, ``reached_s3_bucket``), and the
remote as a `pivot` process reaches it (``Remote``).

boto3 is imported here, not in ``tests.helpers``: a worker that runs a stage a test module
defines imports that module and ``tests.helpers`` with it, and boto3 brings some 150 modules
that only the tests that use a bucket need."""

from __future__ import annotations

import typing
import uuid
from typing import TYPE_CHECKING, Any

import boto3

if TYPE_CHECKING:
    import pytest


class Remote(typing.NamedTuple):
    """A remote as a `pivot` process reaches it."""

    url: str  # as pivot normalizes it (``RemoteStorage.url``)
    env: dict[str, str]  # the environment that reaches it


class S3Client(typing.Protocol):
    """The boto3 S3 client calls these tests make; boto3 ships no stubs."""

    def create_bucket(self, **kwargs: object) -> object: ...

    def put_object(self, **kwargs: object) -> object: ...

    def get_object(self, **kwargs: object) -> dict[str, Any]: ...

    def delete_object(self, **kwargs: object) -> object: ...

    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...


class S3Bucket(typing.NamedTuple):
    """A moto bucket that is a project's remote, and a client for what it holds."""

    remote: Remote
    client: S3Client
    name: str


def s3_bucket(endpoint: str) -> S3Bucket:
    """A fresh bucket on the moto server at ``endpoint``, as the remote ``s3://<bucket>/cache``."""
    client = typing.cast(
        "S3Client",
        boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    name = f"shared-{uuid.uuid4().hex[:8]}"
    client.create_bucket(Bucket=name)
    env = {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    return S3Bucket(Remote(f"s3://{name}/cache", env), client, name)


def reached_s3_bucket(endpoint: str, monkeypatch: pytest.MonkeyPatch) -> S3Bucket:
    """A fresh bucket on the moto server at ``endpoint`` (``s3_bucket``), whose environment this
    process takes for the test: a backend opened here reaches it, and so does each worker
    process a run here starts."""
    made = s3_bucket(endpoint)
    for name, value in made.remote.env.items():
        monkeypatch.setenv(name, value)
    return made
