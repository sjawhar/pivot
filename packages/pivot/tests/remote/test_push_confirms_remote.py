"""`pivot push` asks the remote itself about every object it considers before it skips one, and
`pivot status --remote` counts an object on the remote only when the remote's listing holds it.
The ``remote:`` index in the state database is a hint neither trusts.

Each test runs the CLI in this process (``CliRunner``) in a project whose one remote, ``origin``,
is a fresh bucket on moto (S3) or on fake-gcs-server (GCS, which needs Docker: skipped without
it, run in CI). Requests are counted by spies on the backend class, installed after the setup's
uploads: ``bulk_exists`` (one batch question), the per-object existence request
(``S3Remote._head_exists``, ``GCSRemote._exists``) and the listing of a key prefix
(``S3Remote._list_names``, ``GCSRemote._iter_keys``). A listing of ``<prefix>files/<two hex>/``
is a batch's; one of ``<prefix>files/`` is the whole listing `pivot status --remote` reads.

A test marked "Red" states a rule the old code broke. A test marked "Kept" states what the old
code did too, and names the wrong code that makes it fail; each such wrong code is a temporary
edit for one run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import pathlib
import re
from typing import TYPE_CHECKING, NamedTuple

import pytest
import xxhash

from pivot import cli, exceptions
from pivot.remote import batch, gcs, keys, run_cache, storage
from pivot.storage import cache, state, track
from tests import conftest
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable

    import click.testing
    from _pytest.mark import ParameterSet
    from pytest_mock import MockerFixture, MockType

type _Remote = restores._Remote

_REMOTE = restores._REMOTE
# The bytes of data.txt, the one tracked file, and its object's hash
_DATA = b"the bytes of data.txt\n"
_HASH = xxhash.xxh64(_DATA).hexdigest()
# Objects of another project: entries a project's index may list that its cache lacks
_KEPT = b"an object of another project the remote holds\n"
_GONE = b"an object of another project the remote lost\n"
# What an injected remote failure says, and the tip pivot adds to a connection error
_CAUSE = "the remote stopped answering"
_TIP = "Tip: Check network connection and remote credentials"
_UPLOAD_ERROR = "the upload broke off"
# A URL the index records for origin before the project pointed origin elsewhere
_OLD_URL = "s3://another-bucket/another-prefix"
# What ``_After`` shows for the remote's own URL, in the URL the index records and on stderr
_ITS_URL = "<the remote's own URL>"
# The name of a key in each prefix that is no cache object, after every cache object's name
_STRAY = "z" * 14
_PUSH = ()
_DRY_RUN = ("--dry-run",)
_TWO_HEX = re.compile(r"[0-9a-f]{2}/")


def _hash(content: bytes) -> str:
    return xxhash.xxh64(content).hexdigest()


def _hashes(contents: Iterable[bytes]) -> list[str]:
    return sorted(_hash(content) for content in contents)


def _objects(count: int) -> list[bytes]:
    """The bytes of ``count`` distinct objects."""
    return [f"object {index} of {count}\n".encode() for index in range(count)]


_KEPT_HASH = _hash(_KEPT)
_GONE_HASH = _hash(_GONE)


# =============================================================================
# The remote and its requests
# =============================================================================


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> _Remote:
    """A remote on a fresh bucket (``test_remote_run_cache.open_test_remote``)."""
    return restores.open_test_remote(request, request.param)


class _Backend(NamedTuple):
    """A backend class, and the names of the callables it gives ``batch.bulk_exists`` and
    ``batch.transfer_batch``: each looked up on the instance when the batch runs, so a patch
    of the class reaches every remote this process opens."""

    cls: type[storage.S3Remote] | type[gcs.GCSRemote]
    exists_one: str  # one request asking whether one object exists
    list_names: str  # one listing of a key prefix
    upload_one: str  # one object's upload


_BACKENDS: dict[type[object], _Backend] = {
    storage.S3Remote: _Backend(storage.S3Remote, "_head_exists", "_list_names", "_upload_one"),
    gcs.GCSRemote: _Backend(gcs.GCSRemote, "_exists", "_iter_keys", "_upload"),
}


def _backend(remote: _Remote) -> _Backend:
    return _BACKENDS[type(remote)]


class _Spies(NamedTuple):
    """The callables of a backend class that count what the remote is asked."""

    bulk_exists: MockType
    exists_one: MockType
    list_names: MockType


class _Requests(NamedTuple):
    """What the remote was asked."""

    batches: int  # calls of ``bulk_exists``: one batch question each
    exists: int  # requests asking whether one object exists
    listed: list[str]  # the two-character prefix of each prefix a batch listed, sorted
    whole_listings: int  # listings of every cache object, as `pivot status --remote` reads


# One batch question about one object, in one existence request
_ONE_QUESTION = _Requests(batches=1, exists=1, listed=[], whole_listings=0)
# The whole listing that `pivot status --remote` reads, and nothing else
_STATUS_LISTING = _Requests(batches=0, exists=0, listed=[], whole_listings=1)
_NOTHING = _Requests(batches=0, exists=0, listed=[], whole_listings=0)


def _spy(mocker: MockerFixture, remote: _Remote) -> _Spies:
    """Count, from now on, what the remote is asked by any instance of its backend class."""
    backend = _backend(remote)
    return _Spies(
        mocker.spy(backend.cls, "bulk_exists"),
        mocker.spy(backend.cls, backend.exists_one),
        mocker.spy(backend.cls, backend.list_names),
    )


def _requests(spies: _Spies, remote: _Remote) -> _Requests:
    """What ``spies`` saw the remote asked. A listing call's key prefix is its third argument,
    after the instance and the client, on both backends."""
    files = f"{remote.prefix}files/"
    listed = list[str]()
    whole = 0
    for call in spies.list_names.call_args_list:
        key_prefix = str(call.args[2])
        if key_prefix == files:
            whole += 1
        elif key_prefix.startswith(files) and _TWO_HEX.fullmatch(key_prefix.removeprefix(files)):
            listed.append(key_prefix.removeprefix(files)[:2])
    return _Requests(
        spies.bulk_exists.call_count, spies.exists_one.call_count, sorted(listed), whole
    )


def _prefix_listings(hashes: Iterable[str]) -> _Requests:
    """One batch question about ``hashes``, answered by one listing of each of their
    two-character prefixes and no existence request."""
    return _Requests(batches=1, exists=0, listed=sorted({h[:2] for h in hashes}), whole_listings=0)


def _record_listed(mocker: MockerFixture, backend: _Backend) -> list[str]:
    """Record, from now on, each object name a listing of ``backend``'s class yields."""
    yielded = list[str]()
    original = getattr(backend.cls, backend.list_names)

    async def listed(
        self: object, client: object, key_prefix: str, *rest: str
    ) -> AsyncGenerator[str]:
        async with contextlib.aclosing(original(self, client, key_prefix, *rest)) as names:
            async for name in names:
                yielded.append(name)
                yield name

    mocker.patch.object(backend.cls, backend.list_names, listed)
    return yielded


def _hold(remote: _Remote, contents: Iterable[bytes], sources: pathlib.Path) -> None:
    """Put each of ``contents`` on ``remote`` at its hash, with the backend's own
    ``upload_batch``, from a file of its bytes under ``sources``."""
    sources.mkdir(parents=True, exist_ok=True)
    items = list[tuple[pathlib.Path, str]]()
    for content in contents:
        source = sources / _hash(content)
        source.write_bytes(content)
        items.append((source, source.name))
    results = asyncio.run(remote.upload_batch(items))
    assert [result["success"] for result in results] == [True] * len(items), results


def _put_strays(remote: _Remote, prefixes: Iterable[str]) -> None:
    """Put on ``remote``, in each of ``prefixes``, a key that is no cache object and that a
    listing yields after every cache object of that prefix."""

    async def put() -> None:
        async with restores._bucket(remote) as bucket:
            for prefix in prefixes:
                await bucket.put(f"{remote.prefix}files/{prefix}/{_STRAY}", b"no cache object")

    asyncio.run(put())


def _held(remote: _Remote) -> set[str]:
    """Every cache object ``remote`` holds, read with the backend's own client (no spy sees
    it)."""

    async def names() -> list[str]:
        async with restores._bucket(remote) as bucket:
            return await bucket.backend.names(f"{remote.prefix}files/")

    return {
        hash_
        for name in asyncio.run(names())
        if (hash_ := keys.key_to_hash(remote.prefix, name)) is not None
    }


# =============================================================================
# The project
# =============================================================================


def _project(root: pathlib.Path, remote: _Remote) -> None:
    """Make ``root`` a project whose one remote, origin, is ``remote``, with an empty cache."""
    (root / ".pivot" / "config.yaml").write_text(f"remotes:\n  {_REMOTE}: {remote.url}\n")
    (root / ".pivot" / "cache" / "files").mkdir(parents=True)


def _track(root: pathlib.Path) -> None:
    """Track data.txt (``_DATA``) in ``root`` through data.txt.pvt."""
    (root / "data.txt").write_bytes(_DATA)
    track.write_pvt_file(
        root / "data.txt.pvt", track.PvtData(path="data.txt", hash=_HASH, size=len(_DATA))
    )


def _cache(root: pathlib.Path, contents: Iterable[bytes]) -> list[str]:
    """Put each of ``contents`` in ``root``'s cache at its xxh64 key; their hashes, sorted."""
    files = root / ".pivot" / "cache" / "files"
    for content in contents:
        path = cache.get_cache_path(files, _hash(content))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return _hashes(contents)


def _index(root: pathlib.Path, url: str, hashes: Iterable[str]) -> None:
    """Record in ``root``'s state database that origin is at ``url`` and holds ``hashes``."""
    with state.StateDB(root / ".pivot") as db:
        db.remote_set_url(_REMOTE, url)
        db.remote_hashes_add(_REMOTE, hashes)


def _one_object(
    root: pathlib.Path,
    remote: _Remote,
    *,
    cached: Iterable[bytes],
    indexed: Iterable[str],
    url: str | None = None,
) -> None:
    """Make ``root`` a project tracking data.txt, whose cache holds ``cached`` and whose index
    records origin at ``url`` (the remote's own when None) holding ``indexed``."""
    _project(root, remote)
    _track(root)
    _cache(root, cached)
    _index(root, remote.url if url is None else url, indexed)


def _recorded(
    root: pathlib.Path, remote: _Remote, known: Iterable[str]
) -> tuple[str | None, set[str]]:
    """The URL ``root``'s index records for origin (``_ITS_URL`` when it is the remote's own),
    and the entries it lists of ``known``, the objects the test names."""
    with state.StateDB(root / ".pivot") as db:
        url = db.remote_get_url(_REMOTE)
        index = db.remote_hashes_intersection(_REMOTE, set(known))
    return (_ITS_URL if url == remote.url else url), index


class _After(NamedTuple):
    """What a command gave and left: its exit code, its stdout and stderr lines (the remote's
    URL shown as ``_ITS_URL``), the URL the index records for origin (``_recorded``), the entries
    it lists, and the cache objects the remote holds."""

    code: int
    stdout: list[str]
    stderr: list[str]
    url: str | None
    entries: set[str]
    held: set[str]


def _after(
    result: click.testing.Result, root: pathlib.Path, remote: _Remote, known: Iterable[str]
) -> _After:
    url, index = _recorded(root, remote, known)
    return _After(
        result.exit_code,
        result.stdout.splitlines(),
        [line.replace(remote.url, _ITS_URL) for line in result.stderr.splitlines()],
        url,
        index,
        _held(remote),
    )


def _pushed(transferred: int, skipped: int, failed: int) -> str:
    return f"Pushed to '{_REMOTE}': {transferred} transferred, {skipped} skipped, {failed} failed"


def _would(count: int) -> str:
    return f"Would push {count} file(s) to '{_REMOTE}'"


def _cannot_push(hash_: str) -> str:
    return (
        f"  Error: Cannot push {hash_}: remote '{_REMOTE}' lacks it and the local cache does "
        + "not hold it"
    )


# The lines a command that fails with a connection error raised by the remote prints on stderr
_CONNECTION_FAILED = [f"Error: {_CAUSE}", "", _TIP]


def _push_one_object(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    remote: _Remote,
    args: tuple[str, ...],
    *,
    cached: Iterable[bytes],
    held: Iterable[bytes],
    indexed: Iterable[str],
) -> tuple[_Requests, _After]:
    """`pivot push` with ``args`` of data.txt, in a project whose cache holds ``cached`` and
    whose index lists ``indexed``, on a remote holding ``held``: what it asked and gave."""
    _hold(remote, held, tmp_path / "sources")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _one_object(root, remote, cached=cached, indexed=indexed)
        spies = _spy(mocker, remote)
        result = runner.invoke(cli.cli, ["push", *args, "data.txt"])
        return _requests(spies, remote), _after(result, root, remote, [_HASH])


# =============================================================================
# The push of one object, and its dry run
# =============================================================================


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH, _After(0, [_pushed(0, 1, 0)], [], _ITS_URL, {_HASH}, {_HASH}), id="push"
        ),
        pytest.param(
            _DRY_RUN, _After(0, [_would(0)], [], _ITS_URL, {_HASH}, {_HASH}), id="dry-run"
        ),
    ],
)
def test_an_indexed_object_the_remote_holds_is_asked_for_and_skipped(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index lists data.txt's object and the remote holds it: the push asks the remote, in
    one batch, and skips it; its entry stays. The dry run asks the same and writes nothing.

    Red: the old rule skipped an object the index lists without asking the remote."""
    asked, after = _push_one_object(
        runner, tmp_path, mocker, remote, args, cached=[_DATA], held=[_DATA], indexed=[_HASH]
    )

    assert asked == _ONE_QUESTION, "the push asks the remote about the object it skips"
    assert after == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH, _After(0, [_pushed(1, 0, 0)], [], _ITS_URL, {_HASH}, {_HASH}), id="push"
        ),
        pytest.param(_DRY_RUN, _After(0, [_would(1)], [], _ITS_URL, {_HASH}, set()), id="dry-run"),
    ],
)
def test_an_indexed_object_the_remote_lost_is_sent_from_the_cache(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index lists data.txt's object, the remote lost it and the cache holds it: the push
    asks the remote and sends it again; the index lists it after. The dry run would send it.

    Red: the old rule skipped an object the index lists, so the remote never got it back."""
    asked, after = _push_one_object(
        runner, tmp_path, mocker, remote, args, cached=[_DATA], held=[], indexed=[_HASH]
    )

    assert asked == _ONE_QUESTION, "the push asks the remote about the object the index lists"
    assert after == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH,
            _After(1, [_pushed(0, 0, 1)], [_cannot_push(_HASH)], _ITS_URL, set(), set()),
            id="push",
        ),
        pytest.param(
            _DRY_RUN,
            _After(1, [_would(0)], [_cannot_push(_HASH)], _ITS_URL, {_HASH}, set()),
            id="dry-run",
        ),
    ],
)
def test_an_indexed_object_neither_holds_fails_the_push_naming_it(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index lists data.txt's object, and neither the remote nor the cache holds it: the
    push fails naming it and drops its entry. The dry run fails the same, writing nothing.

    Red: the old rule skipped an object the index lists and reported the push a success."""
    asked, after = _push_one_object(
        runner, tmp_path, mocker, remote, args, cached=[], held=[], indexed=[_HASH]
    )

    assert asked == _ONE_QUESTION, "the push asks the remote about the object the index lists"
    assert after == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH, _After(0, [_pushed(0, 1, 0)], [], _ITS_URL, {_HASH}, {_HASH}), id="push"
        ),
        pytest.param(_DRY_RUN, _After(0, [_would(0)], [], _ITS_URL, set(), {_HASH}), id="dry-run"),
    ],
)
def test_an_unindexed_object_the_remote_holds_is_skipped_and_indexed(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index does not list data.txt's object and the remote holds it: the push asks, skips
    it and indexes it. The dry run asks the same and writes nothing.

    Kept: the push and the dry run fail under M-IDX, where ``_plan_push`` takes
    ``absent = sorted(hashes - indexed)`` from the index and asks the remote nothing (the dry run
    reads the index the same way). The push fails under M-HELD, where ``_push_objects`` drops its
    ``remote_hashes_add(remote_name, on_remote - indexed)``."""
    asked, after = _push_one_object(
        runner, tmp_path, mocker, remote, args, cached=[_DATA], held=[_DATA], indexed=[]
    )

    assert asked == _ONE_QUESTION, "the push asks the remote about the object"
    assert after == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH, _After(0, [_pushed(1, 0, 0)], [], _ITS_URL, {_HASH}, {_HASH}), id="push"
        ),
        pytest.param(_DRY_RUN, _After(0, [_would(1)], [], _ITS_URL, set(), set()), id="dry-run"),
    ],
)
def test_an_unindexed_object_the_remote_lacks_is_sent_and_indexed(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index does not list data.txt's object, the remote lacks it and the cache holds it:
    the push sends it and indexes it. The dry run would send it, and writes nothing.

    Kept: the push and the dry run fail under M-IDX, where ``_plan_push`` takes
    ``absent = sorted(hashes - indexed)`` from the index and asks the remote nothing (the dry run
    reads the index the same way). The push fails under M-SENT, where ``_push_objects`` drops the
    ``remote_hashes_add`` of the hashes it sent."""
    asked, after = _push_one_object(
        runner, tmp_path, mocker, remote, args, cached=[_DATA], held=[], indexed=[]
    )

    assert asked == _ONE_QUESTION, "the push asks the remote about the object"
    assert after == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH,
            _After(1, [_pushed(0, 0, 1)], [_cannot_push(_HASH)], _ITS_URL, set(), set()),
            id="push",
        ),
        pytest.param(
            _DRY_RUN,
            _After(1, [_would(0)], [_cannot_push(_HASH)], _ITS_URL, set(), set()),
            id="dry-run",
        ),
    ],
)
def test_an_unindexed_object_neither_holds_fails_the_push_naming_it(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index does not list data.txt's object, and neither the remote nor the cache holds
    it: the push fails naming it and indexes nothing. The dry run fails the same.

    Kept: the push and the dry run fail under M-IDX, where ``_plan_push`` takes
    ``absent = sorted(hashes - indexed)`` from the index and asks the remote nothing (the dry run
    reads the index the same way). Both fail under M-UNAV, where ``_plan_push`` counts each
    unavailable hash as on the remote."""
    asked, after = _push_one_object(
        runner, tmp_path, mocker, remote, args, cached=[], held=[], indexed=[]
    )

    assert asked == _ONE_QUESTION, "the push asks the remote about the object"
    assert after == expected


@pytest.mark.parametrize(
    "args", [pytest.param(_PUSH, id="push"), pytest.param(_DRY_RUN, id="dry-run")]
)
def test_a_push_of_no_object_asks_the_remote_nothing(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
) -> None:
    """An untargeted push of an empty cache pushes nothing, asks the remote nothing, and
    records no URL for origin. Its dry run does the same.

    Kept: the push fails under M-EMPTY, where ``_push_objects`` calls
    ``await remote.list_hashes()`` before its check for no objects; the dry run fails under the
    same call made by ``push_dry_run`` before its own check."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote)
        spies = _spy(mocker, remote)
        result = runner.invoke(cli.cli, ["push", *args])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, [])

    assert asked == _NOTHING, "nothing to push asks the remote nothing"
    assert after == _After(0, ["No files to push"], [], None, set(), set())


# =============================================================================
# 49, 50 and 51 objects: one request each below 50, one listing of each prefix from 50
# =============================================================================


def _listing_pair(
    count: int, by_listing: bool, indexed_part: str
) -> tuple[ParameterSet, ParameterSet]:
    """The push and the dry run of ``count`` objects the remote holds, with the index listing
    none of them (``indexed_part`` "none") or the first half in sorted order ("half"): what each
    asks, by one listing of each prefix or one existence request of each, and what each gives."""
    contents = _objects(count)
    hashes = _hashes(contents)
    indexed = {"none": list[str](), "half": hashes[: count // 2]}[indexed_part]
    requests = (
        _prefix_listings(hashes)
        if by_listing
        else _Requests(batches=1, exists=count, listed=[], whole_listings=0)
    )
    pushed = _After(0, [_pushed(0, count, 0)], [], _ITS_URL, set(hashes), set(hashes))
    dry = _After(0, [_would(0)], [], _ITS_URL, set(indexed), set(hashes))
    return (
        pytest.param(
            contents, indexed, _PUSH, requests, pushed, id=f"{count}-index-{indexed_part}-push"
        ),
        pytest.param(
            contents, indexed, _DRY_RUN, requests, dry, id=f"{count}-index-{indexed_part}-dry-run"
        ),
    )


# Below 50 objects a batch asks one existence request of each, from 50 it lists each prefix:
# written out here, not read from ``batch.BULK_EXISTS_LIST_THRESHOLD``, so a wrong threshold fails
_LISTING_CASES = [
    case
    for count, by_listing in ((49, False), (50, True), (51, True))
    for indexed_part in ("none", "half")
    for case in _listing_pair(count, by_listing, indexed_part)
]


@pytest.mark.parametrize(("contents", "indexed", "args", "requests", "expected"), _LISTING_CASES)
def test_the_confirmation_lists_from_fifty_objects(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    contents: list[bytes],
    indexed: list[str],
    args: tuple[str, ...],
    requests: _Requests,
    expected: _After,
) -> None:
    """The cache holds 49, 50 or 51 objects, all of which the remote holds. An untargeted push
    asks the remote about every one in one batch: with 49, one existence request each and no
    listing; with 50 and 51, one listing of each of their two-character prefixes and no
    existence request. It skips them all and the index lists them all after; the dry run asks
    the same and writes nothing.

    With the index listing none: kept. It fails under M-IDX, where ``_plan_push`` takes
    ``absent = sorted(hashes - indexed)`` from the index and asks the remote nothing. The 49
    row fails under M-49, which sets ``batch.BULK_EXISTS_LIST_THRESHOLD = 49``. The 50 and 51
    rows fail under M-52, which sets ``batch.BULK_EXISTS_LIST_THRESHOLD = 52``.

    With the index listing the first half: red. The old rule asked only about the objects the
    index does not list, so its requests followed the other half's size."""
    _hold(remote, contents, tmp_path / "sources")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote)
        hashes = _cache(root, contents)
        _index(root, remote.url, indexed)
        spies = _spy(mocker, remote)
        result = runner.invoke(cli.cli, ["push", *args])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, hashes)

    assert asked == requests, "one batch question about every object the push considers"
    assert after == expected


_FIFTY = _objects(50)
_FIFTY_HASHES = _hashes(_FIFTY)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH,
            _After(0, [_pushed(0, 50, 0)], [], _ITS_URL, set(_FIFTY_HASHES), set(_FIFTY_HASHES)),
            id="push",
        ),
        pytest.param(
            _DRY_RUN, _After(0, [_would(0)], [], _ITS_URL, set(), set(_FIFTY_HASHES)), id="dry-run"
        ),
    ],
)
def test_a_listing_stops_once_it_has_found_every_object(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The cache holds 50 objects, all on the remote and none indexed; in each of their
    prefixes the remote also holds a key that is no cache object, which a listing yields after
    every cache object of the prefix. An untargeted push lists each prefix once and stops
    before that key; it skips all 50. Its dry run lists the same, writing nothing.

    Kept: fails under M-STOP, which deletes the ``break`` in ``batch._exists_via_list``."""
    _hold(remote, _FIFTY, tmp_path / "sources")
    _put_strays(remote, sorted({hash_[:2] for hash_ in _FIFTY_HASHES}))
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote)
        _cache(root, _FIFTY)
        _index(root, remote.url, [])
        yielded = _record_listed(mocker, _backend(remote))
        spies = _spy(mocker, remote)
        result = runner.invoke(cli.cli, ["push", *args])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, _FIFTY_HASHES)

    assert asked == _prefix_listings(_FIFTY_HASHES), "one listing of each prefix, no HEAD"
    assert [name for name in yielded if name.endswith(f"/{_STRAY}")] == [], (
        "each listing stops once it has found every object of its prefix"
    )
    assert after == expected


# =============================================================================
# A confirmation that fails, and an index recorded for another URL
# =============================================================================


@pytest.mark.parametrize(
    "indexed", [pytest.param((), id="index-none"), pytest.param((_HASH,), id="index-all")]
)
@pytest.mark.parametrize(
    "args", [pytest.param(_PUSH, id="push"), pytest.param(_DRY_RUN, id="dry-run")]
)
def test_a_failed_confirmation_fails_the_push_and_changes_nothing(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    indexed: tuple[str, ...],
) -> None:
    """The batch question fails with the remote's error, after the push recorded origin's URL:
    an untargeted push fails naming the cause, sends nothing and changes no index entry. Its
    dry run fails the same.

    With the index listing none: kept. It fails under M-IDX, where ``_plan_push`` takes
    ``absent = sorted(hashes - indexed)`` from the index and asks the remote nothing. It fails
    under M-SWALLOW, where ``_plan_push`` takes a returned ``RemoteError`` as "the remote lacks
    every hash".

    With the index listing all: red. The old rule skipped every indexed object without asking,
    so the push reported a success while the remote could not answer."""
    backend = _backend(remote)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote)
        _cache(root, [_DATA])
        _index(root, remote.url, indexed)
        # Patched before the spies: a spy cannot stand under an autospec patch
        failing = mocker.patch.object(
            backend.cls,
            "bulk_exists",
            autospec=True,
            side_effect=exceptions.RemoteConnectionError(_CAUSE),
        )
        spies = _Spies(
            failing,
            mocker.spy(backend.cls, backend.exists_one),
            mocker.spy(backend.cls, backend.list_names),
        )
        result = runner.invoke(cli.cli, ["push", *args])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, [_HASH])

    assert asked == _Requests(batches=1, exists=0, listed=[], whole_listings=0), (
        "the push asks the remote in one batch"
    )
    assert after == _After(1, [], _CONNECTION_FAILED, _ITS_URL, set(indexed), set())


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            _PUSH,
            _After(
                0,
                [_pushed(1, 0, 0)],
                [
                    f"Remote '{_REMOTE}' URL changed ({_OLD_URL} → {_ITS_URL}), "
                    + "clearing cached index"
                ],
                _ITS_URL,
                {_HASH},
                {_HASH},
            ),
            id="push",
        ),
        pytest.param(
            _DRY_RUN,
            _After(0, [_would(1)], [], _OLD_URL, {_HASH, _KEPT_HASH}, set()),
            id="dry-run",
        ),
    ],
)
def test_a_push_clears_an_index_recorded_for_another_url_first(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    args: tuple[str, ...],
    expected: _After,
) -> None:
    """The index records origin at another URL, listing data.txt's object and another one; the
    remote lacks data.txt's object, which the cache holds. The push clears that index and
    records the remote's URL, then asks and sends the object; only its entry is listed after.
    The dry run would send it, and leaves the URL and both entries as they were.

    Kept: the push fails under M-URL, where ``_push_objects`` skips ``check_remote_url``, and
    under M-IDX, where ``_plan_push`` takes ``absent = sorted(hashes - indexed)`` from the index
    and asks the remote nothing. The dry run fails under M-DRYIDX, where it skips each hash the
    index lists, whatever URL the index records."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _one_object(root, remote, cached=[_DATA], indexed=[_HASH, _KEPT_HASH], url=_OLD_URL)
        spies = _spy(mocker, remote)
        result = runner.invoke(cli.cli, ["push", *args, "data.txt"])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, [_HASH, _KEPT_HASH])

    assert asked == _ONE_QUESTION, "the push asks the remote about the object"
    assert after == expected


# =============================================================================
# A failed upload, and an upload that cannot start
# =============================================================================


@pytest.mark.parametrize(
    "indexed", [pytest.param((), id="not-indexed"), pytest.param((_HASH,), id="indexed")]
)
def test_a_failed_upload_leaves_no_index_entry(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    indexed: tuple[str, ...],
) -> None:
    """The remote lacks data.txt's object, which the cache holds, and its upload fails: the push
    fails naming the upload's error, and the index lists no entry for the object.

    Indexed: red. The old rule skipped the object the index lists, so nothing was uploaded and
    the stale entry stayed.

    Not indexed: kept. It fails under M-SENT-ALL, where ``_push_objects`` adds every uploaded
    hash to the index, the failed ones too."""
    backend = _backend(remote)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _one_object(root, remote, cached=[_DATA], indexed=indexed)
        spies = _spy(mocker, remote)
        mocker.patch.object(
            backend.cls, backend.upload_one, autospec=True, side_effect=OSError(_UPLOAD_ERROR)
        )
        result = runner.invoke(cli.cli, ["push", "data.txt"])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, [_HASH])

    assert asked == _ONE_QUESTION, "the push asks the remote about the object"
    assert after == _After(
        1, [_pushed(0, 0, 1)], [f"  Error: {_UPLOAD_ERROR}"], _ITS_URL, set(), set()
    )


def test_a_push_whose_upload_cannot_start_keeps_what_the_remote_answered(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """The cache holds three objects; the remote holds the first and the third; the index lists
    the first and the second. The backend's ``upload_batch`` cannot start: the push fails naming
    the cause, and the index lists what the remote answered it holds, the first and the third,
    and not the second.

    Red: the old rule skipped the second without asking, so it never tried the upload, and the
    index kept listing an object the remote lost."""
    first, second, third = (b"the first object\n", b"the second object\n", b"the third object\n")
    _hold(remote, [first, third], tmp_path / "sources")
    backend = _backend(remote)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote)
        _cache(root, [first, second, third])
        _index(root, remote.url, [_hash(first), _hash(second)])
        spies = _spy(mocker, remote)
        upload = mocker.patch.object(
            backend.cls,
            "upload_batch",
            autospec=True,
            side_effect=exceptions.RemoteConnectionError(_CAUSE),
        )
        result = runner.invoke(cli.cli, ["push"])
        asked = _requests(spies, remote)
        after = _after(result, root, remote, _hashes([first, second, third]))

    assert asked == _Requests(batches=1, exists=3, listed=[], whole_listings=0), (
        "the push asks the remote about all three objects in one batch"
    )
    assert after == _After(
        1,
        [],
        _CONNECTION_FAILED,
        _ITS_URL,
        {_hash(first), _hash(third)},
        {_hash(first), _hash(third)},
    )
    assert upload.call_count == 1, "the push tried to upload the second object"


# =============================================================================
# One absent-object function for the plain push and the row push
# =============================================================================


def test_the_plain_push_and_the_row_push_ask_one_absent_function(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """An untargeted push of one cached object asks ``batch.absent`` once, about that object;
    a row push of it (``run_cache.push_row``, a stage with no row) asks it once more, about the
    same object, and reports ``no_row``.

    Red: the old plain push asked ``remote.bulk_exists`` itself, beside the row push's own
    function, so the two pushes had two rules for which objects the remote lacks."""
    absent = mocker.spy(batch, "absent")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote)
        (hash_,) = _cache(root, [_DATA])
        result = runner.invoke(cli.cli, ["push"])
        by_push = [call.args[1] for call in absent.call_args_list]
        row = asyncio.run(
            run_cache.push_row(
                remote, root / ".pivot" / "cache" / "files", "s", "0" * 64, None, [hash_], jobs=4
            )
        )

    assert (result.exit_code, result.stdout.splitlines()) == (0, [_pushed(1, 0, 0)])
    assert by_push == [[hash_]], "the plain push asks the absent-object function once"
    assert [call.args[1] for call in absent.call_args_list] == [[hash_], [hash_]], (
        "the row push asks the same function once more"
    )
    assert row == run_cache.RowPush("no_row", 0, "")


# =============================================================================
# `pivot status --remote`
# =============================================================================


def _report(remote: _Remote, push_count: int) -> dict[str, object]:
    """The remote part of `pivot status --remote --json` for origin at ``remote``."""
    return {"name": _REMOTE, "url": remote.url, "push_count": push_count, "pull_count": 0}


class _Status(NamedTuple):
    """What `pivot status --remote --json` asked and gave: its requests, its exit code, its
    stderr lines, the remote part of its JSON, and the URL and entries the index records
    after (``_recorded``)."""

    asked: _Requests
    code: int
    stderr: list[str]
    report: object
    url: str | None
    entries: set[str]


def _status_of_one_object(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    remote: _Remote,
    *,
    indexed: Iterable[str],
    known: Iterable[str],
) -> _Status:
    """`pivot status --remote --json` in a project whose cache holds data.txt's object alone and
    whose index lists ``indexed``."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _one_object(root, remote, cached=[_DATA], indexed=indexed)
        spies = _spy(mocker, remote)
        result = runner.invoke(cli.cli, ["status", "--remote", "--json"])
        asked = _requests(spies, remote)
        url, index = _recorded(root, remote, known)
    return _Status(
        asked,
        result.exit_code,
        result.stderr.splitlines(),
        json.loads(result.stdout)["remote"],
        url,
        index,
    )


def _fresh_push(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    remote: _Remote,
    *,
    indexed: Iterable[str],
) -> list[str]:
    """The stdout lines of `pivot push data.txt` in a fresh project whose cache holds data.txt's
    object and whose index lists ``indexed``, on the remote as it is."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _one_object(root, remote, cached=[_DATA], indexed=indexed)
        result = runner.invoke(cli.cli, ["push", "data.txt"])
    return result.stdout.splitlines()


def test_status_counts_an_indexed_listed_object_on_the_remote(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """The index lists data.txt's object and the listing holds it: status counts nothing to
    push, from one whole listing, and the entry stays. A push of a fresh project sends nothing.

    Kept: fails under M-IDX, where ``compare_status`` takes ``common = indexed`` and lists
    nothing. Fails under M-S1, where ``compare_status`` removes every indexed entry."""
    _hold(remote, [_DATA], tmp_path / "sources")

    status = _status_of_one_object(runner, tmp_path, mocker, remote, indexed=[_HASH], known=[_HASH])
    pushed = _fresh_push(runner, tmp_path, remote, indexed=[_HASH])

    assert status == _Status(_STATUS_LISTING, 0, [], _report(remote, 0), _ITS_URL, {_HASH})
    assert pushed == [_pushed(0, 1, 0)], "a push sends the push_count objects"


def test_status_counts_an_indexed_object_the_listing_lacks(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """The index lists data.txt's object, which the listing lacks, and two objects the cache
    lacks: one the listing holds, one it lacks. Status counts data.txt's object to push, from
    one whole listing; the index then lists the listed object alone. A push of a fresh project
    sends the one object.

    Red: the old rule counted an indexed object on the remote whatever the listing said, and
    left each entry the listing lacks in the index."""
    _hold(remote, [_KEPT], tmp_path / "sources")
    indexed = [_HASH, _KEPT_HASH, _GONE_HASH]

    status = _status_of_one_object(runner, tmp_path, mocker, remote, indexed=indexed, known=indexed)
    pushed = _fresh_push(runner, tmp_path, remote, indexed=indexed)

    assert status == _Status(_STATUS_LISTING, 0, [], _report(remote, 1), _ITS_URL, {_KEPT_HASH})
    assert pushed == [_pushed(1, 0, 0)], "a push sends the push_count objects"


def test_status_indexes_a_listed_object(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """The index does not list data.txt's object and the listing holds it: status counts
    nothing to push, from one whole listing, and indexes the object. A push of a fresh project
    sends nothing.

    Kept: fails under M-IDX, where ``compare_status`` takes ``common = indexed`` and lists
    nothing. Fails under M-S3, where ``compare_status`` adds nothing to the index."""
    _hold(remote, [_DATA], tmp_path / "sources")

    status = _status_of_one_object(runner, tmp_path, mocker, remote, indexed=[], known=[_HASH])
    pushed = _fresh_push(runner, tmp_path, remote, indexed=[])

    assert status == _Status(_STATUS_LISTING, 0, [], _report(remote, 0), _ITS_URL, {_HASH})
    assert pushed == [_pushed(0, 1, 0)], "a push sends the push_count objects"


def test_status_fails_with_the_remote_error_when_the_listing_fails(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """The index lists data.txt's object and the remote's listing fails: status fails with the
    remote's error and leaves the index as it was.

    Kept: fails under M-IDX, where ``compare_status`` takes ``common = indexed`` and lists
    nothing. Fails under M-S4, where ``compare_status`` removes the indexed entries before it
    lists."""
    backend = _backend(remote)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _one_object(root, remote, cached=[_DATA], indexed=[_HASH])
        # Patched before the spies: a spy cannot stand under an autospec patch
        failing = mocker.patch.object(
            backend.cls,
            backend.list_names,
            autospec=True,
            side_effect=exceptions.RemoteConnectionError(_CAUSE),
        )
        spies = _Spies(
            mocker.spy(backend.cls, "bulk_exists"),
            mocker.spy(backend.cls, backend.exists_one),
            failing,
        )
        result = runner.invoke(cli.cli, ["status", "--remote", "--json"])
        asked = _requests(spies, remote)
        url, index = _recorded(root, remote, [_HASH])

    assert asked == _STATUS_LISTING, "status asks for the whole listing"
    assert (result.exit_code, result.stderr.splitlines(), url, index) == (
        1,
        [f"Error: Remote error: {_CAUSE}"],
        _ITS_URL,
        {_HASH},
    )


def test_status_counts_an_unindexed_unlisted_object_to_push(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """The index does not list data.txt's object and the listing lacks it: status counts it to
    push, from one whole listing, and indexes nothing. A push of a fresh project sends it.

    Kept: fails under M-IDX, where ``compare_status`` takes ``common = indexed`` and lists
    nothing."""
    status = _status_of_one_object(runner, tmp_path, mocker, remote, indexed=[], known=[_HASH])
    pushed = _fresh_push(runner, tmp_path, remote, indexed=[])

    assert status == _Status(_STATUS_LISTING, 0, [], _report(remote, 1), _ITS_URL, set())
    assert pushed == [_pushed(1, 0, 0)], "a push sends the push_count objects"
