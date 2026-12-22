"""The `dist:` keys of a stage's code manifest (`fingerprint.add_distribution_keys`): which
installed distributions own the modules a stage reaches, the key of each keyed one the stage
needs, and the refusals of what Pivot cannot read of them.

What is read, and when. A stage that reaches a module by name first asks whether any
distribution on the worker's path can give a key or a refusal (`needs_origins`): each entry of
the path is scanned for metadata directories, in name order, and each one's `direct_url.json`
is read to tell how it was installed (`classify`). Only where one is keyed or unclassified are
every distribution's requirements read (its METADATA, PKG-INFO, or an `.egg-info`'s
`requires.txt`), and then the RECORD of each candidate: each keyed or unclassified install and
each that depends on one. A reached module's owners come from those RECORDs, resolved, and a
keyed owner's listed files are hashed, with those of each keyed distribution it depends on. A
file that no RECORD lists beside a distribution with no RECORD has the directories it covers
walked (`_unlisted`). The editable check of a linked file (`editable_record_lists`) scans the path
and reads the RECORDs of one site directory's editable installs alone.

Every read goes through the stage's workspace state, the disk or a prediction's stores, and its
answer is kept (`installed_distribution_io.Stores`): for the process where it read nothing at or
below the project root; on the disk until a write of the run reaches a path it read; in a
prediction for the state of its view where one of its writes reaches it. An answer that depends
on the worker path or on pivot's directories (`installed_distribution_io.Lifetime.SCOPE`) goes
with a change of either, and every answer with a change of the root or `reset`. The scan keeps a
project's own metadata at the root (a setuptools `.egg-info`, which has no RECORD), which can
connect a reached install to a keyed dependency and never refuses the project's own files
(`_projects_own`).
"""

from __future__ import annotations

import csv
import dataclasses
import enum
import functools
import json
import os
import pathlib
import posixpath
import re
import stat
import sys
import urllib.parse
from typing import TYPE_CHECKING, NamedTuple, cast

import xxhash

from pivot import depth_bound, distribution_names, installed_distribution_io, project

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from pivot import import_origin
    from pivot.storage import lock

# The names of the directories that installers put distributions in: a path with one of them as a
# name lies in a site-packages directory (`in_site_packages`).
_SITE_PACKAGE_PATHS = ("site-packages", "dist-packages")

# The interpreter's prefixes, `sys.prefix` and `sys.base_prefix`, each resolved (one of them when
# they are the same, outside a venv), read once at import, so that a resolved path compares with
# them where the interpreter is installed through symbolic links (Homebrew's): the standard
# library lies under them, and in a venv every installed file, also one outside site-packages, as
# pip's checkout of a `pip install -e git+...` package in `<venv>/src`. `Path.resolve` raises no
# `OSError` for these absolute paths: not strict, `os.path.realpath` passes over a name it cannot
# read.
INTERPRETER_PREFIXES = tuple(
    dict.fromkeys(pathlib.Path(prefix).resolve() for prefix in (sys.prefix, sys.base_prefix))
)


def in_site_packages(path: pathlib.PurePath) -> bool:
    """Whether the resolved path `path` lies in a site-packages directory: one of its names is in
    `_SITE_PACKAGE_PATHS`."""
    return _names_site_packages(os.fspath(path))


def in_library_location(path: pathlib.PurePath) -> bool:
    """Whether the resolved path `path` lies in a library location: in a site-packages directory
    (`in_site_packages`), or under one of `INTERPRETER_PREFIXES`."""
    return library_location(os.fspath(path))


def library_location(path: str) -> bool:
    """`in_library_location` of `path` given as text: the text of a `pathlib.PurePath`, or an
    absolute path whose directory is normalised and whose last name is any, of which a `.` or an
    empty one names that directory, as `pathlib` reads it (a file of a chain of links,
    `installed_distribution_io.Reads.link_chain`). The text decides, with no path built, which
    costs many times as much: a worker classifies each loaded module's file."""
    return _names_site_packages(path) or any(
        lies_in(path, os.fspath(prefix)) for prefix in INTERPRETER_PREFIXES
    )


def lies_in(path: str, directory: str) -> bool:
    """`pathlib.PurePosixPath(path).is_relative_to(directory)` of `path` as `library_location`
    takes it and the normalised absolute path `directory`: `path` is `directory` or lies below
    it. Only `/` is below `/`, as `pathlib` reads the anchor `//` of a path as its own."""
    if directory == "/":
        return path.startswith("/") and not path.startswith("//")
    return path == directory or path.startswith(directory + "/")


def _names_site_packages(path: str) -> bool:
    return "-packages" in path and any(name in _SITE_PACKAGE_PATHS for name in path.split("/"))


# The prefix of every key this module makes.
_KEY_PREFIX = "dist:"


# The name a distribution's own `entry_points.txt` is hashed under: without the name of its
# `.dist-info` directory, which carries the version.
_OWN_ENTRY_POINTS = ".dist-info/entry_points.txt"


# The empty line that ends a metadata file's headers.
_END_OF_HEADERS = re.compile(r"\r?\n\r?\n")

# A line end in a metadata file's headers, as `email` reads one: CR LF, CR or LF, not each
# character `str.splitlines` breaks at (`\x0b`, `\x0c`, `\x1c`, ...).
_LINE_END = re.compile(r"\r\n|\r|\n")

# A header line: its name, of the characters `email` allows in one (printable ASCII but the
# colon), and its value after the colon and any spaces and tabs.
_HEADER = re.compile(r"([\x21-\x39\x3b-\x7e]+):[ \t]*(.*)")


class InstallForm(enum.Enum):
    """How a distribution was installed, read from its `direct_url.json` (PEP 610). Each value
    completes the phrase "installed ..." in a message."""

    VCS = "from version control (vcs_info)"
    LOCAL_DIRECTORY = "from a local directory (dir_info)"
    LOCAL_ARCHIVE = "from a local archive (archive_info with a file: URL)"
    INDEX = "with no direct_url.json, as from a package index"
    EDITABLE = "editable (dir_info with editable true)"
    REMOTE_ARCHIVE = "from a remote archive (archive_info with a URL that is not file:)"
    UNCLASSIFIED = "in a form Pivot cannot classify"


# The forms whose distributions get a key.
_KEYED_FORMS = frozenset({InstallForm.VCS, InstallForm.LOCAL_DIRECTORY, InstallForm.LOCAL_ARCHIVE})
_NO_KEYED_INDEX_DISTRIBUTIONS = frozenset[str]()

# The `direct_url.json` fields that name a form; PEP 610 requires exactly one.
_FORM_FIELDS = ("vcs_info", "dir_info", "archive_info")


class Classification(NamedTuple):
    """A distribution's install form, and why it is `UNCLASSIFIED` (empty for every other form)."""

    form: InstallForm
    reason: str


class Requirements(NamedTuple):
    """The PEP 503 names a distribution's requirements name, and why they cannot be read (empty
    when they were read)."""

    names: frozenset[str]
    problem: str


class Record(NamedTuple):
    """The paths a distribution's RECORD lists, or None and why it has none."""

    paths: tuple[str, ...] | None
    problem: str


class Decision(NamedTuple):
    """What a distribution the closure meets gives a stage: a key or not, and a refusal message
    (empty when nothing is refused)."""

    keyed: bool
    refusal: str


class DistributionKeys(NamedTuple):
    """The `dist:` keys of one stage, and the messages of its refusals."""

    keys: dict[str, str]
    refusals: list[str]


class ReachedModule(NamedTuple):
    """A module a stage reaches by name: where it comes from (`origin`, as `import_origin` gives
    it: a file's path resolved), and the places its file lies in (`places`,
    `fingerprint.reached_module_of` of its spec's origin or `__file__`), which a `("file", ...)`
    origin requires, none when it has no file. The first place is the file Pivot judged the
    module's file by (the first of `fingerprint._places`): the file as the import located it, made
    absolute, its directory resolved and its last name kept, or, where that is outside every
    library path and a link, the first file of its chain of links that is a library path
    (`installed_distribution_io.Reads.links`), in a venv whose files are copies as in one uv
    links into its cache. Every later file of that chain, library path or not, follows it
    (`A/site-packages/m.py`, a link made by hand to `B/site-packages/m.py`, lies in both). In a
    venv whose installer links each file into its cache from a real directory (uv's
    `--link-mode symlink`), the resolved path lies in the cache, and only the places name the
    site directories and the directory the import searched."""

    origin: import_origin.Origin | None
    places: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Installed:
    """A distribution's metadata directory on the worker's path, found as `importlib.metadata`
    finds it."""

    dist_info: str  # its `.dist-info` or `.egg-info` directory, in the resolved `site_dir`
    site_dir: str  # the directory that holds it, resolved
    name: str  # its PEP 503 name, read from the directory's name as `importlib.metadata` reads it
    classification: Classification


def _is_keyed(installed: Installed, keyed_index_distributions: frozenset[str]) -> bool:
    """Whether this install form and the project's keyed names require hashing installed files."""
    form = installed.classification.form
    return form in _KEYED_FORMS or (
        form is InstallForm.INDEX and installed.name in keyed_index_distributions
    )


def classify(direct_url: bytes | OSError | None) -> Classification:
    """The install form a `direct_url.json` gives (PEP 610): its bytes, None when the
    distribution has none, or the error that reading it raised.

    `vcs_info`, `dir_info` whose `editable` is not `true`, and `archive_info` whose `url` has the
    scheme `file` are keyed forms. No `direct_url.json` (an index or a `--find-links` install)
    is keyed only when the project lists the name in `core.keyed_index_distributions`.
    `dir_info` with `editable` true and `archive_info` with another scheme get no key. A file
    that cannot be read, is not JSON, is nested deeper than the JSON parser recurses, is not a
    JSON object, or names none or more than one of the three forms is unclassified: a stage
    that reaches it is refused (`decide`)."""
    if direct_url is None:
        return Classification(InstallForm.INDEX, "")
    if isinstance(direct_url, OSError):
        return _unclassified(f"its direct_url.json cannot be read ({direct_url})")
    try:
        data: object = json.loads(direct_url)
    except ValueError as exc:  # also a UnicodeDecodeError
        return _unclassified(f"its direct_url.json is not JSON ({exc})")
    except RecursionError as exc:  # `[[[...`, nested deeper than the parser's recursion limit
        depth_bound.reached()
        return _unclassified(f"its direct_url.json is nested too deeply to parse ({exc})")
    if not isinstance(data, dict):
        return _unclassified("its direct_url.json is not a JSON object")
    fields = cast("dict[str, object]", data)
    forms = [field for field in _FORM_FIELDS if field in fields]
    if len(forms) != 1:
        return _unclassified(
            f"its direct_url.json names {len(forms)} of vcs_info, dir_info and archive_info, "
            + "where PEP 610 requires exactly one"
        )
    if forms[0] == "vcs_info":
        return Classification(InstallForm.VCS, "")
    if forms[0] == "dir_info":
        info = fields["dir_info"]
        if not isinstance(info, dict):
            return _unclassified("its direct_url.json's dir_info is not a JSON object")
        # PEP 610: an absent `editable` means false.
        editable = cast("dict[str, object]", info).get("editable")
        form = InstallForm.EDITABLE if editable is True else InstallForm.LOCAL_DIRECTORY
        return Classification(form, "")
    url = fields.get("url")  # PEP 610 requires it; absent, the archive's place is unknown
    if not isinstance(url, str):
        return _unclassified("its direct_url.json has archive_info and no url")
    try:
        scheme = urllib.parse.urlsplit(url).scheme
    except ValueError as exc:
        return _unclassified(f"its direct_url.json's url cannot be parsed ({exc})")
    form = InstallForm.LOCAL_ARCHIVE if scheme.lower() == "file" else InstallForm.REMOTE_ARCHIVE
    return Classification(form, "")


def _unclassified(reason: str) -> Classification:
    return Classification(InstallForm.UNCLASSIFIED, reason)


def requirement_names(metadata: bytes | OSError | None) -> Requirements:
    """The PEP 503 names that a metadata file's `Requires-Dist` headers start with: its bytes,
    None when the distribution has none, or the error that reading it raised.

    Only the headers are read, up to the first empty line, as `importlib.metadata` reads them with
    `email`'s parser, read here by hand since importing `email.parser` and `email.policy` adds
    some 20 modules to the start of every worker, which imports this module: a line ends at CR LF,
    CR or LF; one that starts with a space or a tab continues the header before it; every other
    line is a header, `<name>:<value>`, its name of printable ASCII characters but the colon,
    compared without case. A continued header's value is its first line's followed by each
    continuation line, so a requirement's name is read from its first line, or from the next when
    the first holds none. Only each requirement's leading PEP 508 name is read: markers and extras
    are not evaluated, so a requirement behind a false marker or an extra is followed too. A file
    that cannot be read, is not UTF-8, has a line in its headers that is neither a header nor the
    continuation of one (a first line that starts with a space or a tab is not one), has no
    `Metadata-Version` header (not metadata), or has a `Requires-Dist` header that does not start
    with a name gives no names and a problem: Pivot cannot tell what the distribution depends on.
    So no names and no problem means the file has no `Requires-Dist` header."""
    if metadata is None:
        return Requirements(frozenset(), "has no METADATA file")
    if isinstance(metadata, OSError):
        return Requirements(frozenset(), f"has a METADATA file Pivot cannot read ({metadata})")
    try:
        text = metadata.decode("utf-8")
    except UnicodeDecodeError as exc:
        return Requirements(frozenset(), f"has a METADATA file that is not UTF-8 ({exc})")
    # Each header's name, in lower case, and the lines of its value.
    headers = list[tuple[str, list[str]]]()
    for line in _LINE_END.split(_END_OF_HEADERS.split(text, maxsplit=1)[0]):
        # An empty line ends the headers: one that starts the file, one that `_END_OF_HEADERS`
        # does not match because a lone CR makes it (between lone CRs, a CR LF then a lone CR, a
        # lone CR then a CR LF), or the one after the last line end of a file that is only headers.
        if not line:
            break
        if headers and line.startswith((" ", "\t")):
            headers[-1][1].append(line)
            continue
        header = _HEADER.fullmatch(line)
        if header is None:
            return Requirements(
                frozenset(),
                "has a METADATA file whose headers Pivot cannot read (a line that is neither a "
                + f"header nor the continuation of one: {line!r})",
            )
        headers.append((header[1].lower(), [header[2]]))
    if all(name != "metadata-version" for name, _ in headers):
        return Requirements(frozenset(), "has a METADATA file with no Metadata-Version header")
    return _leading_names(
        ("\n".join(lines) for name, lines in headers if name == "requires-dist"),
        "a Requires-Dist header",
    )


def requires_txt_names(requires: bytes | OSError | None) -> Requirements:
    """The PEP 503 names that the requirement lines of an `.egg-info` directory's `requires.txt`
    start with, which `importlib.metadata` reads when the directory's metadata has no
    `Requires-Dist` header: its bytes, None when the directory has none, or the error that
    reading it raised.

    Every line is a requirement but a blank one, a comment (`#`) and a section header (`[extra]`,
    `[:marker]`, `[extra:marker]`), as `importlib.metadata` reads the file; the lines under a
    section header are requirements too. As for `Requires-Dist`, only each requirement's leading
    PEP 508 name is read: no extra or marker is evaluated. No file gives no names and no problem:
    the distribution requires nothing. A file that cannot be read, is not UTF-8, or has a
    requirement line that does not start with a name gives no names and a problem."""
    if requires is None:
        return Requirements(frozenset(), "")
    if isinstance(requires, OSError):
        return Requirements(frozenset(), f"has a requires.txt file Pivot cannot read ({requires})")
    try:
        text = requires.decode("utf-8")
    except UnicodeDecodeError as exc:
        return Requirements(frozenset(), f"has a requires.txt file that is not UTF-8 ({exc})")
    requirements = list[str]()
    for line in text.splitlines():
        value = line.strip()
        if not value or value.startswith("#") or (value.startswith("[") and value.endswith("]")):
            continue
        requirements.append(value)
    return _leading_names(requirements, "a requires.txt line")


def _leading_names(requirements: Iterable[str], what: str) -> Requirements:
    """The PEP 503 names that `requirements` start with, each read as its leading PEP 508 name once
    stripped, or no names and a problem naming the first that starts with no name, as `what` (`a
    Requires-Dist header`, `a requires.txt line`)."""
    names = set[str]()
    for requirement in requirements:
        match = distribution_names.REQUIREMENT_NAME.match(requirement.strip())
        if match is None:
            return Requirements(
                frozenset(), f"has {what} that names no distribution ({requirement!r})"
            )
        names.add(distribution_names.normalize(match.group()))
    return Requirements(frozenset(names), "")


def record_paths(record: bytes | OSError | None) -> Record:
    """The paths a RECORD file lists, the first field of each CSV row, as
    `importlib.metadata.Distribution.files` reads them, but with every listed path, a missing
    file's too: its bytes, None when the distribution has none, or the error that reading it
    raised."""
    if record is None:
        return Record(None, "has no RECORD file")
    if isinstance(record, OSError):
        return Record(None, f"has a RECORD file Pivot cannot read ({record})")
    try:
        rows = list(csv.reader(record.decode("utf-8").splitlines()))
    except (UnicodeDecodeError, csv.Error) as exc:
        return Record(None, f"has a RECORD file Pivot cannot read ({exc})")
    return Record(tuple(row[0] for row in rows if row and row[0]), "")


def hashed_files(paths: Iterable[str], dist_info_name: str) -> list[tuple[str, str]]:
    """The files of a distribution whose RECORD lists `paths` that its key hashes, each as
    `(name in the hash, path in the site directory)`, in name order.

    Kept: each relative path that, normalised (`posixpath.normpath`), stays inside the directory
    that holds the `.dist-info` directory `dist_info_name`. Left out: every path in a
    `*.dist-info` directory but the distribution's own `entry_points.txt` (hashed under one name
    whatever the version in its directory's name), and every path with a `__pycache__` part,
    which the installer compiles (pip lists the bytecode it writes). A `.pyc` file outside
    `__pycache__` came from the wheel, the code of a sourceless module, and is kept. A path listed
    twice is hashed once."""
    own_entry_points = posixpath.join(dist_info_name, "entry_points.txt")
    kept = dict[str, str]()
    for path in paths:
        normal = _inside(path)
        if normal is None:
            continue
        parts = normal.split("/")
        if normal == own_entry_points:
            kept[_OWN_ENTRY_POINTS] = normal
        elif not (
            any(part.lower().endswith(".dist-info") for part in parts) or "__pycache__" in parts
        ):
            kept[normal] = normal
    return sorted(kept.items())


def _inside(path: str) -> str | None:
    """A RECORD path normalised (`posixpath.normpath`), when it stays inside the directory that
    holds the `.dist-info` directory; None for an absolute path, and for one that, normalised, is
    that directory or leaves it (a console script's `../../../bin/<name>`)."""
    if posixpath.isabs(path):
        return None
    normal = posixpath.normpath(path)
    return None if normal.split("/")[0] in (".", "..") else normal


def content_digest(files: Iterable[tuple[str, str | None]]) -> str:
    """The value one install gives its key: the xxh64 hex of the JSON array of each hashed file's
    `[name, xxh64 hex of its bytes]` in name order, null in place of the digest of a file that is
    missing or cannot be read. JSON keeps each name and digest apart from the next."""
    ordered = sorted(files, key=lambda file: file[0])
    return _json_digest(ordered)


def key_value(digests: Iterable[str]) -> str:
    """The value of a key from the `content_digest` of each reached install of its name: two
    installs of one name on the path, both reached, give one key."""
    return _json_digest(sorted(digests))


def _json_digest(value: object) -> str:
    """The xxh64 hex of `value` written as compact JSON."""
    return xxhash.xxh64(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def candidates(seeds: Iterable[str], requires: Mapping[str, Collection[str]]) -> frozenset[str]:
    """`seeds` and every distribution that requires one of them, directly or through others:
    `requires` maps each distribution to the distributions its requirements resolve to."""
    required_by = dict[str, list[str]]()
    for distribution, targets in requires.items():
        for target in targets:
            required_by.setdefault(target, []).append(distribution)
    found = set(seeds)
    queue = list(found)
    while queue:
        for requirer in required_by.get(queue.pop(), ()):
            if requirer not in found:
                found.add(requirer)
                queue.append(requirer)
    return frozenset(found)


def reach(
    start: Iterable[str], requires: Mapping[str, Collection[str]], stops: Collection[str]
) -> list[str]:
    """`start` and every distribution their requirements (`requires`) resolve to, transitively,
    each once (a cycle ends), in the order met; the requirements of a distribution in `stops`
    (pivot's own) are not followed."""
    met = dict.fromkeys(start)
    queue = list(met)
    while queue:
        distribution = queue.pop()
        if distribution in stops:
            continue
        for target in requires.get(distribution, ()):
            if target not in met:
                met[target] = None
                queue.append(target)
    return list(met)


def owners(
    origin: import_origin.Origin | None,
    places: tuple[str, ...],
    file_owners: Mapping[str, Collection[str]],
    directory_owners: Mapping[str, Collection[str]],
) -> set[str]:
    """The candidates a reached module maps to, by file, never by name: every candidate whose
    RECORD lists the file its origin covers, resolved, and every candidate with a file under one
    of the directories it covers (`_reached_paths`, with `places` the places its file lies in,
    which a `("file", ...)` origin requires, the file Pivot judged it by first, or none).
    `file_owners` maps each resolved file a candidate's RECORD lists to those candidates, and
    `directory_owners` each directory above such a file, or above a path the RECORD lists, as it
    names it (`_build_index`)."""
    files, directories = _reached_paths(origin, places)
    found = set[str]()
    for _, file in files:
        found.update(file_owners.get(file, ()))
    for directory in directories:
        found.update(directory_owners.get(directory, ()))
    return found


def _reached_paths(
    origin: import_origin.Origin | None, places: tuple[str, ...]
) -> tuple[list[tuple[tuple[str, ...], str]], list[str]]:
    """The files and the directories a reached module covers. A `("file", path)` origin covers
    its file, as the pair of `places`, the places it lies in (`ReachedModule`), which such an
    origin requires (an `AssertionError` when there are none), and `path`, resolved. For a
    package's `__init__` file it also covers the package's directory, the directory of the first
    place, the file Pivot judged it by, as the import searched it, or as the chain of links Pivot
    followed reached it (the walk records only the top name of `import a.b`). Where an installer
    links each file into its cache from a real directory of a site directory (uv's symlink link
    mode), `path` and the directory above it lie in the cache, while the first place and its
    directory lie in the site directory, where each distribution with a file in the package lists
    its own (`_listed_directories`), as where the files are copies. A `("namespace",
    *directories)` origin covers its directories, which `import_origin` resolves. Any other
    origin (built-in, frozen, no file, unknown, None) covers nothing."""
    match origin:
        case ("file", path):
            assert places, (
                f"a file origin ({path}) comes with the places of its file (reached_module_of), "
                + "but has none"
            )
            directories = [os.path.dirname(places[0])] if _is_package_init(places[0]) else []
            return [(places, path)], directories
        case ("namespace", *directories):
            return [], directories
        case _:
            return [], []


def decide(
    installed: Installed,
    record: Record,
    requirements: Requirements,
    *,
    pivot_own: bool,
    owner: bool,
    keyed_index_distributions: frozenset[str] = _NO_KEYED_INDEX_DISTRIBUTIONS,
) -> Decision:
    """What a distribution the closure meets gives the stage: a reached owner of a module
    (`owner`), or one that a met distribution requires.

    In this order: pivot's own distribution (`pivot_own`) gives nothing. An unclassified one is
    refused, since Pivot cannot tell whether to hash its files. A keyed install (`_is_keyed`)
    with no RECORD is refused, since Pivot cannot tell its files. One whose requirements cannot
    be read is refused, since Pivot cannot tell what it depends on. A keyed install with a
    RECORD gets a key, refused or not."""
    if pivot_own:
        return Decision(keyed=False, refusal="")
    form = installed.classification.form
    keyed_install = _is_keyed(installed, keyed_index_distributions)
    keyed = keyed_install and record.paths is not None
    if form is InstallForm.UNCLASSIFIED:
        reason = f"is installed {form.value}: {installed.classification.reason}"
    elif keyed_install and record.paths is None:
        form_text = form.value
        if form is InstallForm.INDEX:
            form_text += ", under a name core.keyed_index_distributions lists,"
        reason = f"is installed {form_text} and {record.problem}, so Pivot cannot read its files"
    elif requirements.problem:
        reason = f"{requirements.problem}, so Pivot cannot tell what it depends on"
    else:
        return Decision(keyed=keyed, refusal="")
    how = "this stage reaches" if owner else "a distribution this stage reaches depends on"
    return Decision(
        keyed=keyed,
        refusal=f"Distribution '{installed.name}' ({installed.dist_info}), which {how}, {reason}. "
        + "Pivot cannot fingerprint the installed code the stage runs, so the stage could skip "
        + f"a run after that code changes. Fix: reinstall '{installed.name}'.",
    )


def _unlisted_refusal(module: str, file: str, installed: Installed, record: Record) -> str:
    """The refusal for a reached module whose `file` lies in the site directory of a candidate
    with no RECORD (`installed`, `record`) while no RECORD in that directory, nor in another one
    the file lies in, at a place or resolved (`_find_unlisted`), lists the file: Pivot
    cannot tell whether the module is that distribution's."""
    return (
        f"Module '{module}' ({file}) lies in {installed.site_dir}, where distribution "
        + f"'{installed.name}' ({installed.dist_info}), installed "
        + f"{installed.classification.form.value}, {record.problem}, and no RECORD file there "
        + "lists that file. Pivot cannot tell whether the stage runs that distribution's code, "
        + f"so the stage could skip a run after it changes. Fix: reinstall '{installed.name}'."
    )


def needs_origins(
    path: Sequence[str],
    pivot_dirs: Collection[str],
    *,
    foresee: lock.ForeseenStores | None,
    keyed_index_distributions: frozenset[str] = _NO_KEYED_INDEX_DISTRIBUTIONS,
) -> bool:
    """Whether the worker path holds an install that can give a key or refusal for these names."""
    reads = _reads_on(path, pivot_dirs, foresee)
    return _index(keyed_index_distributions, reads=reads) is not None


def distribution_keys(
    modules: Mapping[str, ReachedModule],
    path: Sequence[str],
    pivot_dirs: Collection[str],
    *,
    foresee: lock.ForeseenStores | None,
    keyed_index_distributions: frozenset[str] = _NO_KEYED_INDEX_DISTRIBUTIONS,
) -> DistributionKeys:
    """The `dist:` keys of a stage that reaches `modules` (each name's origin and the places its
    file lies in, `ReachedModule`), with `path` as the worker's `sys.path` and `pivot_dirs` as
    pivot's own resolved package directories, and the messages of the stage's refusals.

    No module, no read. Each read is kept as the module docstring says: for the process outside
    the project root, else until a write reaches what it read."""
    if not modules:
        return DistributionKeys({}, [])
    reads = _reads_on(path, pivot_dirs, foresee)
    return _keys_for(modules, keyed_index_distributions, reads=reads)


def install_key_values(
    name: str,
    path: Sequence[str],
    pivot_dirs: Collection[str],
    *,
    foresee: lock.ForeseenStores | None,
    keyed_index_distributions: frozenset[str] = _NO_KEYED_INDEX_DISTRIBUTIONS,
) -> list[str | None]:
    """For each install of the distribution whose PEP 503 name is `name` that lies in a library
    location on `path` (`in_library_location`), in the order `path` finds them (its entries in
    order, each one's installs in name order): the value of its `dist:<name>` key when a stage
    reaches that install alone, which covers every install of that name in its directory, or
    None when Pivot gives none of them a key, as `decide` rules: pivot's own distribution (one
    that owns a directory in `pivot_dirs`, pivot's own resolved package directories), a form it
    does not key, or no RECORD it can read. Read through `foresee` at each call, with no answer
    kept and no project read."""
    name = distribution_names.normalize(name)
    reads = installed_distribution_io.Stores().reads(
        _absolute_path(path), frozenset(pivot_dirs), None, foresee
    )
    installed = _scan(reads=reads).installed
    digests = {
        entry.dist_info: _own_digest(entry, keyed_index_distributions, reads=reads)
        for entry in installed
        if entry.name == name
    }
    values = list[str | None]()
    for entry in installed:
        if entry.name != name or not in_library_location(pathlib.PurePath(entry.site_dir)):
            continue
        found = [
            digest
            for member in installed
            if member.name == name
            and member.site_dir == entry.site_dir
            and (digest := digests[member.dist_info]) is not None
        ]
        values.append(key_value(found) if found else None)
    return values


def _own_digest(
    installed: Installed,
    keyed_index_distributions: frozenset[str],
    *,
    reads: installed_distribution_io.Reads,
) -> str | None:
    """The `content_digest` of one install that `decide` keys, or None for one it gives no key."""
    paths = (
        _read_record(installed, reads=reads).paths
        if _is_keyed(installed, keyed_index_distributions)
        else None
    )
    if paths is None:
        return None
    files = list(_resolved(installed, paths, reads=reads))
    if not reads.pivot_dirs.isdisjoint(_owned_directories(installed.site_dir, paths, files)):
        return None
    return _install_digest(installed, paths, reads=reads)


def editable_record_lists(file: str, *, reads: installed_distribution_io.Reads) -> bool:
    """Whether the RECORD of an editable distribution (`InstallForm.EDITABLE`) in the site
    directory of `file`, an absolute path whose directory is resolved and whose last name is not,
    lists it, on the worker path that `reads` carry. Its site directory is the deepest entry of
    the path that the scan listed and that holds it (`_site_dir`); a RECORD lists it with a row
    whose path, normalised, is `file`'s path relative to that directory. No RECORD path is
    resolved: in a venv uv links into its cache, every listed file is a link. False for a file
    that no entry of the path holds, for one that only the RECORD of a distribution of another
    form lists, and for one whose editable distribution has no RECORD Pivot can read. Scans the
    path as `distribution_keys` does, and reads the RECORD of each editable distribution of the
    file's site directory, and no other RECORD; it reads no requirement and builds no index of
    the candidates, which a worker never needs."""
    site_dir = _site_dir(file, reads=reads)
    if site_dir is None:
        return False
    return os.path.relpath(file, site_dir) in _editable_listing(site_dir, reads=reads)


# The answers of every read of the installed distributions, for one worker path, set of pivot's
# directories and project root at a time, but for those whose lifetime outlives a change of
# scope (`installed_distribution_io.Stores`).
_STORES = installed_distribution_io.Stores()


# The scope worked out from one `sys.path` (`sys_path_scope`): a copy of that `sys.path`, and the
# scope; None after `reset`.
_sys_path_scope: tuple[list[object], Scope] | None = None


def reset() -> None:
    """Forget what was read of the installed distributions, and the scope kept for `sys.path`
    (`sys_path_scope`), so the next stage reads them again."""
    global _sys_path_scope
    _sys_path_scope = None
    _STORES.forget()


class Scope(NamedTuple):
    """The worker path, made absolute, and pivot's own resolved package directories as a set:
    what the answers of this module depend on beside the reads (`scope`)."""

    path: tuple[str, ...]
    pivot_dirs: frozenset[str]


def scope(path: Sequence[str], pivot_dirs: Collection[str]) -> Scope:
    """The scope of the worker path `path` and pivot's directories `pivot_dirs`: each relative
    entry of the path joined to the working directory a new worker inherits."""
    return Scope(_absolute_path(path), frozenset(pivot_dirs))


def sys_path_scope(pivot_dirs: Callable[[], Collection[str]]) -> Scope | None:
    """The scope of the worker path of this process's `sys.path` and pivot's directories
    `pivot_dirs()`, worked out from one copy of `sys.path` and kept for it until `sys.path`
    changes or `reset`: a worker classifies each loaded module's file, and `sys.path` seldom
    changes between two. None where an entry is empty or relative, whose worker path depends on
    the directory a worker starts in or the working directory (`loaded_source.worker_path`)."""
    global _sys_path_scope
    kept = _sys_path_scope
    if kept is not None and kept[0] == sys.path:
        return kept[1]
    entries = list[object](sys.path)
    # `loaded_source.worker_path` of these entries, none of which is empty: each `str` one.
    path = tuple(entry for entry in entries if isinstance(entry, str))
    if not all(os.path.isabs(entry) for entry in path):
        return None
    found = Scope(path, frozenset(pivot_dirs()))
    _sys_path_scope = (entries, found)
    return found


def workspace_reads(
    found: Scope, *, foresee: lock.ForeseenStores | None
) -> installed_distribution_io.Reads:
    """The reads of the workspace state `foresee` (None: the disk) in the scope `found`, whose
    answers every function of this module keeps (`installed_distribution_io.Stores`)."""
    return _STORES.reads(found.path, found.pivot_dirs, project.project_root_if_any(), foresee)


def kept_outside(key: tuple[object, ...], found: Scope) -> tuple[bool, object]:
    """Whether the answer for `key` in the scope `found`, which read nothing at or below the
    project root, is kept, and that answer, with no reads built
    (`installed_distribution_io.Stores.kept_outside`)."""
    return _STORES.kept_outside(found.path, found.pivot_dirs, project.project_root_if_any(), key)


def _reads_on(
    path: Sequence[str], pivot_dirs: Collection[str], foresee: lock.ForeseenStores | None
) -> installed_distribution_io.Reads:
    """`workspace_reads` in the scope of `path` and `pivot_dirs` (`scope`)."""
    return workspace_reads(scope(path, pivot_dirs), foresee=foresee)


def _absolute_path(path: Sequence[str]) -> tuple[str, ...]:
    """Path entries against the working directory a new worker inherits."""
    if all(os.path.isabs(entry) for entry in path):
        return tuple(path)
    try:
        cwd = os.getcwd()
    except OSError:
        return tuple(path)
    return tuple(entry if os.path.isabs(entry) else os.path.join(cwd, entry) for entry in path)


@dataclasses.dataclass(frozen=True)
class _Index:
    """The candidates of the distributions on one worker path and what decides their keys."""

    installed: Mapping[str, Installed]  # every distribution, by `dist_info`
    requirements: Mapping[str, Requirements]  # every distribution's
    requires: Mapping[str, frozenset[str]]  # each candidate's requirements, resolved to candidates
    pivot_own: frozenset[str]  # the candidates with a RECORD file in one of pivot's directories
    file_owners: Mapping[str, frozenset[str]]
    directory_owners: Mapping[str, frozenset[str]]
    # Each site directory's candidates with no RECORD, which own no file, that are no project's
    # own metadata (`_projects_own`): the refusal of a file that no RECORD lists (`_unlisted`)
    # looks at these.
    recordless: Mapping[str, tuple[str, ...]]
    # Each candidate's installs of its name in its own path entry, itself among them, in name
    # order: a stage that reaches one reaches each, so a change to any changes the key.
    siblings: Mapping[str, tuple[str, ...]]


class _Scan(NamedTuple):
    """What a scan of the worker's path found."""

    installed: tuple[Installed, ...]  # every distribution, in the order found
    site_dirs: frozenset[str]  # each entry of the path that could be listed, resolved


def _installed(*, reads: installed_distribution_io.Reads) -> _Scan:
    """The scan of the worker path (`_scan`)."""
    return reads.held(
        ("installed",),
        functools.partial(_scan, reads=reads),
        installed_distribution_io.Lifetime.SCOPE,
    )


def _index(
    keyed_index_distributions: frozenset[str], *, reads: installed_distribution_io.Reads
) -> _Index | None:
    """The index of the candidates (`_build_index`), built when first asked for, by
    `needs_origins` or `distribution_keys`: None when no distribution on the path can give a key
    or refusal, and then no requirement is read."""
    return reads.held(
        ("index", keyed_index_distributions),
        functools.partial(_build_index, keyed_index_distributions, reads=reads),
        installed_distribution_io.Lifetime.SCOPE,
    )


def _keys_for(
    modules: Mapping[str, ReachedModule],
    keyed_index_distributions: frozenset[str],
    *,
    reads: installed_distribution_io.Reads,
) -> DistributionKeys:
    index = _index(keyed_index_distributions, reads=reads)
    if index is None:
        return DistributionKeys({}, [])
    refusals = set[str]()
    reached = dict[str, None]()
    for name in sorted(modules):
        module = modules[name]
        found = owners(module.origin, module.places, index.file_owners, index.directory_owners)
        for distribution in sorted(found):
            reached.update(dict.fromkeys(index.siblings[distribution]))
        if index.recordless:
            refusals.update(_unlisted(name, module, keyed_index_distributions, index, reads=reads))
    digests = dict[str, list[str]]()
    for distribution in reach(reached, index.requires, index.pivot_own):
        installed = index.installed[distribution]
        decision = decide(
            installed,
            _record(installed, reads=reads),
            index.requirements[distribution],
            pivot_own=distribution in index.pivot_own,
            owner=distribution in reached,
            keyed_index_distributions=keyed_index_distributions,
        )
        if decision.refusal:
            refusals.add(decision.refusal)
        if decision.keyed:
            digests.setdefault(installed.name, []).append(_digest(installed, reads=reads))
    keys = {f"{_KEY_PREFIX}{name}": key_value(digests[name]) for name in sorted(digests)}
    return DistributionKeys(keys, sorted(refusals))


def _digest(installed: Installed, *, reads: installed_distribution_io.Reads) -> str:
    """The `content_digest` of a keyed distribution's files (`_install_digest`)."""
    return reads.held(
        ("install digest", installed.dist_info),
        functools.partial(_keyed_digest, installed, reads=reads),
        installed_distribution_io.Lifetime.FILES,
    )


def _keyed_digest(installed: Installed, *, reads: installed_distribution_io.Reads) -> str:
    paths = _record(installed, reads=reads).paths
    assert paths is not None, "decide keys only a distribution with a RECORD"
    return _install_digest(installed, paths, reads=reads)


def _unlisted(
    name: str,
    module: ReachedModule,
    keyed_index_distributions: frozenset[str],
    index: _Index,
    *,
    reads: installed_distribution_io.Reads,
) -> tuple[str, ...]:
    """The refusals for reached module `name` with a file that no RECORD in its site directories
    lists, where one of them holds a candidate with no RECORD (`_Index.recordless`), which owns
    no file, so Pivot cannot tell whether the module is that candidate's: one for each such
    candidate, naming the first such file of that directory. Found once for each module.

    The files are those the module covers (`_reached_paths`, with `ReachedModule.places`): the
    module's own file, and, since such a candidate may hold a submodule, the files under the
    directory of a package's `__init__` file or of a namespace package but those under a
    `__pycache__` directory (`_files_under`). A file's site directories are the deepest entry of
    the path that the scan listed and that holds a place the file lies in, and the deepest that
    holds its resolved path (`_site_dir`), and a RECORD of any of them lists the file when one of
    its paths resolves to the file's resolved path (`_find_unlisted`). The places of the
    module's own file are `ReachedModule.places`: where Pivot judged it, then every later file
    of its chain of links. Those of a walked file are where the walk listed it and, for a
    symbolic link, every later file of its chain (`installed_distribution_io.Reads.links`). In a
    venv whose installer links each file into its cache, where that cache lies outside every
    entry of the path, no entry holds the resolved path, which lies in the cache, as a resolved
    RECORD path does, and where the cache lies inside an entry (under a project root on the
    path), that entry holds the resolved path too. A file linked into another entry of the path
    lies in both, also where the file it links to is itself a link into uv's cache. A directory
    is walked only for the site directories with such a candidate that can hold a file under it
    other than through a symbolic link (the deepest entry of the path above the directory, and
    each entry at or under it), and only until each of them has its file. The walk enters no
    directory that is a symbolic link, so a file under such a link is not checked, and a file
    under the directory that is a symbolic link into any other entry with such a candidate is
    not checked there."""
    return reads.held(
        ("unlisted", keyed_index_distributions, name, module),
        functools.partial(_unlisted_refusals, name, module, index, reads=reads),
        installed_distribution_io.Lifetime.SCOPE,
    )


def _unlisted_refusals(
    name: str, module: ReachedModule, index: _Index, *, reads: installed_distribution_io.Reads
) -> tuple[str, ...]:
    files, directories = _reached_paths(module.origin, module.places)
    first = dict[str, str]()  # site directory -> its first file that no RECORD lists
    _find_unlisted(files, set(index.recordless), first, reads=reads)
    for directory in directories:
        above = _site_dir(directory, reads=reads)
        pending = {
            site_dir
            for site_dir in index.recordless
            if site_dir not in first
            and (site_dir in (above, directory) or directory in _ancestors(site_dir))
        }
        if pending:
            _find_unlisted(
                (
                    (_walked_places(where, resolved, reads=reads), resolved)
                    for where, resolved in _files_under(directory, reads=reads)
                ),
                pending,
                first,
                reads=reads,
            )
    return tuple(
        _unlisted_refusal(
            name,
            file,
            index.installed[distribution],
            _record(index.installed[distribution], reads=reads),
        )
        for site_dir, file in first.items()
        for distribution in index.recordless[site_dir]
    )


def _find_unlisted(
    files: Iterable[tuple[tuple[str, ...], str]],
    pending: set[str],
    first: dict[str, str],
    *,
    reads: installed_distribution_io.Reads,
) -> None:
    """Put in `first`, for each site directory of `pending`, the first of `files` (each the pair
    of the places it lies in, paths whose directory is resolved: where Pivot judged it or the
    walk listed it, then every later file of its chain of links; and its resolved path) that
    lies in it, at a place or resolved (`_site_dir`), while no RECORD of a site directory the
    file lies in, pending or not, lists it resolved (`_listed_in`), named as it lies there (at
    its first place there, when several lie there), and take that directory out of `pending`;
    once `pending` is empty, read no more of `files`."""
    for places, resolved in files:
        lies_in = dict[str, str]()  # site directory -> the file's path that lies in it
        # The resolved path first, then the places from the last to the first, which wins in a
        # site directory two of them lie in: the refusal names the file where Pivot judged it or
        # the walk listed it, else the first file of its chain that lies there.
        for place in (resolved, *reversed(places)):
            site_dir = _site_dir(place, reads=reads)
            if site_dir is not None:
                lies_in[site_dir] = place
        unlisted = [site_dir for site_dir in lies_in if site_dir in pending]
        if not unlisted or any(
            resolved in _listed_in(site_dir, reads=reads) for site_dir in lies_in
        ):
            continue
        for site_dir in unlisted:
            first[site_dir] = lies_in[site_dir]
            pending.remove(site_dir)
        if not pending:
            return


def _site_dir(file: str, *, reads: installed_distribution_io.Reads) -> str | None:
    """The deepest entry of the path that the scan listed and that holds `file`, a path whose
    directory is resolved, or None when none holds it: the entry an import of the file's module
    searches."""
    site_dirs = _installed(reads=reads).site_dirs
    return next((up for up in _ancestors(file) if up in site_dirs), None)


def _listed_in(site_dir: str, *, reads: installed_distribution_io.Reads) -> frozenset[str]:
    """Every resolved file that a RECORD of a distribution in `site_dir` lists (`_record`)."""
    return reads.held(
        ("listed", site_dir),
        functools.partial(_listed_files, site_dir, reads=reads),
        installed_distribution_io.Lifetime.SCOPE,
    )


def _listed_files(site_dir: str, *, reads: installed_distribution_io.Reads) -> frozenset[str]:
    listed = set[str]()
    for installed in _installed(reads=reads).installed:
        if installed.site_dir == site_dir:
            paths = _record(installed, reads=reads).paths or ()
            listed.update(_resolved(installed, paths, reads=reads))
    return frozenset(listed)


def _editable_listing(site_dir: str, *, reads: installed_distribution_io.Reads) -> frozenset[str]:
    """Each path that the RECORD (`_record`) of an editable distribution in `site_dir` lists
    inside it, normalised (`_inside`) and not resolved; no other distribution's RECORD is read.
    An editable distribution with no RECORD Pivot can read lists none."""
    return reads.held(
        ("editable listing", site_dir),
        functools.partial(_editable_paths, site_dir, reads=reads),
        installed_distribution_io.Lifetime.SCOPE,
    )


def _editable_paths(site_dir: str, *, reads: installed_distribution_io.Reads) -> frozenset[str]:
    listed = set[str]()
    for installed in _installed(reads=reads).installed:
        if installed.site_dir == site_dir and installed.classification.form is InstallForm.EDITABLE:
            for recorded in _record(installed, reads=reads).paths or ():
                normal = _inside(recorded)
                if normal is not None:
                    listed.add(normal)
    return frozenset(listed)


def _record(installed: Installed, *, reads: installed_distribution_io.Reads) -> Record:
    """A distribution's RECORD (`_read_record`), read once in a state, whichever asks for it
    first: the index of the candidates (`_build_index`), a candidate's decision, digest or
    refusal (`_keys_for`, `_digest`, `_unlisted`), the refusal of a file that no RECORD lists
    (`_listed_in`) or the question about a linked file (`_editable_listing`)."""
    return reads.held(
        ("record", installed.dist_info),
        functools.partial(_read_record, installed, reads=reads),
        installed_distribution_io.Lifetime.FILES,
    )


def _requirements(installed: Installed, *, reads: installed_distribution_io.Reads) -> Requirements:
    """A distribution's requirements (`_read_requirements`), read once in a state."""
    return reads.held(
        ("requirements", installed.dist_info),
        functools.partial(_read_requirements, installed, reads=reads),
        installed_distribution_io.Lifetime.FILES,
    )


def _build_index(
    keyed_index_distributions: frozenset[str], *, reads: installed_distribution_io.Reads
) -> _Index | None:
    """The candidates and their ownership, or None when no install is keyed (`_is_keyed`) or
    unclassified: then no stage gets a key or a refusal, and no requirement or RECORD is read.
    A requirement names every install of that name in the first entry of the path that holds
    one, in name order, and each candidate brings in every install of its name in its own entry,
    so a key covers them all, whichever of them `importlib.metadata` reads first. A candidate
    owns each file its RECORD lists, resolved (`_resolved`), and each directory above such a
    file or above a path its RECORD lists inside its site directory, named as the RECORD names
    it (`_listed_directories`). A candidate with no RECORD owns no file, and goes in `recordless`
    under its site directory when it is no project's own metadata (`_projects_own`)."""
    installed = _installed(reads=reads).installed
    seeds_by_form = [
        entry.dist_info
        for entry in installed
        if _is_keyed(entry, keyed_index_distributions)
        or entry.classification.form is InstallForm.UNCLASSIFIED
    ]
    if not seeds_by_form:
        return None
    by_dist_info = {entry.dist_info: entry for entry in installed}
    groups = dict[tuple[str, str], list[str]]()  # (name, site directory) -> its installs there
    first = dict[str, str]()  # name -> the first site directory on the path that holds it
    for entry in installed:
        groups.setdefault((entry.name, entry.site_dir), []).append(entry.dist_info)
        first.setdefault(entry.name, entry.site_dir)
    requirements = {entry.dist_info: _requirements(entry, reads=reads) for entry in installed}
    resolved = {
        dist_info: frozenset(
            member for name in found.names if name in first for member in groups[name, first[name]]
        )
        for dist_info, found in requirements.items()
    }
    unknown = [dist_info for dist_info, found in requirements.items() if found.problem]
    siblings = {entry.dist_info: tuple(groups[entry.name, entry.site_dir]) for entry in installed}
    found_candidates = frozenset(
        member
        for dist_info in candidates([*seeds_by_form, *unknown], resolved)
        for member in siblings[dist_info]
    )
    records = {
        dist_info: _record(by_dist_info[dist_info], reads=reads) for dist_info in found_candidates
    }
    file_owners = dict[str, set[str]]()
    directory_owners = dict[str, set[str]]()
    pivot_own = set[str]()
    recordless = dict[str, list[str]]()
    for dist_info in sorted(found_candidates):
        entry = by_dist_info[dist_info]
        paths = records[dist_info].paths
        if paths is None:
            if not _projects_own(entry):
                recordless.setdefault(entry.site_dir, []).append(dist_info)
            continue
        files = list(_resolved(entry, paths, reads=reads))
        for file in files:
            file_owners.setdefault(file, set()).add(dist_info)
        directories = _owned_directories(entry.site_dir, paths, files)
        for directory in directories:
            directory_owners.setdefault(directory, set()).add(dist_info)
        if not reads.pivot_dirs.isdisjoint(directories):
            pivot_own.add(dist_info)
    return _Index(
        installed=by_dist_info,
        requirements=requirements,
        requires={
            dist_info: resolved[dist_info] & found_candidates for dist_info in found_candidates
        },
        pivot_own=frozenset(pivot_own),
        file_owners={file: frozenset(found) for file, found in file_owners.items()},
        directory_owners={
            directory: frozenset(found) for directory, found in directory_owners.items()
        },
        recordless={site_dir: tuple(found) for site_dir, found in recordless.items()},
        siblings={dist_info: siblings[dist_info] for dist_info in found_candidates},
    )


def _projects_own(installed: Installed) -> bool:
    """Whether `installed`, a candidate with no RECORD, is a project's own metadata, which a build
    or a develop install of the project writes beside the project's code (a setuptools
    `<name>.egg-info`, which has no RECORD): installed with no `direct_url.json`
    (`InstallForm.INDEX`), in a path entry that is no library location (`in_library_location`:
    the project root, a `src/` directory, a `PYTHONPATH` entry, a checkout outside the
    interpreter's prefix). The files it describes are the project's own, which no RECORD lists,
    so it makes Pivot refuse no file that lies there (`_unlisted`): neither a project
    file nor a library file whose resolved path lies in uv's cache under the project root. One
    with a `direct_url.json` is not, wherever it lies (a git or local install made with
    `--target` that has lost its RECORD), nor is a develop build's `<name>.egg-info` in a library
    location: a checkout under the interpreter's prefix (pip's `install -e git+...` puts one in
    `<venv>/src`) holds library code, which the walk records by name and does not hash, so a
    reached file there that no RECORD lists is refused beside it."""
    return installed.classification.form is InstallForm.INDEX and not in_library_location(
        pathlib.PurePath(installed.site_dir)
    )


def _scan(*, reads: installed_distribution_io.Reads) -> _Scan:
    """Every distribution on the worker path of `reads`: each directory on it in order, and in
    each its `*.dist-info` and `*.egg-info` directories in name order, in the run and in every
    prediction alike, named from the directory's name as `importlib.metadata` names them; and
    each entry it listed. An entry that Pivot cannot list as a directory (a zip archive, a
    missing or unreadable directory, a path with a NUL character) adds none: pip and uv install
    a distribution into a directory."""
    seen = set[str]()
    found = list[Installed]()
    site_dirs = set[str]()
    for entry in reads.path:
        scanned = reads.held(
            ("scan", entry),
            functools.partial(_scan_entry, entry, reads=reads),
            installed_distribution_io.Lifetime.FILES,
        )
        if scanned is None:
            continue
        site_dirs.update(scanned.site_dirs)
        for installed in scanned.installed:
            if installed.dist_info not in seen:
                seen.add(installed.dist_info)
                found.append(installed)
    return _Scan(tuple(found), frozenset(site_dirs))


def _scan_entry(entry: str, *, reads: installed_distribution_io.Reads) -> _Scan | None:
    """One path entry's metadata directories in name order; None where the entry cannot be
    listed as a directory."""
    try:
        site_dir = reads.realpath(entry)
        children = reads.metadata_entries(entry)
    except (OSError, ValueError):  # ValueError: a NUL character in the path
        return None
    found = list[Installed]()
    for name, kind in children:
        dist_info = os.path.join(site_dir, name)
        if kind != stat.S_IFDIR and not (kind == stat.S_IFLNK and reads.isdir(dist_info)):
            continue
        stem = name.lower().rpartition(".")[0].partition("-")[0]
        classification = classify(reads.read(os.path.join(dist_info, "direct_url.json")))
        found.append(
            Installed(dist_info, site_dir, distribution_names.normalize(stem), classification)
        )
    return _Scan(tuple(found), frozenset({site_dir}))


def _read_requirements(
    installed: Installed, *, reads: installed_distribution_io.Reads
) -> Requirements:
    """A distribution's requirements, read as `importlib.metadata` reads them: the `Requires-Dist`
    headers of its METADATA, or of its PKG-INFO when it has no METADATA (an `.egg-info`
    directory), and for an `.egg-info` directory whose metadata has none, its `requires.txt`."""
    metadata = reads.read(os.path.join(installed.dist_info, "METADATA"))
    if metadata is None:
        metadata = reads.read(os.path.join(installed.dist_info, "PKG-INFO"))
    found = requirement_names(metadata)
    if found.names or found.problem or not installed.dist_info.lower().endswith(".egg-info"):
        return found
    return requires_txt_names(reads.read(os.path.join(installed.dist_info, "requires.txt")))


def _read_record(installed: Installed, *, reads: installed_distribution_io.Reads) -> Record:
    return record_paths(reads.read(os.path.join(installed.dist_info, "RECORD")))


def _install_digest(
    installed: Installed, paths: Iterable[str], *, reads: installed_distribution_io.Reads
) -> str:
    """The content digest of this install's listed files in the current workspace state."""
    files = hashed_files(paths, os.path.basename(installed.dist_info))
    return content_digest(
        (name, reads.digest(os.path.join(installed.site_dir, relative))) for name, relative in files
    )


def _resolved(
    installed: Installed, paths: Iterable[str], *, reads: installed_distribution_io.Reads
) -> Iterator[str]:
    """Each RECORD path that can name a file, resolved through this workspace state
    (`installed_distribution_io.Reads.realpath`): a path that holds a NUL character, or a name
    the filesystem encoding cannot encode, for both of which `os.path.realpath` raises a
    `ValueError`, names none and is left out."""
    for path in paths:
        located = os.path.join(installed.site_dir, path)
        try:
            encoded = os.fsencode(located)
        except UnicodeEncodeError:
            continue
        if b"\0" not in encoded:
            yield reads.realpath(located)


def _ancestors(path: str) -> Iterator[str]:
    """Each directory above `path`, nearest first, up to the root."""
    parent = os.path.dirname(path)
    while parent != path:
        yield parent
        path, parent = parent, os.path.dirname(parent)


def _owned_directories(site_dir: str, paths: Iterable[str], files: Iterable[str]) -> set[str]:
    """The directories a distribution with a RECORD in `site_dir` owns: each above a file its
    RECORD lists, resolved (`files`, `_resolved` of `paths`), and each above a path it lists
    inside `site_dir`, named as the RECORD names it (`_listed_directories`)."""
    directories = {directory for file in files for directory in _ancestors(file)}
    directories.update(_listed_directories(site_dir, paths))
    return directories


def _listed_directories(site_dir: str, paths: Iterable[str]) -> Iterator[str]:
    """Each directory above each of `paths`, the paths a RECORD in `site_dir` lists, that stays
    inside `site_dir` (`_inside`), named as the RECORD names it under `site_dir`, not resolved.
    Where an installer links each file into its cache from a real directory of `site_dir` (uv's
    symlink link mode), the directories above a listed file, resolved, lie in the cache, while a
    namespace package's origin names its directories in `site_dir`, resolved, and a regular
    package's directory is named as the import searched it, in `site_dir` (`_reached_paths`):
    these directories let the distribution own either package there, as it does where its files
    are copies, whose resolved directories they are."""
    for path in paths:
        normal = _inside(path)
        if normal is not None:
            yield from _ancestors(os.path.join(site_dir, normal))


def _is_package_init(path: str) -> bool:
    """Whether `path` is a package's `__init__` module, of any suffix (`.py`, `.pyc`, an
    extension module)."""
    return os.path.basename(path).partition(".")[0] == "__init__"


def _files_under(
    directory: str, *, reads: installed_distribution_io.Reads
) -> Iterator[tuple[str, str]]:
    """Each file below a reached package's `directory`, as the walk lists it and resolved,
    following no directory symlink and skipping bytecode caches."""
    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            children = reads.entries(current)
        except (OSError, ValueError):
            continue
        directories = list[str]()
        for name, kind in children:
            path = os.path.join(current, name)
            if kind == stat.S_IFDIR or (kind == stat.S_IFLNK and reads.isdir(path)):
                if name != "__pycache__" and kind != stat.S_IFLNK:
                    directories.append(path)
            else:
                yield path, reads.realpath(path)
        pending.extend(reversed(directories))


def _walked_places(
    where: str, resolved: str, *, reads: installed_distribution_io.Reads
) -> tuple[str, ...]:
    """The places a file the walk listed lies in (`_files_under`): `where`, its path as the walk
    listed it, alone when that is its resolved path `resolved` (no link is read for it), and for
    a symbolic link its chain of links from `where` (`installed_distribution_io.Reads.links`), so
    a package file linked by hand from one entry of the path to a file of another lies in both,
    whether that file is a copy or a link into uv's cache."""
    return (where,) if where == resolved else reads.links(where)[1]
