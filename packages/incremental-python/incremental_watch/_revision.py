"""What build this package is of: the digest of its own source files.

The module of the engine (`core.so`) and this package decide together. Two builds of them do not
fail to work with each other, they answer differently, so a host asks both for their revision before
it begins: the module says which package lay beside it when it was built (`revision()` there), this
says what the package it imported is, and the host starts nothing where the two differ.

The digest, and not the commit, because the commit is not there to be read in four cases that all
happen: a package that was copied out of a source tree, which carries no build; a source tree with
an edit that is not committed, where the commit is the same and the files are not; a build in which
the checkout is one constant commit and the sources come as a patch, where the commit of the
checkout is the wrong one; and a package out of an sdist or a wheel, built where there was no git.
The files themselves are there in all four.

The rule, which `build.rs` of the crate `incremental-python` follows as well: every file below the
package's directory, by its name under that directory with `/` between the parts, in the order of
those names; for each, the length of the name (eight bytes, lowest first), the name, the length of
the content (the same eight bytes) and the content, all into one SHA-256. A directory named
`__pycache__`, a file whose name ends in `.pyc`, and a link count for nothing: a run of the tests
writes compiled files beside the sources, and they are of no build.
"""

from __future__ import annotations

import hashlib
import os

_held: str | None = None


def revision() -> str:
    """The revision of this package, worked out once in a process: a host asks it of every process
    that uses the package, so it costs one read of each file and little else."""
    global _held  # noqa: PLW0603 - the digest of the files of this package, which do not change
    if _held is None:
        _held = of_the_package(os.path.dirname(os.path.abspath(__file__)))
    return _held


def of_the_package(directory: str | os.PathLike[str]) -> str:
    """The revision of the package in `directory`, by the rule that this module's text says."""
    whole = hashlib.sha256()
    for name, path in sorted(_files(str(directory))):
        with open(path, "rb") as file:
            content = file.read()
        whole.update(len(name).to_bytes(8, "little"))
        whole.update(name.encode())
        whole.update(len(content).to_bytes(8, "little"))
        whole.update(content)
    return whole.hexdigest()


def _files(directory: str) -> list[tuple[str, str]]:
    """Every file of the package, as its name under `directory` and its path."""
    found: list[tuple[str, str]] = []
    walk = [("", directory)]
    while walk:
        below, at = walk.pop()
        with os.scandir(at) as entries:
            for entry in entries:
                name = entry.name
                whole = f"{below}/{name}" if below else name
                if entry.is_dir(follow_symlinks=False):
                    if name != "__pycache__":
                        walk.append((whole, entry.path))
                elif entry.is_file(follow_symlinks=False) and not name.endswith(".pyc"):
                    found.append((whole, entry.path))
    return found
