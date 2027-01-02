"""What a stage used and did not declare.

A worker does many stages one after the other. A module can keep what it read for one of them, and
a later one then uses it without a look at the file. So where a stage left something in its
process, what it looked at counts for the later ones there too.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import errno
import functools
import hashlib
import itertools
import os
import posix
import re
import stat
import sys
import tempfile
import threading
import time
import types
import zipimport
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence, Set
from typing import NamedTuple, TypedDict

import incremental_watch._c_code as _c_code
import incremental_watch._hooks as _hooks
import incremental_watch._library as _library
import incremental_watch._texts as _texts
import incremental_watch._ways as _ways
from incremental_watch._heard import heard
from incremental_watch._kept import Kept
from incremental_watch._places import (
    MOST_LINKS,
    PACKAGES,
    Places,
    answer_of_names,
    behind_links,
    is_dir,
    is_link,
    kind_of,
    link_of,
    may,
    names_of_modules,
    normal,
    on_path,
    places,
    stat_of,
    there,
    whole,
)
from incremental_watch._places import folder_of as _folder
from incremental_watch._reach import Left


class Record(TypedDict):
    """What `finish_stage` gives. A path below the root is given from the root."""

    files: list[str]
    """Whose content was read, or that were looked for and are not there. One that the stage wrote
    itself is here only where it then read another file by that name, which somebody else put there."""
    hollow: list[str]
    """Those of `files` that were not there or had nothing in them, where that was the same to who
    read them. The stage can have made and removed them. A host that asks for their content alone
    runs the stage once more than it has to, where an empty file comes or goes."""
    links: list[str]
    """Where it was asked whether something is there, or where a link points."""
    itself: list[str]
    """Those of `files` and `dirs` of which it also asked what is at the path itself, as
    `os.lstat` does. A link in its place is another answer, also where it leads to the same."""
    dirs: list[str]
    """Whose names were read."""
    before_python: list[str]
    """Where a module of Python's own was looked for first. What counts is `modules_like_pythons`."""
    made_in: dict[str, list[str]]
    """For each of `dirs`, the names that the stage itself made there."""
    others_in: dict[str, list[str]]
    """The directories that the stage made and then listed, each with the names that it made there.
    Where nothing is there it makes them again and sees the same, so what counts are other names.
    Not one that it removed before it made it: what others put there is gone before it looks."""
    variables: list[str]
    searched: list[str]
    """The names of programs that were looked for along `PATH`. What counts is where it leads."""
    left: list[str]
    """Files that the stage read and also changed. What counts is what it left there, or for one that
    `got` has too that nothing is there, as the stage found it before it made the file. A file that
    it made from nothing, or emptied, before it read it, is none of these: what it read is its own."""
    found_first: dict[str, str]
    """For some of `left`, the sha256 of what was in the file at the stage's first change of it,
    where the stage read that before, changed it in place, or took it from a file that it did not
    make: what the stage ran on. Where nobody can tell that, the file is not here."""
    programs: list[str]
    """That were started."""
    missed: list[str]
    """What it used and nobody compares, each in words for the user."""
    unheard: list[str]
    """What can have used something that nobody heard, each in words for the user: C code in the
    process of the stage, or a program that the library can't hear."""
    earlier: list[str]
    """Those of `files`, `links` and `dirs` that only an earlier stage of this process used."""
    earlier_variables: list[str]
    earlier_searched: list[str]
    earlier_missed: list[str]
    earlier_unseen: list[str]
    """Those of `earlier_missed` of which nothing says that this stage has anything of it: a library
    could have kept something that an earlier stage used. Each later stage of the process says so."""
    unreached: dict[str, list[str]]
    """Those of `files`, `links` and `dirs` for which only modules of the project asked,
    as they were imported, and this stage's own code got at none of these modules: each with their
    names. So nothing says that the stage has anything of it. But such a module can have set
    something outside of itself by it, as `random.seed(int(os.environ["SEED"]))`. A host that runs
    nothing for a change of one of these has to say so."""
    unreached_variables: dict[str, list[str]]
    """The same of `variables`: a file can have the name of one."""
    missed_lines: list[str]
    """Those of `missed` about the number of a line of source. To a host that runs nothing for an edit
    which only moves lines they say nothing new."""
    of_project: list[str]
    """Those of `variables` that the project's own code asked for."""
    named: list[str]
    """Those that the command of a started program asks for by its text, or a file of code that one
    read: a file of the project, or a script outside of it that is none of an installed tool."""
    began: int
    """When, by the system's clock in nanoseconds. What is there now is what the stage found, if it
    did not change since then."""
    ended: int
    """When its own code was over, by the same clock. Where it changed names in a directory that it
    declared, or below one, that is more than a tick after its last change there, and before
    anybody looked for `own_lists`: what changed there later was somebody else."""
    as_of: dict[str, int]
    """The same moment for some of `files`, `links` and `dirs`, where it is another one. It is 0 where
    what is there now is known to be something else than the stage found."""
    got: dict[str, str | None]
    """What each look of the stage found, for those of `files`, `links` and `left` where that is
    known: None for nothing, `directory`, `file`, or `nowhere` for a link that leads to nothing. For
    the others, what is there now is it, as `began` and `as_of` say."""
    dated: dict[str, int]
    """For those of `files` outside the project, where it is known: when what the stage found there
    had changed last, by the clock of the file system in nanoseconds."""
    may: dict[str, dict[str, bool]]
    """For each path of which it asked whether it may `read`, `write` or `run` it: the answer. And for
    each directory in which it changed names, whether it might, as `write`."""
    may_write: dict[str, bool]
    """Each file that was there as the stage opened it to write, and whether it might. The stage does
    not need the file: where it is not there, that open makes it."""
    wrote_in: list[str]
    """The directories in which the stage gave something a name, or took one away."""
    found_in: dict[str, str | None]
    """For some of `dirs` and `others_in`, the answer of the engine for the names that the stage was
    given, without those that it made, or None where no directory was there. For the others, the
    names of now are those that it saw, as `began` and `as_of` say."""
    own_changed: list[str]
    """What the stage made, changed or took away, by its real name: the directory where links lead,
    and then the last name, with a slash at its end where it only made that directory, which changes
    nothing of what lies there. What it looked at there afterwards, the lists above leave out: it takes
    that for its own. So where another stage that ran at the same time changed one of `own_seen`, or
    what lies in one of `own_listed`, nobody knows what this one found."""
    own_seen: list[str]
    """Where the stage looked after it had changed that itself, or below a directory that it made."""
    own_listed: list[str]
    """The directories that it made and then listed."""
    own_lists: list[str] | None
    """Where the stage changed names in a directory that it declared, or below one: each directory
    of which it had the names at any time, declared or not, by its real name. But not one of which it
    had them only before its first own change there, where they are those of now without its own.
    None where nobody can say that these are all, and where it changed no names there."""
    looks: dict[str, list[tuple[int, int, int, int, int]] | None]
    """How each file that the host named in `looks_of` looked as the stage read it, declared or not:
    its inode, size, both times and its device, once for each look that it had. None where nobody
    knows that. One that the stage did not read by that name, as far as anybody heard, is not here."""
    ways: str
    """In which ways it used things, as words of `_ways` with a space before and after each. For a
    later build of this package, and nothing in it is of the project."""


# They are other ones in each session, and say where the user is, not what the project does.
_OF_A_SESSION = {"TMPDIR", "TEMP", "TMP", "PWD", "OLDPWD", "SHLVL", "_"}
# What the C library, the loader and Python ask for at each start.
_OF_THE_SYSTEM = (
    "LD_",
    "LANGUAGE",
    "NLS",
    "GCONV_",
    "GETCONF",
    "GLIBC",
    "MALLOC",
    "PYTHON",
    "PATH",
    _library.NOTES,
)
_ALL_VARIABLES = "it took all variables at once; which of them it used is not compared"
_FAILED = "the watch itself failed, and what was asked at that moment is not known: {}"
_LINE = (
    "it asked for the number of a line of source; one more line above it does not run this stage"
)
# How code names it, in a pickle that has the code itself.
_LINE_NAMES = (
    *(b"co_firstlineno", b"co_lines", b"co_positions", b"co_linetable", b"f_lineno", b"tb_lineno"),
    *(b"%(lineno)", b"{lineno", b"lineno}"),
)
_UNREAD = "nobody looked which variables the command or script of {} names, so none is compared: {}"
# Not the stage's own doing, so the words say it: somebody who reads that a stage used the network
# looks for that in its code.
_BEFORE_IT = "what ran before it in the same process: {}"
_LEFT_UNSEEN = (
    "a stage before it in the same process used {}; if it set something in a library by that,"
    " a change of that does not start this stage"
)
# bun goes up from the project and lists each directory on its way, to see whether one of these is
# there. If all names counted, what others put beside the project would run the stage again.
_LOOKED_FOR = ("node_modules", "package.json", "tsconfig.json", "jsconfig.json")
_ABOVE = (
    "a program listed directories above the project; of the names there, only these are compared: "
    + ", ".join(_LOOKED_FOR)
)
# So many names are said, and of the others how many there are.
_NAMED = 5
_GOES_ON = (
    "what was started before this stage still runs, and nobody hears what it uses now; "
    "it is one of these: {}"
)
_NETWORK = "it used the network; what came back is not compared"
_EACH_SESSION = "it asked for {}, which is not compared: each session has its own"
_CONTAINER = "started {}; nobody watched what it read"
# The word for each text of `missed` and `unheard`. Where two fit, the first counts.
_WAYS = {
    _ALL_VARIABLES: "all-variables",
    _FAILED: _ways.UNKNOWN,
    _LINE: "line-number",
    _UNREAD: "variables-unread",
    _ABOVE: "listed-above",
    _GOES_ON: "program-left",
    _NETWORK: "network",
    _EACH_SESSION: "session-variable",
    _CONTAINER: "container",
    _hooks.AT_ITS_END: "appends",
    _hooks.REPLACED: "replaced",
    _library.NOT_STARTED: "program-not-started",
    _library.NO_LIBRARY: "no-library",
    _library.DEAF: "no-library",
    _c_code.UNHEARD: "no-library",
    _library.UNWATCHED: "program-unheard",
    _library.BY_NAME: "names-unheard",
    _library.FAILED: "failed-now",
    _library.LOST: _ways.UNKNOWN,
    _library.OWN_CALLS: "own-calls",
    _library.MODULES: "modules-unheard",
}
_CONTAINERS = {"docker", "podman", "nerdctl"}
# How much older than its end a write can look: file systems take the time of the last tick.
_TICK_NS = 10_000_000
# In bytes: of a larger file that the stage changed, nobody keeps what it found there.
_FOUND_AT_MOST = 64 << 20
# In bytes. It has some 30,000 names, and to read them takes longer than many a stage.
_LARGE_DIRECTORY = 1 << 20


_COLLECTIONS = dict, set, list
type _Look = tuple[int, int, int, int, int]  # how a file looked at a read, as `_stamp` gives it
_GONE: _Look = (0, 0, 0, 0, 0)  # nothing was there
_UNKNOWN: _Look = (-1, 0, 0, 0, 0)


def _link_as_it_is(path: str) -> tuple[int, int] | None:
    found = there(path, follow=False)
    return None if found is None else (found.st_ino, found.st_ctime_ns)


def _is_a_link(path: str) -> bool:
    found = there(path, follow=False)
    return found is not None and stat.S_ISLNK(found.st_mode)


class Seen:
    """What was heard since a moment, as the listener of the hooks."""

    hears_all = False

    def __init__(self) -> None:
        self.reads: dict[str, None] = {}
        self.links: dict[str, None] = {}
        self.lists: dict[str, None] = {}
        self.by_host: set[str] = set()  # directories that the host listed meanwhile
        self.variables: dict[str, None] = {}
        self.of_project: set[str] = set()
        self.set_by_project: set[str] = set()
        self.named_in: set[str] = set()  # the variables that the text of a command or script has
        # Those that each program which it started got from the stage itself, or not at all.
        self.own_values: set[str] | None = None
        self.wrote: set[str] = set()
        self.made: set[str] = set()  # files that were not there before
        self.folders: set[str] = set()  # and directories
        self.listed: set[str] = set()  # what it saw in a list before it wrote or removed it
        self.absent: set[str] = set()  # what it saw that is not there before it made the file
        self.again: set[str] = set()  # what it wrote and then read
        self.hollow: set[str] = set()  # not there or empty, which was the same to who read it
        self.before: set[str] = set()  # what it saw in a directory that it then made
        # For each directory that it made, how many `reads`, `links` and `lists` there were then.
        self.then: dict[str, tuple[int, int, int]] = {}
        self.stands: set[str] = set()  # those of `folders` that were there when it last wrote there
        self.programs: collections.Counter[str] = collections.Counter()
        self.searched: set[str] = set()
        self.missed: dict[str, None] = {}
        self.unheard: dict[str, None] = {}
        self.ways: dict[str, None] = {}
        self.forks: set[str] = set()  # those that did not say yet that they tell the library
        self.has_forked = False
        self.of_process: set[str] = set()  # of both, what each later stage says for itself
        self.is_deaf = False  # a program ran that nobody heard
        self.removed: set[str] = set()
        self.emptied: set[str] = set()  # those that it took away before it made a directory there
        self.indexes: set[str] = set()  # what SQLite keeps beside a database while that is open
        # The names in a directory before the stage changed them, if they were those of its begin.
        self.names: dict[str, dict[str, str] | None] = {}
        # When things were as it saw them, if that is another moment than its begin.
        self.since: dict[str, int] = {}
        # What a process that goes on used before its begin, with a moment before that.
        self.used_before: dict[str, int] = {}
        # For earlier ones, each path and variable for which only modules of the project asked as they
        # were imported, and these modules. For a stage that runs, `_kept` has that.
        self.importers: dict[str, Set[str]] = {}
        # For earlier ones, what no module shows, and whether it is the content of a file.
        self.unseen: dict[str, bool] = {}
        self.began = self.ended = time.time_ns()
        self.is_between = False  # whether it goes on before a stage, and not in one
        self.is_heard = False  # and then, whether it is known what code runs there
        self.takes: list[Left] = []  # what of that which earlier stages left it could get
        self.handed: list[Left] = []  # what the host can hand it from the time before it
        # Those of `reads` where C code or a program found nothing, and so did each other look.
        self.unfound: set[str] = set()
        # That it looked for, and where, each with the names that it had to look in.
        self.modules: dict[tuple[str, str], list[Collection[str] | None]] = {}
        # Where Python found no directory for modules, as it knew until it was told to forget it.
        self.nowhere = _hooks.places_nowhere()
        self.got: dict[str, int] = {}  # what the looks at a path found, as for `Listener.found`
        self.before_python: dict[str, None] = {}  # where it looked for one of Python's own
        # Where it looked after it had changed that itself, and whether it only opened it to change
        # it again: then it is no look at a file with nothing in it, as one is that locks others out.
        self.own_seen: dict[str, bool] = {}
        self.own_listed: set[str] = set()  # directories that it listed after a change of its own
        # The names of those that were listed before its own first change there and not since, where
        # nobody else had changed one from the begin to that change.
        self.calm: dict[str, dict[str, str]] = {}
        self.one_file: dict[str, set[str]] = {}  # each name of a file to which it gave another one
        # What the lists of a directory gave, where they differ, and how many lists gave nothing.
        self.given: dict[str, list[Names | None]] = {}
        self.untold: collections.Counter[str] = collections.Counter()
        self.list_of: dict[str, tuple[int, int]] = {}  # which directory the first list was of
        self.dated: dict[str, int] = {}  # what it read outside the project had changed last then
        self.places: set[str] = set()  # directories that the host made for its outputs
        self.rights: dict[tuple[str, str], bool] = {}  # as it found them first, for `may`
        self.opens: dict[str, bool] = {}  # as it found them first, for `may_write`
        self.sets: set[str] = set()  # those of which it set the rights itself
        # For each file that was there at the stage's first change of it, where that content can be
        # what the stage ran on: its sha256 then, or None where nobody can tell (`_first_change`).
        self.found_first: dict[str, str | None] = {}
        # The files that it made from nothing, or emptied, before it read them: what it reads there
        # afterwards is its own, and no input (`_first_change`).
        self.from_nothing: set[str] = set()
        self.looks: dict[str, dict[_Look, None]] = {}  # of each that it read, the first one first
        # Each file that it opened to write or gave a name, by inode and device: the sizes and times
        # at which all in it was its own work, or None where some can be somebody else's.
        self.own: dict[tuple[int, int], set[tuple[int, int]] | None] = {}
        self.has_unknown_own = False  # whether it opened one more, of which nobody knows which
        # What it announced to write through a link, with that link as it was then: another thread
        # can turn it before the open. None for a file that it writes by its own name too. And where
        # such opens went, as the library heard.
        self.through: dict[str, tuple[str, tuple[int, int] | None] | None] = {}
        self.landed: set[str] = set()
        # Those of `links` of which it asked only as of a symbolic link, as `lstat` does.
        self.as_links: set[str] = set()
        # And those of which it asked that at all, also beside another look.
        self.itself: set[str] = set()
        # Names, each with what an open of it gave, where that is not what is at the name itself.
        self.led: dict[tuple[str, str], None] = {}

    def as_of_now(self) -> Seen:
        """A copy, for who goes through it. A thread that goes on can still be putting into this one
        what it did last, and then nobody can go through its dictionaries and sets."""
        copy = Seen.__new__(Seen)
        vars(copy).update(vars(self))
        for name, value in vars(self).items():
            if isinstance(value, _COLLECTIONS):
                setattr(copy, name, value.copy())
        return copy

    def is_silent(self) -> bool:
        """Whether nobody told it of anything since it began."""
        if self.has_forked or self.is_deaf or self.is_heard:
            return False
        return not any(value for value in vars(self).values() if isinstance(value, _COLLECTIONS))

    def beyond(self, counts: dict[str, int]) -> Seen:
        """What was put here after there were so many of each."""
        late = Seen()
        for what, count in counts.items():
            mine = getattr(self, what)
            if len(mine) > count:
                getattr(late, what).update({key: mine[key] for key in [*mine][count:]})
        late.hollow = self.hollow & late.reads.keys()
        late.unfound = self.unfound & late.reads.keys()
        late.of_project = self.of_project & late.variables.keys()
        late.named_in = self.named_in & late.variables.keys()
        late.untold.update({path: self.untold[path] for path in late.lists})
        for path in {**late.reads, **late.links, **late.lists}:
            late.since[path] = self.since.get(path, self.began)
        return late

    def size(self) -> int:
        return len(self.reads) + len(self.links) + len(self.lists)

    def has(self, what: str) -> bool:
        used = self.reads, self.links, self.lists, self.variables
        return any(what in one for one in used)

    def comes_from(self, what: str, importers: Set[str]) -> None:
        """Before it is put here: the modules whose import alone asked for it, if that is so."""
        if what in self.importers or not self.has(what):
            both = self.importers.get(what, frozenset()) | importers
            if importers and len(both) <= _MOST_IMPORTERS:
                self.importers[what] = both
                return
        self.importers.pop(what, None)

    def take_over(self, other: Seen) -> None:
        """What that one used counts here too, as that one saw it."""
        for what in {*other.importers, *filter(other.has, self.importers)}:
            self.comes_from(what, other.importers.get(what, frozenset()))
        both = self, other
        self.hollow = {
            path
            for path in self.hollow | other.hollow
            if all(path in one.hollow for one in both if path in one.reads)
        }
        self.unfound = {
            path
            for path in self.unfound | other.unfound
            if all(
                one.found_nothing(path) for one in both if path in one.reads or path in one.links
            )
        }
        whole = "reads", "links", "lists", "variables", "before_python", "missed", "unheard", "ways"
        for what in whole:
            getattr(self, what).update(getattr(other, what))
        for what in ("of_project", "named_in", "searched", "itself"):
            getattr(self, what).update(getattr(other, what))
        for path, found in other.got.items():
            if self.got.setdefault(path, found) != found:
                self.got[path] = _hooks.SOMETHING
        for path, moment in other.since.items():
            self.since[path] = min(moment, self.since.get(path, moment))
        for path, lists in other.given.items():
            known = self.given.get(path, [])
            self.given[path] = [*known, *(names for names in lists if names not in known)]
        self.untold.update(other.untold)
        self.unseen.update(other.unseen)

    def _looks_at_own(self, path: str, *, is_to_change: bool = False) -> None:
        if path in self.wrote or path in self.removed or self.is_in_own(path):
            self.own_seen[path] = is_to_change and self.own_seen.get(path, True)

    def is_in_own(self, path: str) -> bool:
        while self.folders and path:
            if path in self.folders:
                return True
            path = path.rpartition("/")[0]
        return False

    def linked(self, source: str, made: str) -> None:
        names = {source, made, *self.one_file.get(source, ()), *self.one_file.get(made, ())}
        self.one_file.update(dict.fromkeys(names, names))

    def read(self, path: str, *, is_to_change: bool = False, look: _Look | None = None) -> None:
        """`look`: how the file looked then. Python tells of a read right before it."""
        self._looks_at_own(path, is_to_change=is_to_change)
        self.hollow.discard(path)
        self.unfound.discard(path)
        is_now = _hooks.listener is not None
        if look is None:
            at = there(path) if is_now else None
            look = _stamp(at) if at else _GONE if is_now else _UNKNOWN
        self.looks.setdefault(path, {})[look] = None
        if path not in self.wrote:
            _find_askers(path)
        if path in self.wrote:
            self.again.add(path)
            if (behind := self.behind(path)) is not None:
                self.read(behind, look=look)
        elif path not in self.reads:
            self.reads[path] = None
            if is_now:
                if look == _GONE:
                    self.found(path, _hooks.NOTHING)
                    return
                if not path.startswith(_places.root):
                    self.dated[path] = look[3]
        if self.got.get(path) == _hooks.NOTHING and there(path) is not None:
            self.found(path, _hooks.SOMETHING)

    def read_nothing(self, path: str) -> None:
        """C code or a program could not read it, since nothing was there."""
        is_first = path not in self.reads and path not in self.links
        is_unfound = is_first or self.found_nothing(path)
        self.read(path, look=_GONE)
        if is_unfound:
            self.unfound.add(path)

    def found_nothing(self, path: str) -> bool:
        """Whether that is known of each look there."""
        known = _hooks.NOTHING if path in self.unfound else _hooks.SOMETHING
        return self.got.get(path, known) == _hooks.NOTHING

    def read_if_filled(self, path: str) -> None:
        is_first = path not in self.reads and path not in self.links and path not in self.changed()
        is_hollow = is_first or path in self.hollow
        self.read(path)
        if is_hollow:
            self.hollow.add(path)

    def found(self, path: str, what: int) -> None:
        if self.got.setdefault(path, what) != what:
            self.got[path] = what if self._waited_for(path) else _hooks.SOMETHING

    def _waited_for(self, path: str) -> bool:
        """Whether the looks there only made it wait until somebody else changed something."""
        if path in self.reads or not _kept.is_of_one_place(path):
            return False
        inside = path + "/"
        return not any(inside.startswith(own + "/") for own in self.changed())

    def load(self, path: str) -> None:
        """A module of which the host does not know. Before a stage it is the host that loads."""
        if not self.is_between:
            self.read(path)

    def behind(self, path: str) -> str | None:
        """Where this link leads, by way of those that the stage gave a name itself: none of these
        says anything of what it leads to. None where it is no link, or leads in a circle."""
        for _ in range(MOST_LINKS):
            try:
                to = link_of(path)
            except (OSError, ValueError):
                return None
            path = normal(os.path.join(os.path.dirname(path), to))
            if path not in self.wrote or not _is_a_link(path):
                return path
        return None

    def _reads_behind(self, path: str, behind: str) -> None:
        for look in [*self.looks.get(path, (_UNKNOWN,))]:
            self.read(behind, look=look)

    def _turns(self, path: str) -> None:
        """Before the stage's first change of this name: what it used by way of it stays used."""
        if (behind := self.behind(path)) is None:
            return
        if path in self.reads:
            self._reads_behind(path, behind)
        link = there(path, follow=False)
        is_asked = path in self.links and path not in self.as_links
        if is_asked and (link is None or self.got.get(path) != link.st_ino):
            self._looks_at(behind)  # a change that failed for the link asked for that alone, too
        if path in self.lists:
            self.list(behind)

    def _looks_at(self, path: str) -> None:
        self.ask(path)
        at = there(path)
        self.found(path, _hooks.NOTHING if at is None else at.st_ino)

    def _goes_through(self, path: str, link: str | None) -> None:
        if path in self.through:
            if link is None:
                self.through[path] = None
        elif link is not None:
            self.through[path] = None if path in self.wrote else (link, _link_as_it_is(link))

    def find_behind_links(self, *, is_heard: bool) -> None:
        """Once the notes are read: where the opens by way of a link went."""
        for path, by in self.through.items():
            if by is not None:
                link, then = by
                if path not in self.landed if is_heard else _link_as_it_is(link) != then:
                    self._did_not_write(path)
        own = self.changed()
        for name, path in [*self.led]:
            if name in own and not _places.is_installed(path + "/"):
                behind = self.behind(name)
                if behind is None or os.path.realpath(behind) != path:
                    behind = path  # it was turned since, and this is all that anybody knows
                if name in self.reads or name in self.again:
                    self._reads_behind(name, behind)
                if name in self.lists:
                    self.list(behind)

    def has_open(self, how: str, look: _Look) -> None:
        """From a `c` of the notes: how a file looked that the stage opened to write, let go of, or
        gave a name."""
        as_written, file = (look[1], look[2]), _file_of(look)
        known = self.own.setdefault(file, None)
        if how == "w" or (how == "b" and look[1] == 0):
            self.own[file] = {*(known or ()), as_written}
        elif how == "b" and known is not None and as_written not in known:
            self.own[file] = None  # somebody else wrote into it since
        elif how == "x" and known is not None:
            known.add(as_written)

    def is_own_work(self, look: _Look) -> bool:
        return (look[1], look[2]) in (self.own.get(_file_of(look)) or ())

    def is_of_others(self, look: _Look) -> bool:
        """Whether the stage never had this file open to write, nor gave it a name. False where
        nobody can tell."""
        is_known = self.own and not (self.has_unknown_own or self.is_deaf or self.unheard)
        return bool(is_known) and look not in (_GONE, _UNKNOWN) and _file_of(look) not in self.own

    def _did_not_write(self, path: str) -> None:
        for what in (self.wrote, self.made, self.from_nothing, self.absent):
            what.discard(path)
        self.found_first.pop(path, None)
        if path in self.again:
            self.again.discard(path)
            self.reads[path] = None

    def write(
        self, path: str, *, anew: bool, source: str | None = None, through: str | None = None
    ) -> None:
        self._goes_through(path, through)
        if anew:
            self.hollow.discard(path)
        else:
            self._looks_at_own(path, is_to_change=True)
        if path in self.wrote:
            return
        self._first_change(path, empties=anew, source=source)
        self._changes(path)
        self.wrote.add(path)
        is_first = path not in self.reads
        is_there = there(path, follow=False) is not None
        if not is_there and (not anew or self.got.get(path) == _hooks.NOTHING):
            self.absent.add(path)
        if (is_first and (anew or not is_there)) or not (is_there or path in self.removed):
            if is_there or _folder(path) in self.removed:
                self._can_be_listed(path)
            self.made.add(path)
        elif is_first:
            self.reads[path] = None
            _find_askers(path)

    def append(self, path: str, *, is_log: bool, through: str | None = None) -> None:
        self._goes_through(path, through)
        if not is_log:
            self.missed[_hooks.AT_ITS_END.format(_places.short(path))] = None
        if path in self.wrote:
            return
        self._first_change(path, empties=False)
        self._changes(path)
        self.wrote.add(path)
        if there(path, follow=False) is None:
            self.made.add(path)

    def _first_change(self, path: str, *, empties: bool, source: str | None = None) -> None:
        """Before the stage's first change of this file, while what was there still is: whether the
        stage made it from nothing (`from_nothing`), or what it found there (`found_first`). What
        the stage read there before, or what it changes in place, or what it took from a file that
        it did not make, is what it ran on, beside what it left. Nobody can tell where somebody else
        changed the file after the stage read it, where it is no regular file or larger than
        `_FOUND_AT_MOST`, or where C code or a program changed it too (`_hear_change`). Nor is it
        said of a file that comes from where the host keeps its own: most are outputs, which nobody
        asks about, and to read all of each takes long."""
        if path in self.wrote:
            return
        if path in self.reads or path in self.links or path in self.lists:
            self._turns(path)
        if path in self.removed:  # its first change was the removal
            if source is not None and source not in self.from_nothing:
                self.from_nothing.discard(path)
                self.found_first[path] = None  # what it got there it did not make
            return
        is_read = path in self.reads  # also where a look found nothing
        if source is not None and not is_read:
            # A rename or a link: the content is the source's, which the stage made or did not
            if source in self.from_nothing:
                self.from_nothing.add(path)
            else:
                is_known = not _places.is_own(source)
                self.found_first[path] = _content_of(source) if is_known else None
            return
        at = there(path, follow=False)
        if at is None:
            if not is_read:
                self.from_nothing.add(path)
            return  # where it looked and found nothing: `absent`, as the stage left it or not there
        if not is_read:
            if empties:
                self.from_nothing.add(path)
                return
        elif not self._is_as_read(path, at):
            self.found_first[path] = None
            return
        # What it reads now is what the stage ran on only where the file is still as the stage read it
        # while it is read: a look from before that read vouches for nothing in it.
        is_as_read = (lambda now: self._is_as_read(path, now)) if is_read else None
        self.found_first[path] = _content_of(path, is_as_read)

    def _is_as_read(self, path: str, at: os.stat_result) -> bool:
        """Whether the file is as the stage's first read found it: nobody wrote it since. Its rights
        the stage can have set itself, which moves the change time."""
        then, now = next(iter(self.looks.get(path, ())), _UNKNOWN), _stamp(at)
        return now[:3] == then[:3] and (now[3] == then[3] or path in self.sets)

    def hand_on(self, path: str) -> None:
        found = there(path)
        # What C code or a program wrote for it is known only when its notes are read.
        if found is not None and found.st_mtime_ns < self.began - _TICK_NS:
            if path in self.wrote:  # a link of its own, and nobody asks what that leads to
                self.again.add(path)
            else:
                self.read(path)

    def host_lists(self, path: str) -> None:
        self.by_host.add(path)
        self.calm.pop(path, None)

    def list(self, path: str) -> None:
        if path in self.wrote and (behind := self.behind(path)) is not None:
            self.list(behind)
        self.lists[path] = None
        self.calm.pop(path, None)
        if self.wrote or self.folders or self.removed:
            self.own_listed.add(path)
        self.untold[path] += 1
        if _hooks.listener is not None and (at := there(path)) is not None:
            self.list_of.setdefault(path, (at.st_ino, at.st_dev))
        _find_askers(path)
        if self.names.get(path) is not None and not self.has_names_of_begin(path):
            self.names[path] = None

    def gave(self, path: str, names: Sequence[_hooks.Name] | None) -> None:
        """The first list counts, and beside it one that differs. Of those that only made it wait
        until somebody else changed something, it is the last."""
        self.untold[path] -= 1
        lists = self.given.setdefault(path, [])
        if not lists or self._waited_for(path):
            lists[:] = [names]
        elif len(lists) == 1 and _is_newer(path, self.began):
            others = _by_name(names or ()).keys() ^ _by_name(lists[0] or ()).keys()
            changed = self.changed()
            is_other = (names is None) != (lists[0] is None) and path not in changed
            if is_other or any(f"{path}/{name}" not in changed for name in others):
                lists.append(names)

    def ask(self, path: str, *, is_link: bool = False, as_told: int | None = None) -> None:
        """`as_told` is what the look found, where a program or C code tells of it later: what is
        behind a link now can have come since."""
        self._asks(path, is_link=is_link)
        for behind in () if is_link else behind_links(path):
            if behind in self.wrote and _is_a_link(behind):
                continue  # one of its own says nothing of what it leads to
            self._asks(behind)
            if as_told is None:
                at = there(behind)
                self.found(behind, _hooks.NOTHING if at is None else at.st_ino)
            elif as_told == _hooks.NOTHING and not _is_a_link(behind):
                self.found(behind, _hooks.NOTHING)
            elif self.got.get(behind, _hooks.NOTHING) == _hooks.NOTHING:
                self.found(behind, _hooks.SOMETHING)

    def _asks(self, path: str, *, is_link: bool = False) -> None:
        self._looks_at_own(path)
        self.unfound.discard(path)  # until somebody says what this look found
        if is_link:
            self.itself.add(path)
        if not is_link:
            self.as_links.discard(path)
        elif path not in self.links:
            self.as_links.add(path)
        self.links[path] = None
        _find_askers(path)

    def opens_directory(self, path: str) -> None:
        self.ask(path)
        self.found(path, _hooks.DIRECTORY)

    def looks_in(self, folder: str) -> bool:
        return not _places.is_installed(folder + "/")

    def look_for(self, folder: str, module: str, names: Collection[str] | None = None) -> None:
        if _places.is_installed(folder + "/"):
            return
        if module in sys.stdlib_module_names or module == PACKAGES:
            if folder not in self.before_python:
                self.before_python[folder] = None
                _find_askers(folder)
        else:
            lists = self.modules.setdefault((folder, module), [])
            _find_askers(f"{folder}/{module}")
            if not any(one is names for one in lists):
                lists.append(names)

    def forgets_places(self) -> None:
        self.nowhere |= _hooks.places_nowhere()

    def is_from_here(self) -> None: ...

    def make(self, path: str) -> None:
        self._changes(path)
        if path not in self.removed:
            self.names.setdefault(path, {})
        self.then[path] = (len(self.reads), len(self.links), len(self.lists))
        self.folders.add(path)

    def find_seen_before(self) -> None:
        """Once for all directories: asked as each is made, it takes the longer the more the stage
        has read."""
        for at, seen in enumerate((self.reads, self.links, self.lists)):
            newest = {path: count[at] for path, count in self.then.items()}
            known = {"": 0}  # for each directory, the newest of it and those above it

            def of(
                folder: str, newest: dict[str, int] = newest, known: dict[str, int] = known
            ) -> int:
                if (count := known.get(folder)) is None:
                    above = of(folder.rpartition("/")[0])
                    count = known[folder] = max(above, newest.get(folder, 0))
                return count

            for number, path in enumerate(itertools.islice(seen, max(newest.values(), default=0))):
                if number < of(path.rpartition("/")[0]):
                    self.before.add(path)
        numbers = {path: number for number, path in enumerate(self.lists)} if self.then else {}
        for path, (*_, lists) in self.then.items():
            if numbers.get(path, lists) < lists:
                self.before.add(path)
            else:  # only whether it is there
                self.before.discard(path)

    def makes_place(self, path: str) -> None:
        self.places.add(path)

    def has_made(self, path: str) -> bool:
        return path in self.folders

    def is_of_host(self, path: str) -> bool:
        return _places.is_own(path)

    def makes_inside(self, path: str) -> bool:
        folder = path.rpartition("/")[0]
        if folder not in self.stands:
            is_own = folder in self.folders and folder not in self.removed and folder in self.names
            if not is_own or there(folder) is None:
                return False
            self.stands.add(folder)
        if path in self.wrote:
            return True
        if path in self.reads or path in self.got:
            return False
        self.wrote.add(path)
        self.made.add(path)
        self.from_nothing.add(path)  # as `_first_change` has it of a file that was not there
        return True

    def may(self, path: str, right: str) -> None:
        asked = path, right
        is_own = path in self.wrote or path in self.folders
        if asked not in self.rights and not is_own and there(path) is not None:
            self.rights[asked] = _may(path, right)

    def may_as_told(self, path: str, asked: int, *, is_given: bool) -> None:
        """A program asked, or was refused. What it was told is known only when its notes are read:
        somebody else can have set other rights since then, and a refusal can have another cause than
        the rights, which stays."""
        if _places.is_installed(path + "/") or (at := there(path)) is None:
            return
        self.ask(path)
        if self.got.get(path) not in (_hooks.DIRECTORY, _hooks.FILE):  # a look said more
            self.found(path, _hooks.SOMETHING)
        rights = [right for right, bit in _hooks.RIGHTS.items() if asked & bit]
        is_known = (is_given or len(rights) == 1) and at.st_ctime_ns >= self.began
        for right in rights:
            is_found = (path, right) in self.rights
            self.may(path, right)
            if (
                is_found or (path, right) not in self.rights
            ):  # found before that, or of its own making
                continue
            if is_known and not stat.S_ISDIR(at.st_mode) and path not in self.sets:
                self.rights[path, right] = is_given

    def was_run(self, path: str) -> None:
        if (path, "run") not in self.rights and path not in self.sets:
            self.may(path, "run")
            if (path, "run") in self.rights:
                self.rights[path, "run"] = True

    def may_write(self, path: str) -> None:
        if path not in self.opens and path not in self.wrote:
            self.opens[path] = _may(path, "write")

    def sets_rights(self, path: str) -> None:
        self.sets.add(path)

    def remove(self, path: str) -> None:
        self.hollow.discard(path)
        self._first_change(path, empties=True)
        self._changes(path)
        self.stands.clear()  # one of them can be below it
        self.removed.add(path)
        if path not in self.folders:
            self.emptied.add(path)
        self._can_be_listed(path)

    def _can_be_listed(self, path: str) -> None:
        folder = _folder(path)
        lists = (self.lists, _earlier.lists, *(one.used.lists for one in _kept.left))
        if path not in self.made and any(folder in one for one in lists):
            self.listed.add(path)

    def _changes(self, path: str) -> None:
        folder = path.rpartition("/")[0] or "/"
        if folder not in self.names:
            is_listed = folder in self.lists or folder in self.by_host
            if not is_listed and _places.is_own(path):  # nobody asks which names it had
                self.names[folder] = None
                return
            found = None if folder == tempfile.tempdir else there(folder)
            is_known = (
                found is not None
                and found.st_mtime_ns < self.began - _TICK_NS
                and (is_listed or found.st_size < _LARGE_DIRECTORY)
            )
            self.names[folder] = names = _names(folder) if is_known else None
            # Where a list is untold, somebody still waits for its names.
            if is_listed and names is not None and not self.untold[folder]:
                if not _is_newer(folder, self.began):  # after the names, which it can have missed
                    self.calm[folder] = names

    def had(self, folder: str, names: dict[str, str]) -> None:
        """What a program found there before it changed it. The stage's own process, where it
        changed it later, found no names of its begin."""
        if self.names.get(folder) is None and not _places.is_installed(folder + "/"):
            self.names[folder] = names

    def changed(self) -> set[str]:
        """What it gave a name, or took one from."""
        return self.wrote | self.folders | self.removed

    def has_names_of_begin(self, folder: str) -> bool:
        """Whether nobody but the stage itself changed them."""
        before = self.names[folder]
        if before is None:
            return False
        own = self.changed()
        others = _names(folder).items() ^ before.items()
        return own.issuperset(f"{folder}/{name}" for name, _ in others)

    def variable(self, name: str, *, by_project: bool) -> None:
        self.variables[name] = None
        _kept.asked_for_variable(name, _hooks.caller(2), _hooks.own)
        if by_project:
            self.of_project.add(name)
            self._is_compared(name)

    def named(self, name: str) -> None:
        """By the text of a program that it starts now, which gets what the stage set before."""
        if name not in self.set_by_project:
            self._add_named(name)

    def _add_named(self, name: str) -> None:
        self.variables[name] = None
        self.named_in.add(name)
        self._is_compared(name)

    def gives(self, names: set[str]) -> None:
        own = names | self.set_by_project
        self.own_values = own if self.own_values is None else self.own_values & own

    def asked_in(self, files: Iterable[str], compiled: set[tuple[str, str]]) -> None:
        """The variables that are named in these files of the project, which its programs read, and
        those that C code asked for, each with the file of that code."""
        of_project = [_hooks.source_of(path) for path in files if not _places.is_of_tool(path)]
        # A process that it forked can have started one with other values.
        own = set[str]() if self.has_forked else self.own_values or set()
        for name, path in sorted(compiled):
            # Of a program that lies somewhere else, nobody can tell whether it is installed
            is_of_project = path.startswith(_places.root) and not _places.is_of_tool(path)
            if is_of_project and name not in own:
                self.variable(name, by_project=True)
        for text in _texts.look_at_files(of_project, self.programs):
            for name in sorted(text.names - own):
                self._add_named(name)
            if text.missed is not None:
                self.unread(_places.short(str(text.file)), text.missed)

    def set_variable(self, name: str) -> None:
        self.set_by_project.add(name)

    def attributes(self) -> None:
        self.ways["attributes"] = None

    def imports(self) -> None:
        self.ways["imports"] = None
        # What ran before that in the time between two stages is not heard, and need not be where
        # it used nothing.
        if self.is_between and not self.is_heard and not self.has_any():
            self.is_heard = True
            _kept.hears(is_between=True)

    def imported(self, module: str) -> None:
        _kept.imported(module)

    def has_any(self) -> bool:
        used = self.reads, self.links, self.lists, self.variables, self.before_python, self.searched
        return any(used) or bool(self.missed or self.unheard)

    def _is_compared(self, name: str) -> None:
        if name in _OF_A_SESSION:
            self.missed[_EACH_SESSION.format(name)] = None

    def search(self, program: str) -> None:
        self.searched.add(program)

    def all_variables(self) -> None:
        self.missed[_ALL_VARIABLES] = None

    def start(self, program: str) -> None:
        _started[program] = None
        self.runs(program)
        if _notes is None:
            self.unwatched(program, _why_deaf)

    def runs(self, program: str) -> None:
        self.ways["forked" if program == _hooks.FORKED else _ways.program(program)] = None

    def network(self, address: object) -> None:
        """A Unix socket that was not there before the stage is taken for its own. A forked process
        hands on the address of one."""
        self.ways["socket"] = None
        if isinstance(address, tuple) or _is_of_others(address, self.began):
            self.missed[_NETWORK] = None

    def line_number(self) -> None:
        self.missed[_LINE] = None

    def c_code(self, owner: str) -> None:
        _c_code.loaded(owner)

    def unread(self, program: str, why: str) -> None:
        self.missed[_UNREAD.format(program, why)] = None

    def failed(self, error: Exception | str) -> None:
        self.missed[_FAILED.format(error if isinstance(error, str) else repr(error))] = None

    def unwatched(self, program: str, why: str) -> None:
        self.is_deaf = True
        self.unheard[_library.UNWATCHED.format(program, why)] = None


class _Forked:
    """The listener in a process that the stage forked: it tells the library, whose notes the
    process of the stage reads at the end."""

    hears_all = False
    folders = ()

    def __init__(self, library: _library.Library) -> None:
        self._note = library.note

    def is_here(self, number: str) -> None:
        self._tell(b"k", number)

    def _tell(self, kind: bytes, path: str) -> None:
        with _hooks.quiet():
            self._note(kind, path)

    def read(self, path: str) -> None:
        at = there(path)
        if at is not None and stat.S_ISREG(at.st_mode):
            self._tell(b"O", "".join(f"{one} " for one in _stamp(at)) + path)
        else:
            self._tell(b"r", path)

    load = hand_on = read_if_filled = read

    def linked(self, source: str, made: str) -> None: ...  # the library hears it

    def write(
        self, path: str, *, anew: bool, source: str | None = None, through: str | None = None
    ) -> None:
        if through is None:  # else the library says where the open went
            self._tell(b"w" if anew else b"b", path)

    def append(self, path: str, *, is_log: bool, through: str | None = None) -> None:
        if through is None:
            self._tell(b"w" if is_log else b"a", path)

    def host_lists(self, path: str) -> None: ...

    def list(self, path: str) -> None:
        self._tell(b"d", path)

    def gave(self, path: str, names: Sequence[_hooks.Name] | None) -> None: ...

    def ask(self, path: str, *, is_link: bool = False) -> None:
        self._tell(b"Q" if is_link else b"q", "q" * is_link + path)

    def opens_directory(self, path: str) -> None:
        self._tell(b"y", path)

    def looks_in(self, folder: str) -> bool:  # the process of the stage judges what it reads
        return True

    def look_for(self, folder: str, module: str, names: Collection[str] | None = None) -> None:
        name = module.rpartition(".")[2]
        is_nowhere = names is not None and not any(
            one == name or one.startswith(name + ".") for one in names
        )
        self._tell(b"j" if is_nowhere else b"i", f"{folder}/{module}")

    def forgets_places(self) -> None: ...

    def found(self, path: str, what: int) -> None: ...

    def is_from_here(self) -> None: ...

    def make(self, path: str) -> None:
        self._tell(b"m", path)

    def makes_place(self, path: str) -> None: ...

    def has_made(self, path: str) -> bool:
        return False

    def is_of_host(self, path: str) -> bool:
        return False

    def makes_inside(self, path: str) -> bool:
        return False

    def may(self, path: str, right: str) -> None:
        if there(path) is not None:
            self._tell(b"o", f"{_hooks.RIGHTS[right]}{int(_may(path, right))}{path}")

    def may_write(self, path: str) -> None:  # one that it gets, the note of the open says
        if not _may(path, "write"):
            self.may(path, "write")

    def sets_rights(self, path: str) -> None:
        self._tell(b"t", path)

    def remove(self, path: str) -> None:
        self._tell(b"g", path)

    def variable(self, name: str, *, by_project: bool) -> None:
        self._tell(b"f" if by_project else b"v", name)

    def set_variable(self, name: str) -> None: ...

    def attributes(self) -> None:
        self._tell(b"M", "attributes")

    def imports(self) -> None:
        self._tell(b"M", "imports")

    def imported(self, module: str) -> None: ...

    def named(self, name: str) -> None:
        self._tell(b"f", name)

    def gives(self, names: set[str]) -> None: ...

    def search(self, program: str) -> None:
        self._tell(b"p", program)

    def all_variables(self) -> None:
        self._tell(b"E", "")

    def start(self, program: str) -> None: ...

    def network(self, address: object) -> None:
        if isinstance(address, str | bytes):
            name = os.fsdecode(address)
            self._tell(b"N", "@" if name.startswith("\0") else whole(name))
        elif isinstance(address, tuple):
            self._tell(b"N", "")

    def line_number(self) -> None: ...

    def c_code(self, owner: str) -> None: ...

    def unread(self, program: str, why: str) -> None: ...

    def failed(self, error: Exception) -> None:
        self._tell(b"F", repr(error))


_held: _library.Library | None = None
_library_path: str | None = None
_keep: str | None = None
_why_deaf = _library.NO_LIBRARY  # where there are no notes
_forks = itertools.count()
_places: Places
_scratch = ""
_files: frozenset[str] = frozenset()
_dirs: frozenset[str] = frozenset()
_running: Seen | None = None
_notes: _library.Notes | None = None
_left: list[_library.Notes] = []  # of earlier stages, into which a process that goes on can write
_unheard: dict[int, tuple[str, str]] = {}  # programs that nobody hears, by process, and its begin
_earlier = Seen()  # what earlier stages left for each later one
_kept = Kept(_hooks.is_of_project)
_knows_forks = False
_started: dict[str, None] = {}  # the programs, as long as one of them can go on


def install(own: Iterable[str], keep: str | None = None, library: str | None = None) -> None:
    """Once in a process in which stages run, before the libraries of the project are imported.
    `own` has the directories of the host's own code: what that uses is not told. `library` is the
    file that `write_library` wrote: it hears the C code of this process and each program that a
    stage starts. In `keep` it keeps what it learned about a program or another library."""
    global _held, _keep, _knows_forks, _library_path
    _held, _keep, _library_path = None, keep, library
    _hooks.install(tuple(os.path.join(path, "") for path in own))
    if not _knows_forks:
        os.register_at_fork(before=_before_a_fork, after_in_child=_in_a_fork)
        atexit.register(_ends)
        _knows_forks = True


def _ends() -> None:
    """The process ends. Python then takes the modules apart, and what somebody still holds goes when
    nothing works any more: so no thing of the project is held here, and nobody is told."""
    global _kept
    _hooks.listener = _hooks.of_others = None
    heard.stops()
    _kept = Kept(_hooks.is_of_project)


def _hear_c_code() -> None:
    """The library notes from now on, and says why where it can't. Loaded only here, it is no cost
    of a process that runs no stage."""
    global _held, _notes, _why_deaf
    _notes, _why_deaf = None, _library.NO_LIBRARY
    if _library_path is None:
        return
    try:
        if _held is None:
            held = _library.loaded(_library_path)
            if _keep is not None:
                held.keep(_keep)
            _held = held
        _notes = _library.Notes(_held.begin(_scratch, _places))
    except OSError as error:
        _why_deaf = str(error)


class _Fork(threading.local):
    """The one that this thread makes, and in it that process itself."""

    number = ""


_fork = _Fork()


def _before_a_fork() -> None:
    told = _hooks.listener
    if isinstance(told, Seen):
        told.has_forked = True
        if _notes is not None:
            _fork.number = str(next(_forks))
            told.forks.add(_fork.number)
            _notes.is_forked()
    if _held is not None and _notes is not None and isinstance(told, Seen | _Forked):
        _held.note(b"K", "")  # the listener of the child, this one or `_in_a_fork`'s, hears Python


def _in_a_fork() -> None:
    told = _hooks.listener
    if isinstance(told, Seen):
        _hooks.listener = None
        if _held is not None and _notes is not None:
            forked = _Forked(_held)
            forked.is_here(_fork.number)  # before Python tells its hooks of anything
            _hooks.listener = forked
        _kept.is_in_a_fork()


def before_stages(root: str, scratch: str) -> None:
    """From now on until a stage begins, what is used counts for each later stage of the process: a
    library that is imported here reads its settings here. The host calls `pause` before it does
    something of its own, since of C code nobody can tell whose it is."""
    global _files, _dirs
    _files = _dirs = frozenset()
    _kept.begin()
    _start(root, scratch, ())
    if _running is not None:
        _running.is_between = True
        if _kept.left:
            _running.is_heard = True
            _kept.hears(is_between=True)
    _hooks.of_others = None


def begin(
    root: str,
    scratch: str,
    files: Iterable[str] = (),
    dirs: Iterable[str] = (),
    aside: Iterable[str] = (),
) -> None:
    """A stage begins. `files` and `dirs` are the absolute paths of what it declared, with each
    file of a declared directory: the host has their content. `aside` has the directories in which
    the host keeps its own things, and in `scratch` lie the notes of the stage."""
    global _files, _dirs
    before, handed = None if _ends_silent_time(root) else _settle(), list[Left]()
    if before is not None:  # what came before the first stage, or a stage that failed
        handed = _leave(before, ())
    _files, _dirs = frozenset(files), frozenset(dirs)
    _kept.begin()
    _start(root, scratch, aside)
    if _running is not None:
        _running.handed = handed
    _kept.hears()
    # What another thread reads before that, it can keep where nobody finds the change.
    _hooks.of_others = None


def _names(folder: str, kind: Callable[[os.DirEntry[str]], str] | None = None) -> dict[str, str]:
    """Each with what it is. Nobody is told of this look."""
    own = contextlib.nullcontext() if _held is None else _held.own_listing()
    try:
        with own, _hooks.quiet(), posix.scandir(folder) as entries:
            return {entry.name: (kind or _kind)(entry) for entry in entries}
    except OSError:
        return {}


def _stamp(at: os.stat_result) -> _Look:
    """What changes with each write of a file, by anybody, or with another one in its place: its
    inode, size, both times, and its device. The library notes them in this order."""
    return at.st_ino, at.st_size, at.st_mtime_ns, at.st_ctime_ns, at.st_dev


def _file_of(look: _Look) -> tuple[int, int]:
    return look[0], look[4]


def _look_of(numbers: Iterable[str]) -> _Look:
    """From the notes, which have each number with a sign."""
    inode, size, changed, moved, device = map(int, numbers)
    return inode % 2**64, size, changed, moved, device % 2**64


def _content_of(
    path: str, is_as_read: Callable[[os.stat_result], bool] | None = None
) -> str | None:
    """The sha256 of what is in this file now, as the engine gives it of a file; None where it is no
    regular file, holds more than `_FOUND_AT_MOST` bytes, or can't be read. Nobody is told of this
    read: it is the watch's own, inside a hook of Python. With `is_as_read`, also None where the
    file that it opened is not as the stage read it, or changed while it was read."""
    own = contextlib.nullcontext() if _held is None else _held.own_listing()
    try:
        with own, _hooks.quiet():
            handle = posix.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                at = posix.fstat(handle)
                if not stat.S_ISREG(at.st_mode) or at.st_size > _FOUND_AT_MOST:
                    return None
                if is_as_read is not None and not is_as_read(at):
                    return None
                digest = hashlib.sha256()
                while chunk := posix.read(handle, 1 << 20):
                    digest.update(chunk)
                if is_as_read is not None and _stamp(posix.fstat(handle)) != _stamp(at):
                    return None
                return digest.hexdigest()
            finally:
                posix.close(handle)
    except OSError:
        return None


# As the library notes them.
_KINDS = {"d": "dir", "l": "link", "f": "file"}


def _kind(entry: os.DirEntry[str]) -> str:
    if is_link(entry):
        return "link"
    return "dir" if is_dir(entry, follow_symlinks=False) else "file"


def missed_in(pickle: bytes) -> list[str]:
    """What the code of a stage takes and nobody compares, in words for `missed`. In the pickle the
    functions of the project have to be with their code."""
    return [_LINE] if any(name in pickle for name in _LINE_NAMES) else []


def _find_askers(path: str) -> None:
    """Not for the notes of the library, which are read when the stage is over."""
    if _hooks.listener is not None and not _places.is_installed(path + "/"):
        frame: types.FrameType | None = _hooks.caller(1)
        while frame is not None and frame.f_globals.get("__package__") == __package__:
            frame = frame.f_back  # how many of ours are on the way depends on what was asked
        _kept.asked_by(path, frame, _hooks.own)


def _start(root: str, scratch: str, aside: Iterable[str]) -> None:
    global _places, _running, _scratch, _threads_of_host
    _threads_of_host = _threads() - _threads_left
    _hooks.places = _places = places(root, [*aside, scratch])
    _scratch = scratch
    _running = seen = Seen()
    _hear_left(seen)
    if _started and _has_children():
        seen.unheard[_GOES_ON.format(", ".join(_started))] = None
    else:
        _started.clear()
        if unheard := _that_go_on():
            seen.unheard[_GOES_ON.format(", ".join(unheard))] = None
    _hear_c_code()
    _hooks.forget()
    _hooks.listener = seen


def _hear_left(seen: Seen) -> None:
    """The stage can have an answer of a process that an earlier one started and that goes on. So
    what such a process used since the last stage counts for this one."""
    global _left
    if not _left:
        return
    moment = min(notes.asked for notes in _left)
    _hear_notes(seen, _left)
    used = (*seen.reads, *seen.links, *seen.lists, *seen.before_python)
    seen.used_before = dict.fromkeys(used, moment)


def _hear_notes(seen: Seen, all_notes: list[_library.Notes]) -> None:
    global _left
    for notes in all_notes:
        try:
            _merge(seen, notes)
        except (OSError, ValueError) as error:
            seen.is_deaf = True
            seen.failed(error)
    if seen.forks:
        seen.unwatched(_hooks.FORKED, "it did not say that it can be heard")
    _left = [notes for notes in all_notes if notes.goes_on]


def _that_go_on() -> list[str]:
    """The programs that nobody hears and that an earlier stage left running."""
    for process, (_, began) in list(_unheard.items()):
        if _state(process)[2:] != (began,):
            del _unheard[process]
    return sorted({path for path, _ in _unheard.values()})


def _said_of(process: int | str, what: str) -> str:
    """What the kernel says of a process, each byte as one letter. It need not be text: the names of
    programs and files are anybody's bytes, and that of a process ends after 15, also in a letter."""
    with open(f"/proc/{process}/{what}", "rb") as file:
        return file.read().decode("latin-1")


def _state(process: int | str) -> tuple[str, ...]:
    """Its state, its parent and when it began. Nothing for one that is over."""
    try:
        with _hooks.quiet():
            # Its name is in brackets, and can hold one, a space or the end of a line
            said = _said_of(process, "stat").rpartition(")")[2].split()
    except OSError:
        return ()
    return () if not said or said[0] in {"Z", "X"} else (said[0], said[1], said[19])


def _has_children() -> bool:
    """Whether one goes on that nobody hears. One that is over and for which nobody waited does not,
    and that of `multiprocessing` that only keeps count of things reads no file."""
    try:
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    with _hooks.quiet():
        return any(map(_is_child, filter(str.isdigit, posix.listdir("/proc"))))


def _is_child(process: str) -> bool:
    if _state(process)[1:2] != (str(os.getpid()),) or _is_heard(process):
        return False
    try:
        return _hooks.KEEPS_COUNT not in _said_of(process, "cmdline")
    except OSError:
        return False


def _is_heard(process: str) -> bool:
    """Whether it has notes that the next stages hear."""
    if not _left:
        return False
    try:
        mapped = _said_of(process, "maps")
    except OSError:
        return False
    return any("/" + os.path.basename(notes.path) in mapped for notes in _left)


# So many notes stay before each process is asked for them.
_MANY_NOTES = 16
_most_notes = _MANY_NOTES


def _find_writers() -> None:
    """Where the kernel does not say whether somebody still has the notes of a stage, as on an
    overlay, each process is asked once many have stayed. It takes some milliseconds, so the next
    time is when twice as many are there as somebody has."""
    global _most_notes
    in_doubt = {os.path.basename(one.path): one for one in _left if one.is_in_doubt()}
    if len(in_doubt) < _most_notes:
        return
    with _hooks.quiet():
        had = set[str]()
        for process in filter(str.isdigit, posix.listdir("/proc")):
            try:
                mapped = _said_of(process, "maps")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError:
                if _can_be_of_a_stage(process):
                    had.update(in_doubt)
                    break
                continue
            had.update(name for name in _NOTES.findall(mapped) if name in in_doubt)
    for name in in_doubt.keys() - had:
        in_doubt[name].has_nobody()
    _most_notes = max(_MANY_NOTES, 2 * len(had))


_NOTES = re.compile(r"/([^/\n]+\.notes)")


def _can_be_of_a_stage(process: str) -> bool:
    """Whether it began after this process, for the same user. Only what root starts can go on for
    another one with what it had mapped."""
    its, own = _state(process), _state(os.getpid())
    if not its or int(its[2]) < int(own[2]):
        return False
    try:
        lines = _said_of(process, "status").split("\n")
    except OSError:
        return True
    users = [line.split()[1] for line in lines if line.startswith("Uid:")]
    return os.getuid() == 0 or users == [str(os.getuid())]


def pause() -> None:
    """The stage's own code is over. What the process does from here on is the host's."""
    if isinstance(_hooks.listener, Seen):
        # A thread that goes on can read something and leave it for a later stage
        _hooks.of_others = Seen(), threading.get_ident()
    if _hooks.listener is not None:
        _kept.pause(_hooks.own)
        if _running is not None:
            _running.ended = time.time_ns()
            _running.forgets_places()  # the host can tell it, and nobody hears that from here on
    _hooks.listener = None
    if _held is not None:
        _held.end()


def finish_stage(outs: Iterable[str] = (), looks_of: Iterable[str] = ()) -> Record:
    """What the stage used and did not declare. `outs` are the absolute paths of its outputs, and
    `looks_of` those of which the record's `looks` tells."""
    seen = _settle()
    if seen is None:
        raise RuntimeError("no stage has begun")
    given = tuple(os.path.join(out, "") for out in outs)
    with _taken_over(seen):
        _drop_listed(seen, given)
        _outlast_own_change(seen)
        record = _record(seen, given)
    for path in looks_of:
        if known := seen.looks.get(path):
            record["looks"][path] = None if _UNKNOWN in known else [*known]
    _leave(seen, given)
    _kept.is_over()
    return record


@contextlib.contextmanager
def _taken_over(seen: Seen) -> Iterator[None]:
    global _earlier
    before = _earlier
    if seen.takes:
        _earlier = Seen()
        for used in (before, *(one.used for one in seen.takes)):
            _earlier.take_over(used)
    try:
        yield
    finally:
        _earlier = before


# What each dictionary here gets goes to its end.
_CAN_COME_LATE = (
    *("reads", "links", "lists", "variables", "before_python", "missed", "unheard"),
    *("modules", "got", "given", "ways"),
)
_stages = 0  # that this process ran
_ended: tuple[tuple[Seen, collections.Counter[str]], ...] = ()
"""What heard the last stages, and the other threads after each, with how much of each was taken."""
_MOST_ENDED = 4


def _hear_late() -> None:
    """A thread that goes on can have begun to look in the stage before and put that down only now.
    What it found then can be in the hands of any later stage."""
    for live, counts in _ended:
        if any(len(getattr(live, what)) > counts[what] for what in _CAN_COME_LATE):
            late = live.beyond({what: counts[what] for what in _CAN_COME_LATE})
            counts.update({what: len(getattr(late, what)) for what in _CAN_COME_LATE})  # adds
            _find_modules(late)
            _find_unreachable(late)
            _find_ways(late)
            _earlier.take_over(late)


def _ends_silent_time(root: str) -> bool:
    """Ends the time between two stages, where nobody used anything in it, as in most: `_settle`
    would find nothing, and nothing of it would count for a later stage. False where there was
    something, or where nobody can tell, as when the notes of the library can't be read: then
    `_settle` ends it and says so."""
    global _running, _notes, _threads_left
    seen = _running
    if seen is None or not seen.is_between or _notes is None or _left or _kept.left:
        return False
    pause()
    if not (seen.is_silent() and _notes.are_silent(root)):
        return False
    try:
        os.unlink(_notes.path)
    except OSError:
        return False
    # Each that listened can still get what another thread looked at (`_hear_late`)
    _hear_late()
    _keep_ended(seen, collections.Counter())
    _threads_left = _threads() - _threads_of_host
    _running = _notes = None
    return True


def _keep_ended(live: Seen, counts: collections.Counter[str]) -> None:
    global _ended
    ended = [(live, counts)]
    if _hooks.of_others is not None and isinstance(others := _hooks.of_others[0], Seen):
        ended.append((others, collections.Counter()))
    _ended = (*_ended, *ended)[-_MOST_ENDED:]


def _settle() -> Seen | None:
    """Ends what goes on, and gives what was heard, with the notes of the library."""
    global _running, _notes, _stages
    pause()
    seen, _running = _running, None
    if seen is not None:
        _hear_late()
        live, seen = seen, seen.as_of_now()
        counts = {what: len(getattr(seen, what)) for what in _CAN_COME_LATE}
        _keep_ended(live, collections.Counter(counts))
        seen.takes = [*_kept.left] if seen.has_forked else _kept.taken()
        seen.takes += seen.handed
        seen.find_seen_before()
        _find_writers()
        _hear_notes(seen, [*_left, *([] if _notes is None else [_notes])])
        seen.find_behind_links(is_heard=_notes is not None)
        _find_searches(seen)
        _find_modules(seen)
        _find_unreachable(seen)
        if replaced := _hooks.replaced():
            seen.missed[_hooks.REPLACED.format(replaced)] = None
            seen.of_process.add(_hooks.REPLACED.format(replaced))
        if _notes is None:
            deaf = None if _library_path is None else _library.DEAF.format(_why_deaf)
            for unheard in filter(None, (deaf, _c_code.unheard())):
                seen.unheard[unheard] = None
                seen.of_process.add(unheard)
        elif _held is not None and not _held.hears_names:
            seen.unheard[_library.BY_NAME] = None
            seen.of_process.add(_library.BY_NAME)
        _stages += not seen.is_between
        _find_ways(seen)
        _find_ways_of_process(seen)
    _notes = None
    return seen


def _find_ways(seen: Seen) -> None:
    seen.ways.update(dict.fromkeys(_ways.of_texts([*seen.missed, *seen.unheard], _WAYS)))


def _find_ways_of_process(seen: Seen) -> None:
    """Those that are the same for whatever the process does now."""
    ways = seen.ways
    of_c_code = {_ways.c_code(owner) for owner in _c_code.owners()}
    ways.update(dict.fromkeys(of_c_code))
    ways["no-library" if _notes is None else "library"] = None
    if _notes is None and any(way.startswith(("c:", "program:")) for way in ways):
        ways[_ways.UNKNOWN] = None
    if _left or _unheard:
        ways["program-left"] = None
    if _stages > 1:
        ways["after-others"] = None
    if seen.changed():
        ways["changes"] = None
    if any(type(one) is zipimport.zipimporter for one in [*sys.path_importer_cache.values()]):
        ways["archive-on-path"] = None
    global _threads_left
    _threads_left = _threads() - _threads_of_host
    of_python = sum(isinstance(thread, int) for thread in _threads_left)
    if of_python:
        ways["thread-left"] = None
    if len(_threads_left) > 2 * of_python or not os.path.isdir(_TASKS):
        ways["c-thread-left"] = None


_TASKS = "/proc/self/task"
_threads_of_host: set[int | str] = set()
_threads_left: set[int | str] = set()
"""Of the stages of this process. Those of Python are here twice, as `_threads` has them."""


def _threads() -> set[int | str]:
    """Each by the number that the kernel gives it, as text, and those that Python knows by its
    number too. The one that asks is of the host."""
    with _hooks.quiet():
        try:
            of_kernel = posix.listdir(_TASKS)
        except OSError:  # not on Linux
            of_kernel = []
    return {*of_kernel, *sys._current_frames()}


def _find_searches(seen: Seen) -> None:
    """Whoever looked for a program, a shell too: how it was found is where `PATH` leads now."""
    names = {os.path.basename(path) for path in +seen.programs}
    seen.searched |= {name for name in names if seen.programs.get(on_path(name) or "", 0) > 0}
    places = os.environ.get("PATH", "").split(":")
    for path in list(seen.links):
        folder, _, name = path.rpartition("/")
        if name in seen.searched and folder in places:
            del seen.links[path]


def _find_modules(seen: Seen) -> None:
    for look, name in names_of_modules(seen.modules):
        path = f"{look[0]}/{name}"
        _kept.is_asked_as(*look, path)
        seen.links.setdefault(path)
        lists = seen.modules[look]
        is_nowhere = "/" not in name and all(one is not None and name not in one for one in lists)
        seen.found(path, _hooks.NOTHING if is_nowhere else _hooks.SOMETHING)
        if look[0] in seen.nowhere and path in seen.made and there(path, follow=False) is None:
            seen.absent.add(path)  # the stage made the place as well, and took both away
    if seen.modules:
        # Python asks once in a process whether a place for modules is there.
        for path in [whole(entry or ".") for entry in sys.path if isinstance(entry, str)]:
            if (at := there(path)) is None:
                seen.links.setdefault(path)
                is_nowhere = path in seen.nowhere
                seen.found(path, _hooks.NOTHING if is_nowhere else _hooks.SOMETHING)
            elif path in seen.nowhere and stat.S_ISDIR(at.st_mode):  # it came after Python asked
                seen.links.setdefault(path)
                seen.got[path] = _hooks.NOTHING


def _find_unreachable(seen: Seen) -> None:
    """At a path below a link to itself, or where a name is too long, nobody can look, so no look
    could tell whether something changed there. The last part of the way there that is something
    says it: nothing can be at the path while that part is what it is. A list that the stage got
    is what it ran on, whatever the way there is at its end: nobody looked at that way then."""
    absent = [path for path, what in seen.got.items() if what == _hooks.NOTHING]
    given = seen.given
    unlisted = [path for path in seen.lists if all(names is None for names in given.get(path, ()))]
    known = set[str]()  # directories to which the way leads
    for path in dict.fromkeys([*absent, *unlisted]):
        folder, _, name = path.rpartition("/")
        if folder in known and len(path) <= _MOST_LETTERS and path.isascii():
            continue
        if (way := _way_to(path)) is None:
            known.add(folder)
            continue
        for looks in (seen.reads, seen.links, seen.lists, seen.got):
            looks.pop(path, None)
        if way not in seen.links and way not in seen.reads:
            seen.links[way] = None
            at = there(way, follow=False)
            is_directory = at is not None and stat.S_ISDIR(at.st_mode)
            seen.found(way, _hooks.DIRECTORY if is_directory else _hooks.NOTHING)
        _kept.is_asked_as(folder, name, way)


_MOST_LETTERS = 255  # of a name in most file systems, each a byte


def _way_to(path: str) -> str | None:
    """The last part of the way that is something, or None where it can be looked at."""
    try:
        posix.lstat(path)
    except ValueError:  # no name has an empty byte
        pass
    except OSError as error:
        if error.errno not in (errno.ELOOP, errno.ENAMETOOLONG):
            return None
    else:
        return None
    way = ""
    for part in path.split("/")[1:]:  # from the top: a long text can have very many parts
        if there(f"{way}/{part}", follow=False) is None:
            break
        way += f"/{part}"
    return way or "/"


# -- the notes of the library ---------------------------------------------------------------------


def _merge(seen: Seen, notes: _library.Notes) -> None:
    found, lost = notes.read()
    if lost:
        seen.is_deaf = True
        seen.unheard[_library.LOST.format(lost)] = None
    programs = _Programs(seen)
    looks, lists, changed = [*seen.reads, *seen.links], [*seen.lists], seen.changed()
    read, compiled = dict[str, None](), set[tuple[str, str]]()
    for kind, text in found:
        if kind in "PXxSCUA":
            programs.hear(kind, text)
        elif kind == "L":
            seen.unheard[_library.OWN_CALLS.format(_places.short(normal(text)))] = None
        elif kind == "I":
            seen.unheard[_library.MODULES.format(text)] = None
        elif kind in "vf":
            if kind == "f" or not text.startswith(_OF_THE_SYSTEM):
                seen.variable(text, by_project=kind == "f")
        elif kind == "V":
            name, _, path = text.partition("\0")
            compiled.add((name, normal(path)))
        elif kind == "p":
            seen.search(text)
        elif kind == "E":
            seen.all_variables()
        elif kind == "N":
            seen.network(text or ())
        elif kind == "F":
            seen.failed(text)
        elif kind == "k":
            seen.forks.discard(text)
        elif kind == "M":
            seen.ways[text] = None
        elif kind == "e":
            seen.unheard[f"{text}: {_library.FAILED}"] = None
        elif kind == "n":
            folder, *entries = text.split("\0")[:-1]
            seen.had(normal(folder), {one[1:]: _KINDS[one[0]] for one in entries})
        elif kind == "H":
            seen.linked(*map(normal, text.split("\0")))
        elif kind == "R":
            name, path = map(normal, text.split("\0"))
            seen.led[name, path] = None
            read[path] = None
        elif kind == "W":
            path = normal(text.rpartition("\0")[2])
            seen.landed.add(path)
            if path not in seen.through:  # Python announced another one, or a forked process none
                _hear_path(seen, text[0], path)
        elif kind == "O":
            *look, path = text.split(" ", 5)
            _hear_path(seen, "r", path := normal(path), _look_of(look))
            read[path] = None
        elif kind == "c":
            if text == "?":
                seen.has_unknown_own = True
            else:
                seen.has_open(text[0], _look_of(text[1:].split()))
        elif kind == "Q":
            _hear_path(seen, text[0], normal(text[1:]), is_link=True)
        elif kind == "o":
            seen.may_as_told(normal(text[2:]), int(text[0]), is_given=text[1] == "1")
        else:
            path = normal(text)
            _hear_path(seen, kind, path)
            if kind == "r":
                read[path] = None
    programs.end()
    seen.asked_in(read, compiled)
    # Nobody knows whether Python looked there before the notes were written or after.
    since = seen.changed() - changed
    seen.own_seen.update(dict.fromkeys(since.intersection(looks), False))
    seen.own_listed.update({_folder(path) for path in since}.intersection(lists))


# What a look by C code or a program found, by the kind of its note.
_FOUND = {
    "s": _hooks.NOTHING,
    "l": _hooks.SOMETHING,
    "y": _hooks.DIRECTORY,
    "z": _hooks.FILE,
}


def _hear_path(
    seen: Seen, kind: str, path: str, look: _Look | None = None, *, is_link: bool = False
) -> None:
    """`is_link`: for a look at what is at the path itself, and not where a link there leads."""
    if _places.is_installed(path + "/"):
        return
    _kept.is_told(path)
    if path.endswith("-shm") and path[:-4] + "-wal" in seen.reads:
        seen.indexes.add(path)  # of what SQLite reads there, and readers write into it
        return
    if (
        path in seen.hollow
    ):  # Python said what SQLite reads, and here its own code is heard doing it
        if kind not in _FOUND:
            _hear_change(seen, kind, path, look)
            seen.hollow.add(path)
        return
    _hear_change(seen, kind, path, look, is_link=is_link)


def _hear_change(
    seen: Seen, kind: str, path: str, look: _Look | None = None, *, is_link: bool = False
) -> None:
    if kind in "wabmg":
        _hear_right(seen, kind, path)
        if path in seen.through:
            seen.through[path] = None
    if kind == "r":
        seen.read(path, look=look)
    elif kind == "u":
        seen.read_nothing(path)
    elif kind == "h":
        if path not in seen.wrote:
            seen.read(path)
    elif kind == "w":
        if _is_new(seen, path):  # what the stage's own process did with it came after
            seen.listed.discard(path)
        if path not in seen.wrote:
            seen.wrote.add(path)
            if path not in seen.reads:
                seen.made.add(path)
                if seen.got.get(path) == _hooks.NOTHING:
                    seen.absent.add(path)
                is_there = _is_new(seen, path) is False and path not in seen.removed
                if is_there and _folder(path) in seen.lists:
                    seen.listed.add(path)
    elif kind == "a":
        seen.append(path, is_log=False)
        if _is_new(seen, path):
            seen.made.add(path)
            seen.listed.discard(path)
    elif kind == "b":
        seen.read(path, is_to_change=True)
        seen.wrote.add(path)
    elif kind == "d" and _places.is_above(path):
        seen.missed[_ABOVE] = None
        for name in _LOOKED_FOR:
            seen.read(os.path.join(path, name))
    elif kind in ("d", "D"):  # who changed its names is known only once all notes are heard
        # D: a started Python's own code listed it, which counts as the stage's own listing does,
        # also above the project
        if path in seen.wrote and (behind := seen.behind(path)) is not None:
            _hear_change(seen, kind, behind)
        seen.lists.setdefault(path)
        seen.calm.pop(path, None)
        if seen.wrote or seen.folders or seen.removed:
            seen.own_listed.add(path)
        seen.untold[path] += 1
    elif kind == "m":
        seen.folders.add(path)
        if path not in seen.removed:
            seen.names.setdefault(path, {})
    elif kind == "g":
        seen.remove(path)
    elif kind == "t":
        seen.sets_rights(path)
    elif kind in "ij":  # j: where no name in the directory was that of the module
        seen.look_for(_folder(path), path.rpartition("/")[2], () if kind == "j" else None)
    else:
        what = _FOUND.get(kind, _hooks.SOMETHING)
        seen.ask(path, is_link=is_link, as_told=what)
        seen.found(path, what)
    if kind in "wabruh" and (path in seen.wrote or path in seen.removed):
        # C code or a program read or changed it, and its note comes only now: in which order that
        # was beside what Python heard, nobody knows
        seen.from_nothing.discard(path)
        seen.found_first[path] = None
    if kind in "su" and path in seen.made and there(path, follow=False) is None:
        seen.absent.add(path)  # nor whether that look was before the stage made the file


def _hear_right(seen: Seen, kind: str, path: str) -> None:
    """What a change that worked needed: to write what was there, or the directory of its name. Where
    nobody knows which, neither."""
    folder, is_new = _folder(path), _is_new(seen, path)
    if is_new is None and folder not in seen.names and not _is_newer(folder, seen.began):
        is_new = False  # nobody gave a name there since the begin
    if kind in "mg" or is_new:
        seen.may(folder, "write")
    elif is_new is False and path not in seen.removed:
        seen.may_write(path)


def _is_new(seen: Seen, path: str) -> bool | None:
    """Whether it was not there before the stage changed its directory, or None: not known."""
    names = seen.names.get(_folder(path))
    return None if names is None else path.rpartition("/")[2] not in names


class _Programs:
    """Which programs were started, and which of them said that they have the library."""

    def __init__(self, seen: Seen) -> None:
        self._seen = seen
        self._heard: set[int] = set()
        self._due: dict[int, str] = {}
        self._named: set[str] = set()
        self._shells: collections.Counter[int] = collections.Counter()  # that a process asked for
        self._children: collections.Counter[int] = collections.Counter()

    def hear(self, kind: str, text: str) -> None:
        number, _, what = text.partition(" ")
        if kind == "P":
            self._heard.add(int(number))
            self._due.pop(int(number), None)
            self._children[int(what)] += 1
        elif kind == "X":
            self._due[int(number)] = what
            self._start(what)
        elif kind == "x":
            self._due.pop(int(number), None)
            self._seen.programs[self._whole(what)] -= 1
        elif kind == "S":
            self._start(what)
            if int(number) not in self._heard:
                self._due[int(number)] = what
        elif kind == "C":
            self._shells[int(number)] += 1
        elif kind == "A":
            self._seen.unheard[_of_container(text.split("\x1f"))] = None
            self._seen.is_deaf = True
        else:
            path, _, why = text.partition(": ")
            self._named.add(path)
            if os.path.basename(path) not in _CONTAINERS:
                self._seen.unwatched(path, why)

    def _start(self, path: str) -> None:
        self._seen.runs(path)
        self._seen.programs[self._whole(path)] += 1

    def _whole(self, path: str) -> str:
        return normal(os.path.join(_places.root, path))

    def end(self) -> None:
        for path, count in self._seen.programs.items():
            if count > 0 and not _places.is_installed(path + "/"):
                self._seen.was_run(path)
        for process, path in self._due.items():
            if state := _state(process):
                _unheard[process] = path, state[2]
            if path not in self._named:
                self._seen.unwatched(path, "it did not say that it has the library")
        if any(self._children[number] < count for number, count in self._shells.items()):
            self._seen.unwatched("a shell", "it did not say that it has the library")


# What `docker` takes without a value, before its command and after `run`.
_ALONE = {"-D", "--debug", "--tls", "--tlsverify", "-v", "--version"}
_ALONE_IN_RUN = {
    "--detach",
    "--disable-content-trust",
    "--init",
    "--interactive",
    "--no-healthcheck",
    "--oom-kill-disable",
    "--privileged",
    "--publish-all",
    "--quiet",
    "--read-only",
    "--rm",
    "--sig-proxy",
    "--tty",
    "--use-api-socket",
}


def _of_container(words: list[str]) -> str:
    name = os.path.basename(words[0])
    command, rest = _first(words[1:], _ALONE)
    if command == "container":
        command, rest = _first(rest, set())
    if command in {"run", "create"}:
        image, _ = _first(rest, _ALONE_IN_RUN)
        return f"started {name} with image {image}; nobody watched what the container read"
    if command == "exec":
        inside, _ = _first(rest, _ALONE_IN_RUN)
        return f"started {name} in container {inside}; nobody watched what it read there"
    return _CONTAINER.format(f"{name} {command}".strip())


def _first(words: list[str], alone: set[str]) -> tuple[str, list[str]]:
    """The first word that is no option and no value of one, and what comes after it."""
    at = 0
    while at < len(words) and words[at].startswith("-"):
        word = words[at]
        is_cluster = word[1:2] != "-" and set(word[1:]) <= set("ditqP")
        at += 1 if word in alone or "=" in word or is_cluster else 2
    return (words[at], words[at + 1 :]) if at < len(words) else ("", [])


# -- the record -----------------------------------------------------------------------------------


_MANY = 100  # looks in one directory, from which on it pays to list it


def _drop_listed(seen: Seen, outs: tuple[str, ...]) -> None:
    """Forgets the looks by programs and C code that a list of the same directory answers too: each
    found what the list names, and no name there changed since before the stage. A program such as
    `find` looks at all that it lists, and each look costs time until the record leaves it out."""
    if len(seen.links) < _MANY:
        return
    counts, before = _Counts(seen, outs, _files), _earlier
    looks = collections.defaultdict[str, list[str]](list)
    for path in seen.links:
        looks[path.rpartition("/")[0]].append(path)
    known = {*(path for path, _ in seen.rights), *before.reads, *before.links, *before.unseen}
    for folder, paths in looks.items():
        if len(paths) < _MANY or folder not in seen.lists or folder in _dirs or not counts(folder):
            continue
        if _kept.is_kept(folder) is False:  # else it is left to the next stage where the looks are
            continue
        try:
            with _hooks.quiet():
                if stat_of(folder).st_mtime_ns >= seen.began - _TICK_NS:
                    continue
                with posix.scandir(folder) as entries:
                    names = {f"{folder}/{one.name}" for one in entries if _kind(one) != "link"}
        except OSError:
            continue
        for path in names.difference(known).intersection(paths):
            if seen.got.get(path) != _hooks.NOTHING and _kept.is_kept(path) is None:
                del seen.links[path]


def _is_declared(folder: str) -> bool:
    while folder and folder not in _dirs:
        folder = folder.rpartition("/")[0]
    return bool(folder)


def _outlast_own_change(seen: Seen) -> None:
    folders = {_folder(path) for path in seen.changed()} if _dirs else ()
    times = [
        at.st_ctime_ns
        for folder in folders
        if _is_declared(folder) and (at := there(folder)) is not None
    ]
    over = max(times, default=0) + _TICK_NS + _TICK_NS // 5
    if seen.ended < over:
        time.sleep(min(max(over - time.time_ns(), 0), 2 * _TICK_NS) / 1e9)
        seen.ended = time.time_ns()


def _unreached(seen: Seen, used: Set[str]) -> dict[str, list[str]]:
    before = _earlier
    asked = (before.importers.keys() | _kept.asked_for_imports()) & used
    if not asked or seen.has_forked:
        return {}
    found = dict[str, Set[str]]()
    for what in asked - seen.changed() - seen.named_in - before.named_in:
        by = [_kept.importers(what)] if seen.has(what) else []
        by += [before.importers.get(what, frozenset())] if before.has(what) else []
        if by and all(by):
            found[what] = frozenset[str]().union(*by)
    reached = _kept.reaches(frozenset[str]().union(*found.values())) if found else frozenset[str]()
    return {what: sorted(by) for what, by in sorted(found.items()) if reached.isdisjoint(by)}


def _record(seen: Seen, outs: tuple[str, ...]) -> Record:
    before = _earlier
    counts = _Counts(seen, outs, _files)
    short = _places.short
    temporary = functools.cache(_temporary)  # which takes time, and most stages need it not
    files, left, hollow = list[str](), list[str](), list[str]()
    for path in {**seen.reads, **before.reads}:
        if counts(path):
            is_changed = (
                path in seen.wrote
                or path in seen.removed
                or (seen.is_deaf and _is_newer(path, seen.began))
            )
            # A stage before it can have asked for more.
            is_hollow = all(path in one.hollow for one in (seen, before) if path in one.reads)
            if is_hollow and not (is_changed and _is_filled(path)):
                hollow.append(path)
                is_changed = False
            (left if is_changed else files).append(path)

    def is_kept_there(path: str) -> bool:
        # A cache that it made is read in its next run too, and a temporary file is not.
        is_ours = path.startswith(_places.root) and not temporary().startswith(_places.root)
        return is_ours or not path.startswith(temporary())

    gone = list[str]()
    for path in seen.again | seen.absent:
        is_kept = counts.outside_of_folders(path) and is_kept_there(path)
        if path in seen.from_nothing and path not in seen.absent:
            continue  # it made the file from nothing and then read its own: no input of it
        if path not in left and is_kept and os.path.isfile(path):
            left.append(path)
        elif path in seen.absent and is_kept and there(path, follow=False) is None:
            gone.append(path)
    replaced = {
        path for path in _replaced(seen) if counts.outside_of_folders(path) and is_kept_there(path)
    }
    files += replaced.difference(files)
    left = [path for path in left if path not in replaced]
    whole_files = {*files, *left}
    # A directory that did not go away as the stage removed it had something in it.
    full = {path: None for path in seen.removed if (at := there(path)) and stat.S_ISDIR(at.st_mode)}
    dirs = [
        path
        for path in {**seen.lists, **before.lists, **full}
        if path not in _dirs and counts(path)
    ]
    listed = set(dirs)
    links = [
        path
        for path in {**seen.links, **before.links}
        if path not in whole_files and path not in _dirs and counts(path)
        if path not in seen.folders  # of which only the list can count
        if not _places.root.startswith(os.path.join(path, ""))  # there, since the project is
        if not (listed & {path, _folder(path)} and _is_named(path))
        or _hooks.NOTHING in (seen.got.get(path), before.got.get(path))
        or _is_another(seen, path)
    ]
    links += gone
    # Below what it made it saw its own, but somebody else can have put something there since.
    links += [
        path
        for path in seen.links
        if seen.got.get(path) == _hooks.NOTHING and counts.is_in_folders(path)
        if path not in seen.absent and path not in seen.folders  # the stage itself makes these
        if is_kept_there(path) and there(path, follow=False) is None
    ]
    own_dirs = [
        path
        for path in seen.lists
        if path not in _dirs and counts.is_in_folders(path) and is_kept_there(path) and there(path)
        if not _is_emptied(seen, path)
    ]
    # It asked for one that was not there. Then its own output made it, so it is there in each run,
    # and the stage would see what others have in it.
    own_dirs += [
        path
        for path in seen.places
        if seen.got.get(path) == _hooks.NOTHING and path not in own_dirs and path not in listed
        if path not in _dirs and counts.outside_of_folders(path) and is_kept_there(path)
    ]
    made_in = collections.defaultdict[str, list[str]](list)
    if dirs or own_dirs:
        for path in sorted({*seen.made, *seen.folders}):
            folder, _, name = path.rpartition("/")
            is_own = path not in seen.listed or (path + "/").startswith(outs)
            if is_own and there(path, follow=False) is not None:
                made_in[folder or "/"].append(name)
    asked = {**seen.variables, **before.variables, "TZ": None}  # the C library reads `TZ` itself
    unreached = _unreached(seen, {*files, *links, *dirs, *(asked.keys() - _OF_A_SESSION)})
    own = {*seen.reads, *seen.links, *seen.lists, *seen.again}
    earlier_missed = [_BEFORE_IT.format(said) for said in before.missed if said not in seen.missed]
    known = {*own, *before.reads, *before.links, *before.lists, *asked}
    contents = {*seen.reads, *seen.again, *before.reads, *asked, *_files}
    others = (
        one for one, is_read in before.unseen.items() if one not in (contents if is_read else known)
    )
    earlier_unseen = list[str]()
    if unseen := list(itertools.islice(others, _NAMED + 1)):
        words = ", ".join(map(short, unseen[:_NAMED]))
        earlier_unseen.append(_LEFT_UNSEEN.format(words + " and others" * (len(unseen) > _NAMED)))
    earlier_missed += earlier_unseen
    missed = [*seen.missed, *earlier_missed]
    of_files = before.size() or before.before_python or before.unseen
    is_earlier = bool(of_files or before.missed or before.unheard)
    is_all_heard = not (seen.is_deaf or seen.missed or seen.unheard)
    is_all_heard &= not (before.missed or before.unheard)
    found_in = dict[str, str | None]()
    for path, names in _found_in(seen, dirs, own_dirs).items():
        own_names = set(made_in.get(path, ()))
        others = {name: kind for name, kind in (names or {}).items() if name not in own_names}
        found_in[path] = None if names is None else answer_of_names(others)
    listed_now = [path for path in (*dirs, *own_dirs) if path not in found_in]
    seen.since = {**before.since, **_as_of(seen, files, links, listed_now)}
    reached = {
        **_reached(seen, files),
        **dict.fromkeys(replaced, 0),
        **{path: 0 for path in links if _is_another(seen, path)},
    }
    for path, moment in reached.items():
        seen.since[path] = min(moment, before.since.get(path, moment))
    for path, moment in seen.used_before.items():
        seen.since[path] = min(moment, seen.since.get(path, moment))
    return {
        "files": sorted(map(short, files)),
        "hollow": sorted(map(short, hollow)),
        "links": sorted(map(short, links)),
        "itself": sorted(short(path) for path in {*files, *dirs} & (seen.itself | before.itself)),
        "dirs": sorted(map(short, dirs)),
        "before_python": sorted(
            short(path)
            for path in {**seen.before_python, **before.before_python}
            if path not in dirs and counts(path)
        ),
        "made_in": {short(path): made_in[path] for path in sorted(dirs) if path in made_in},
        "others_in": {short(path): made_in.get(path, []) for path in sorted(own_dirs)},
        "variables": sorted(asked.keys() - _OF_A_SESSION),
        "left": sorted(map(short, left)),
        "found_first": {
            short(path): found
            for path in sorted(left)
            if (found := seen.found_first.get(path)) is not None and path not in seen.absent
        },
        "searched": sorted(seen.searched | before.searched),
        "programs": list(+seen.programs),
        "missed": missed,
        "unheard": list({**seen.unheard, **before.unheard}),
        "earlier": sorted(short(path) for path in {*files, *links, *dirs} - own),
        "earlier_variables": sorted(
            before.variables.keys() - seen.variables.keys() - _OF_A_SESSION
        ),
        "earlier_searched": sorted(before.searched - seen.searched),
        "earlier_missed": earlier_missed,
        "earlier_unseen": earlier_unseen,
        "unreached": {short(what): by for what, by in unreached.items() if what[:1] == "/"},
        "unreached_variables": {what: by for what, by in unreached.items() if what[:1] != "/"},
        "missed_lines": [one for one in (_LINE, _BEFORE_IT.format(_LINE)) if one in missed],
        "of_project": sorted((seen.of_project | before.of_project) - _OF_A_SESSION),
        "named": sorted((seen.named_in | before.named_in) - _OF_A_SESSION),
        "began": seen.began,
        "ended": seen.ended,
        "as_of": {
            short(path): seen.since[path]
            for path in (*files, *left, *links, *dirs, *own_dirs)
            if path in seen.since
        },
        "got": {
            **{short(path): what for path, what in _got(seen, files, links)},
            **{short(path): None for path in left if path in seen.absent},
        },
        "dated": {
            short(path): seen.dated[path]
            for path in files
            if path in seen.dated and path not in before.reads
        },
        **_rights(seen, counts, temporary),
        "wrote_in": sorted({short(_folder(path)) for path in seen.changed()}),
        "found_in": {short(path): answer for path, answer in found_in.items()},
        "looks": {},
        **_own(seen, counts, is_all_heard=is_all_heard),
        "ways": _ways.said({*seen.ways, *before.ways, *(["earlier"] if is_earlier else [])}),
    }


class _Own(TypedDict):
    own_changed: list[str]
    own_seen: list[str]
    own_listed: list[str]
    own_lists: list[str] | None


def _own(seen: Seen, counts: _Counts, *, is_all_heard: bool) -> _Own:
    if not (seen.own_seen or seen.own_listed or seen.changed()):
        return {"own_changed": [], "own_seen": [], "own_listed": [], "own_lists": None}
    real = functools.cache(os.path.realpath)
    root = os.path.join(real(_places.root), "")

    def names(paths: Iterable[str]) -> list[str]:
        found = set[str]()
        for path in paths:
            for one in seen.one_file.get(path, (path,)):
                if counts.outside_of_folders(one):
                    folder = os.path.join(real(_folder(one)), "")
                    found.add((folder + one.rpartition("/")[2]).removeprefix(root))
        return sorted(found)

    changed = {path for path in seen.changed() if not _is_as_before(seen, path)}
    looks = {
        path
        for path, is_to_change in seen.own_seen.items()
        if not is_to_change or ((at := there(path)) is not None and at.st_size > 0)
    }
    # A list says which of its own names were there, and where the directory is its own, all of it.
    looks.update(path for path in changed if _folder(path) in seen.own_listed)
    only_made = seen.folders - seen.removed - seen.wrote
    return {
        "own_changed": sorted(
            [*names(changed - only_made), *(path + "/" for path in names(only_made))]
        ),
        "own_seen": names(looks),
        "own_listed": names(filter(seen.is_in_own, seen.own_listed)),
        "own_lists": _own_lists(seen, changed, root, real) if is_all_heard else None,
    }


_MOST_LISTS = 1000  # to find the real name of each takes time


def _own_lists(
    seen: Seen, changed: set[str], root: str, real: Callable[[str], str]
) -> list[str] | None:
    if not _dirs or not any(map(_is_declared, {_folder(path) for path in changed})):
        return None
    # What an earlier stage saw there, a module can have kept for this one.
    kept = {*_earlier.lists, *seen.before_python}
    lists = {*seen.lists, *seen.by_host, *kept}
    own = seen.changed()
    for folder, names in seen.calm.items():
        now = _names(folder).items()
        others = {
            name: kind for name, kind in now if name in names or f"{folder}/{name}" not in own
        }
        if folder not in kept and others == names:
            lists.discard(folder)
    if len(lists) > _MOST_LISTS:
        return None
    return sorted((real(path) + "/").removeprefix(root).rstrip("/") or "." for path in lists)


def _is_as_before(seen: Seen, path: str) -> bool:
    """Whether the stage opened the file to change it, and nobody has changed it since before the
    stage. Who reads a database opens it so, and makes empty files beside it. What was in one of
    these is in the database before it goes away, unless a program or another process took it."""
    if path in seen.hollow:
        is_alone = not seen.programs and not seen.has_forked
        if is_alone or _is_new(seen, path) is True:
            return not _is_filled(path)
    if path not in seen.wrote or path in seen.removed or path in seen.folders:
        return False
    found = there(path), there(path, follow=False)
    return all(one is not None and one.st_ctime_ns < seen.began - _TICK_NS for one in found)


def _may(path: str, right: str) -> bool:
    return may(path, _hooks.RIGHTS[right], effective_ids=True)


class _Rights(TypedDict):
    may: dict[str, dict[str, bool]]
    may_write: dict[str, bool]


def _temporary() -> str:
    """The directory for temporary files, which is another one in each session."""
    return os.path.join(os.path.realpath(tempfile.gettempdir()), "")


def _rights(seen: Seen, counts: _Counts, temporary: Callable[[], str]) -> _Rights:
    """What it made has the rights that it gets. Where the stage set them itself, those that it
    left count, and it finds them there in its next run. The host changes the directories of the
    declared outputs in any case, so of a directory it counts only where the stage did more. The
    one for temporary files is another one in each session."""

    def is_asked(path: str) -> bool:
        inside = path + "/"
        is_ours = inside.startswith(_places.root) and not temporary().startswith(_places.root)
        is_kept = is_ours or not inside.startswith(temporary())
        return is_kept and counts.outside_of_folders(path) and not counts.is_below(path)

    def now(path: str, right: str, then: bool) -> bool:
        return _may(path, right) if path in seen.sets else then

    may = collections.defaultdict[str, dict[str, bool]](dict)
    asked = {one: then for one, then in seen.rights.items() if is_asked(one[0])}
    if asked:
        used = {_folder(path) for path in seen.changed() if counts.outside_of_folders(path)}
        used |= seen.links.keys() | seen.programs.keys()
        for (path, right), then in sorted(asked.items()):
            if path in used:
                may[_places.short(path)][right] = now(path, right, then)
    opens = {path: then for path, then in seen.opens.items() if is_asked(path)}
    return {
        "may": dict(may),
        "may_write": {
            _places.short(path): now(path, "write", opens[path]) for path in sorted(opens)
        },
    }


# What a list gave: from `os.listdir` names alone, and kinds too from `os.scandir`.
Names = Sequence[_hooks.Name] | dict[str, str]


def _by_name(names: Names) -> dict[str, str | None]:
    if isinstance(names, dict):
        return dict[str, str | None](names)
    found = dict[str, str | None]()
    for one in names:
        if isinstance(one, str | bytes):
            found[os.fsdecode(one)] = None
        else:
            found[os.fsdecode(one.name)] = kind_of(one)
    return found


def _is_emptied(seen: Seen, path: str) -> bool:
    """Whether what others put into this directory goes before the stage makes it and looks."""
    while path and path not in seen.emptied:
        path = path.rpartition("/")[0]
    return path != ""


def _found_in(seen: Seen, dirs: list[str], own_dirs: list[str]) -> dict[str, dict[str, str] | None]:
    """The names that the stage was given in each of these that changed since then, or None where
    nothing was there. Of what it changed there itself, what is there now counts: it would see that
    again. And where the directory is its own, it is there in each run."""
    found = dict[str, dict[str, str] | None]()
    own = seen.changed() | seen.indexes if dirs or own_dirs else set[str]()
    makes = own.union(own_dirs)
    for path in (*dirs, *own_dirs):
        lists = [*_earlier.given.get(path, ()), *seen.given.get(path, ())]
        if path in seen.places and seen.got.get(path) == _hooks.NOTHING:
            lists.insert(0, ())
        at = there(path)
        began = min(seen.began, _earlier.since.get(path, seen.began))
        is_it = at is not None and seen.list_of.get(path) in (None, (at.st_ino, at.st_dev))
        if not lists or (at is not None and is_it and at.st_mtime_ns < began - _TICK_NS):
            continue
        is_gone = at is None and path not in makes
        kinds = _names(path, kind_of)
        of_now = {name: kind for name, kind in kinds.items() if f"{path}/{name}" in own}
        views = [
            None
            if names is None and path not in makes
            else {
                name: kind or kinds.get(name, "file")
                for name, kind in _by_name(names or ()).items()
                if f"{path}/{name}" not in own
            }
            | of_now
            for names in lists
        ]
        now = None if is_gone else kinds
        # Where it saw several lists, one that is not that of now: with that one it runs once more.
        others = [one for one in views if one != now]
        if not others and seen.untold[path] + _earlier.untold[path] > 0:
            continue
        found[path] = others[0] if others else now
        seen.given[path] = [found[path]]  # for the stages after it, which see what it made
    return found


def _got(seen: Seen, files: list[str], links: list[str]) -> Iterator[tuple[str, str | None]]:
    """Of a path that was read, only whether it was not there: else its content is the answer."""
    is_read = set(files)
    for path in (*files, *links):
        # A look of which nobody knows what it found can have found something else.
        looks = [one for one in (seen, _earlier) if path in one.links or path in one.reads]
        found = {
            _hooks.NOTHING if one.found_nothing(path) else one.got.get(path, _hooks.SOMETHING)
            for one in looks
        }
        if len(found) != 1:
            continue
        what = found.pop()
        try:
            now = posix.lstat(path)
        except FileNotFoundError:
            now = None
        except OSError:  # such as a path through a file, where nothing is there for another reason
            continue
        if what == _hooks.NOTHING and now is not None and stat.S_ISLNK(now.st_mode):
            # Whoever follows it finds nothing too. A link of now can have come after the look.
            if now.st_ctime_ns < seen.began - _TICK_NS and there(path) is None:
                yield path, "nowhere"
        elif what == _hooks.NOTHING:
            yield path, None
        elif now is not None and path not in is_read:
            began = min(seen.began, _earlier.since.get(path, seen.began))
            is_directory = stat.S_ISDIR(now.st_mode)
            kind = _hooks.DIRECTORY if is_directory else _hooks.FILE
            # What nobody changed since then was at this place when a program or C code looked.
            is_older = what == _hooks.SOMETHING and now.st_ctime_ns < began - _TICK_NS
            if what in (now.st_ino, kind) or is_older:
                if is_directory or stat.S_ISREG(now.st_mode):
                    yield path, "directory" if is_directory else "file"


def _is_named(path: str) -> bool:
    """Whether a list of the names in its directory, or in it, says all of it: that it is there, and
    what it is. Where a link points is not in there."""
    found = there(path, follow=False)
    return found is not None and not stat.S_ISLNK(found.st_mode)


def _as_of(
    seen: Seen, files: Iterable[str], links: Iterable[str], dirs: Iterable[str]
) -> dict[str, int]:
    """Where the stage changed the names in a directory itself, and nobody else did."""
    found = dict[str, int]()
    absent = collections.defaultdict[str, list[str]](list)
    for path in (*files, *links):
        if _folder(path) in seen.names and there(path, follow=False) is None:
            absent[_folder(path)].append(path)
    for folder in seen.names:
        asked = [*absent[folder], *([folder] if folder in dirs else [])]
        if asked and (moment := _when_as_seen(seen, folder)):
            found |= dict.fromkeys(asked, moment)
    return {path: moment for path, moment in found.items() if path not in _earlier.since}


def _when_as_seen(seen: Seen, folder: str) -> int | None:
    """A moment at which the names there were those that the stage saw, and from which on a change
    shows in the time of the directory."""
    before = there(folder)
    if seen.names[folder] is None or before is None:
        return None
    time.sleep(max(0, before.st_mtime_ns + _TICK_NS - time.time_ns()) / 1e9)
    moment = time.time_ns()
    is_same = seen.has_names_of_begin(folder)
    after = there(folder)
    is_still = after is not None and after.st_mtime_ns == before.st_mtime_ns
    return moment if is_same and is_still else None


def _replaced(seen: Seen) -> Iterator[str]:
    """What the stage wrote and then read by the same name, where the file that it read was none of
    its own: somebody else put it there meanwhile. Where a program or C code read or wrote it too,
    it can have read one from before the stage, and only a later one counts."""
    for path in seen.again:
        for look in seen.looks.get(path, ()):
            if seen.is_of_others(look):
                if path in seen.from_nothing or look[3] >= seen.began - _TICK_NS:
                    yield path


def _is_another(seen: Seen, path: str) -> bool:
    """Whether a look of Python found another thing than the one that is there now."""
    found = seen.got.get(path, _hooks.SOMETHING)
    ats = (there(path, follow=is_followed) for is_followed in (True, False))
    return found > _hooks.NOTHING and all(at is None or at.st_ino != found for at in ats)


def _reached(seen: Seen, files: list[str]) -> dict[str, int]:
    """Of each of these of which nobody can tell by `began` whether what is there now is what the
    stage read: a moment from which on it is, or 0 where it is not. What it read is known by how the
    file looked then, whatever became of the way there. In a place that the stage changed itself,
    that has to be its own work: else somebody else wrote it, and the next run writes it anew."""
    looks = {path: [*seen.looks.get(path, (_UNKNOWN,))] for path in files}
    files = [
        path
        for path, known in looks.items()
        if _UNKNOWN not in known and known != [_GONE] and path not in seen.hollow
    ]
    moved, before = dict[str, int](), seen.began - _TICK_NS
    late = {path: moved[path] for path in files if _last_move(path, moved) >= before}
    if late:
        wait = max(late.values()) + _TICK_NS + _TICK_NS // 5 - time.time_ns()
        time.sleep(min(max(wait, 0), 2 * _TICK_NS) / 1e9)
    moment = time.time_ns()
    is_in_own = _own_places(seen)
    found = dict[str, int]()
    for path in files:
        known = looks[path]
        now = _GONE if (at := there(path)) is None else _stamp(at)
        is_one_file = len({_file_of(look) for look in (now, *known)}) == 1
        is_own = is_one_file and all(map(seen.is_own_work, (now, *known)))
        if is_own or (known == [now] and not is_in_own(path)):
            if path in late and seen.got.get(path, _hooks.FILE) in (_hooks.FILE, now[0]):
                found[path] = moment
        elif known != [now] or seen.is_of_others(now):
            found[path] = 0
    return found


def _own_places(seen: Seen) -> Callable[[str], bool]:
    """Whether a path leads to what the stage changed itself, or below that."""

    @functools.cache
    def real(path: str) -> str:
        return os.path.realpath(path)

    def place_of(path: str) -> str:
        return f"{real(_folder(path))}/{path.rpartition('/')[2]}"

    @functools.cache
    def is_own(place: str) -> bool:
        return place in own or (bool(place) and is_own(place.rpartition("/")[0]))

    own = set(map(place_of, seen.changed()))
    return lambda path: bool(own) and is_own(real(path) if _is_a_link(path) else place_of(path))


def _last_move(path: str, moved: dict[str, int]) -> int:
    """When what is at this path or on the way there was changed or moved last. A new name in a
    directory moves both of its times alike, and is neither. `moved` keeps the answers."""
    if path in moved:
        return moved[path]
    moved[path] = 0  # for the root, and for links that lead in a circle
    ways = [folder := os.path.dirname(path)]
    try:
        at = stat_of(path, follow_symlinks=False)
        if stat.S_ISLNK(at.st_mode):
            ways.append(os.path.join(folder, link_of(path)))
    except OSError:
        moved[path] = sys.maxsize
        return sys.maxsize
    has_new_names = stat.S_ISDIR(at.st_mode) and at.st_ctime_ns == at.st_mtime_ns
    last = 0 if has_new_names else at.st_ctime_ns
    moved[path] = max(last, *(_last_move(way, moved) for way in ways))
    return moved[path]


class _Counts:
    """Whether a path is one that the user could declare."""

    def __init__(self, seen: Seen, outs: tuple[str, ...], files: frozenset[str]) -> None:
        self._made, self._folders, self._outs = seen.made, seen.folders, outs
        self._before = seen.before
        self._files = files

    def outside_of_folders(self, path: str) -> bool:
        inside = path + "/"
        return not (
            path in self._files
            or inside.startswith(self._outs)
            or _places.is_installed(inside)
            or "/__pycache__/" in inside
        )

    def __call__(self, path: str) -> bool:
        return self._is_there_for_others(path) and not self.is_below(path)

    def is_in_folders(self, path: str) -> bool:
        """Whether the user could declare it, had the stage not made the directory itself."""
        return self._is_there_for_others(path) and self.is_below(path)

    def _is_there_for_others(self, path: str) -> bool:
        return path not in self._made and self.outside_of_folders(path)

    def is_below(self, path: str) -> bool:
        while self._folders and path and path not in self._before:
            if path in self._folders:
                return True
            path = path.rpartition("/")[0]
        return False


def _is_of_others(address: object, began: int) -> bool:
    """Whether another program made this Unix socket. One without a file, whose name begins with
    an empty byte (from a forked process an `@`), says nothing about that, as a port does not."""
    if not isinstance(address, str | bytes):
        return False
    if (name := os.fsdecode(address))[:1] in ("\0", "@"):
        return True
    path = whole(name)
    process = sys.modules.get("multiprocessing.process")
    of_python = process.current_process()._config.get("tempdir") if process else None
    is_own = of_python is not None and path.startswith(os.path.join(of_python, ""))
    return not is_own and there(path) is not None and not _is_newer(path, began)


def _is_filled(path: str) -> bool:
    found = there(path)
    return found is not None and found.st_size > 0


def _is_newer(path: str, moment: int) -> bool:
    found = there(path)
    return found is not None and found.st_ctime_ns >= moment - _TICK_NS


def _leave(seen: Seen, outs: tuple[str, ...]) -> list[Left]:
    """What of it counts for the stages that come after this one in its process, what it declared
    too. What a library asked for is not known to be left, so its variables count in any case.
    Gives what is for the next stage alone: of the time between two, the host has what it got."""
    global _earlier
    counts = _Counts(seen, outs, frozenset())
    of_libraries = seen.variables.keys() - seen.of_project - seen.named_in
    for name in of_libraries:
        _earlier.comes_from(name, frozenset())
    _earlier.variables.update(dict.fromkeys(of_libraries))
    used = _Used(
        [(what, list(filter(counts, getattr(seen, what)))) for what in ("reads", "links", "lists")],
        [name for name in seen.variables if name not in of_libraries],
        [one for one in seen.missed if one not in seen.of_process],
        [one for one in seen.unheard if one not in seen.of_process],
    )
    is_any = any(paths for _, paths in used.paths) or used.asked or seen.before_python
    if not (is_any or seen.searched or used.missed or used.unheard or _files or _dirs):
        if not seen.takes:
            return []
    # A module of the project can have got all that the stage had, the values of the host too.
    is_unheard = seen.is_between and not seen.is_heard
    by_name = None if is_unheard else _kept.leaves(seen.set_by_project, is_between=seen.is_between)
    is_some = by_name is None or _kept.is_library_other()
    # An import can have handed what it read to a library or to Python itself, where nobody sees it.
    new = _kept.names_of_new()
    if is_some or new:  # what it got by a name it can have left where it needs none
        for one in seen.takes:
            _earlier.take_over(one.used)
        _kept.left[:] = [one for one in _kept.left if one not in seen.takes]
    if by_name is None:
        _put_all(_earlier, seen, used)
        return []
    handed, before = list[Left](), len(_kept.left)
    is_unknown_left = is_some or bool(new) or _kept.is_library_other(is_unknown=True)

    def is_left(path: str) -> bool:
        if (is_kept := _kept.is_kept(path)) is not None:
            return is_kept
        return is_unknown_left and path not in _files and path not in _dirs

    def left_by(what: str) -> Set[str]:
        return _kept.importers(what, is_left=True)

    _put(_earlier, seen, used.paths, is_left, left_by)
    if is_some:
        _put_more(_earlier, seen, used)
    elif new:
        asked = [one for one in used.asked if _kept.is_for_import(one)]
        _put_more(_earlier, seen, used._replace(asked=asked), left_by)
    if not is_some:
        _earlier.unseen.update(dict.fromkeys(used.asked, False))
    names, things = by_name
    if any(by_name) or seen.is_between:
        own = Seen()
        _put_all(own, seen, used)
        for one in seen.takes:
            own.take_over(one.used)
        if any(by_name):  # such a module can have taken something of that as it was imported
            _kept.left.append(Left(names | new, things, own))
        if seen.is_between:
            handed.append(Left(set(), set(), own))
    for _ in range(len(_kept.left) - before):
        paths = sum(one.used.size() for one in _kept.left)
        if len(_kept.left) <= _MOST_LEFT and (paths <= _MOST_PATHS or len(_kept.left) < 2):
            break
        first, second = _kept.left[:2]
        first.used.take_over(second.used)
        _kept.left[:2] = [
            Left(first.names | second.names, first.things | second.things, first.used)
        ]
    return handed


# Where more modules asked for the same as they were imported, it counts for each stage.
_MOST_IMPORTERS = 100
# Of those that left something by a name: each costs time at the end of each stage, and memory.
_MOST_LEFT, _MOST_PATHS = 100, 200_000


type Paths = list[tuple[str, list[str]]]


class _Used(NamedTuple):
    """Of what a stage used, what can count for a later one."""

    paths: Paths
    asked: list[str]
    missed: list[str]
    unheard: list[str]


def _put(
    earlier: Seen,
    seen: Seen,
    paths: Paths,
    is_left: Callable[[str], bool | None],
    importers: Callable[[str], Set[str]],
) -> None:
    """Of what is not left, `earlier` has only the names, but for what the stage declared."""
    for what, counted in paths:
        found, left = getattr(seen, what), getattr(earlier, what)
        for path in counted:
            if is_left(path):
                earlier.comes_from(path, importers(path))
                if found is seen.reads and path in seen.hollow and path not in left:
                    earlier.hollow.add(path)
                elif found is seen.reads and path not in seen.hollow:
                    earlier.hollow.discard(path)
                left[path] = None
                if path in seen.itself:
                    earlier.itself.add(path)
                earlier.ways.update(seen.ways)
                earlier.found(path, seen.got.get(path, _hooks.SOMETHING))
                earlier.since.setdefault(path, seen.since.get(path, seen.began))
                if found is seen.lists:
                    earlier.given.setdefault(path, seen.given.get(path, []))
                    earlier.untold[path] += seen.untold[path]
            elif path not in _files and path not in _dirs:
                earlier.unseen[path] = found is seen.reads


def _put_all(earlier: Seen, seen: Seen, used: _Used) -> None:
    _put(earlier, seen, used.paths, lambda path: True, _kept.importers)
    for given, left in ((_files, earlier.reads), (_dirs, earlier.lists)):
        left.update(dict.fromkeys(given))
        for path in given:
            earlier.importers.pop(path, None)
            earlier.since.setdefault(path, seen.began)
    _put_more(earlier, seen, used)


def _put_more(
    earlier: Seen, seen: Seen, used: _Used, importers: Callable[[str], Set[str]] | None = None
) -> None:
    for name in used.asked:
        earlier.comes_from(name, (importers or _kept.importers)(name))
    earlier.ways.update(seen.ways)
    earlier.before_python.update(seen.before_python)
    earlier.variables.update(dict.fromkeys(used.asked))
    earlier.of_project |= seen.of_project
    earlier.named_in |= seen.named_in
    earlier.searched |= seen.searched
    earlier.missed.update(dict.fromkeys(used.missed))
    earlier.unheard.update(dict.fromkeys(used.unheard))
