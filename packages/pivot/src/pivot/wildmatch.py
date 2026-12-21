"""git's wildmatch (``wildmatch.c``, git 2.52) and the pattern matchers ``dir.c`` builds on it
(``match_basename``, ``match_pathname``), on bytes, as ``ignore`` matches a ``.pivotignore``
line: a pattern is compiled once (``compile_pattern``), then matched by ``name_matcher`` or
``path_matcher``, which run ``_dowild`` itself, not a regular expression."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable


# The bytes git's ``is_glob_special`` names: a literal prefix ends at the first of them.
_GLOB_SPECIAL = b"*?[\\"

# A line with more runs of "*" that recurse than this is not matched as git would (``ignore``'s
# module docstring says how): each is one level of recursion in ``_dowild``, and Python's
# recursion limit is far below what git's C stack allows.
MAX_STAR_RUNS = 256


def literal_length(pattern: bytes, start: int = 0) -> int:
    """git's ``simple_length``: the index of the first of ``*?[\\`` at or after ``start``."""
    for index in range(start, len(pattern)):
        if pattern[index] in _GLOB_SPECIAL:
            return index
    return len(pattern)


def name_matcher(body: bytes, classes: dict[int, _Class]) -> Callable[[bytes], bool]:
    """git's ``match_basename``, for a pattern with no ``/``: a pattern with no wildcard is
    compared whole, ``*`` and a literal tail is a suffix test (``PATTERN_FLAG_ENDSWITH``), and
    any other pattern is wildmatch without ``WM_PATHNAME``."""
    if literal_length(body) == len(body):
        return lambda name: name == body
    if body[0] == 0x2A and literal_length(body, 1) == len(body):
        tail = body[1:]
        return lambda name: name.endswith(tail)
    return lambda name: _dowild(body, classes, 0, name, 0, False) == _WM_MATCH


def path_matcher(body: bytes, classes: dict[int, _Class]) -> Callable[[bytes], bool]:
    """git's ``match_pathname``, for a pattern holding a ``/`` (its leading ``/`` already
    dropped), against a path from the project root.

    The literal prefix (up to the first of ``*?[\\``) is compared as is, and wildmatch with
    ``WM_PATHNAME`` sees the rest and the prefix's last byte, as git 2.52 gives it (git commit
    1940a02dc1, "match_pathname(): give fnmatch one char of prefix context"): so a ``**`` right
    after a byte that is not ``/`` starts no whole component, and ``foo**/bar`` does not name
    ``foobar``. Before 2.52, git gave wildmatch no byte of the prefix, and that ``**`` spanned
    directories.
    """
    literal = literal_length(body)
    if literal == len(body):
        return lambda path: path == body
    prefix = body[:literal]
    start = wildmatch_start(literal)
    return lambda path: (
        path.startswith(prefix) and _dowild(body, classes, start, path, start, True) == _WM_MATCH
    )


def wildmatch_start(literal: int) -> int:
    """Where git 2.52's ``match_pathname`` starts wildmatch in a pattern whose literal prefix is
    ``literal`` bytes long: at the prefix's last byte, so it sees where its components start."""
    return literal - 1 if literal else 0


class _Class(NamedTuple):
    """A ``[...]`` class of a wildmatch pattern: the bytes it names, whether it is negated, and
    the index of its closing ``]``."""

    members: frozenset[int]
    negated: bool
    end: int


def compile_pattern(pattern: bytes) -> tuple[dict[int, _Class], list[tuple[int, int]]] | None:
    """The classes of a wildmatch pattern by the index of their ``[``, and the span of each of
    its runs of ``*``; or None when git never matches it: a lone trailing backslash, or a class
    that is unclosed or names an unknown ``[:name:]``.

    A match has to pass every element of the pattern, so wildmatch gives up on such a pattern
    (``WM_ABORT_ALL``) wherever it reaches the element, and nothing can match it. A class's
    members do not depend on the byte it is tested against, so each is read once here, as
    ``dowild`` reads it.
    """
    classes = dict[int, _Class]()
    star_runs = list[tuple[int, int]]()
    index = 0
    size = len(pattern)
    while index < size:
        byte = pattern[index]
        if byte == 0x5C:  # "\"
            if index + 1 >= size:
                return None
            index += 2
        elif byte == 0x5B:  # "["
            compiled = compile_class(pattern, index)
            if compiled is None:
                return None
            classes[index] = compiled
            index = compiled.end + 1
        elif byte == 0x2A:  # "*"
            run_start = index
            while index < size and pattern[index] == 0x2A:
                index += 1
            star_runs.append((run_start, index))
        else:
            index += 1
    return classes, star_runs


def recursing_runs(
    pattern: bytes, star_runs: list[tuple[int, int]], start: int, pathname: bool
) -> int:
    """How many of ``pattern``'s runs of ``*`` make ``_dowild`` recurse when it starts at
    ``start``, which bounds the depth of its recursion: each nested call starts after a later
    run.

    A run at the end of the pattern returns at once. With ``WM_PATHNAME``, a run that is not a
    whole ``**`` component and is followed by ``/`` jumps to the next ``/`` in the text. Every
    other run tries the rest of the pattern at each place in the text (a whole ``**/`` also
    tries matching no directory), one level deeper.
    """
    size = len(pattern)
    count = 0
    for run_start, run_end in star_runs:
        if run_end >= size:
            continue
        if pathname:
            after = pattern[run_end]
            whole = (
                run_end - run_start >= 2
                and (run_start == start or pattern[run_start - 1] == 0x2F)
                and (
                    after == 0x2F
                    or (after == 0x5C and run_end + 1 < size and pattern[run_end + 1] == 0x2F)
                )
            )
            if not whole and after == 0x2F:
                continue
        count += 1
    return count


# git's ASCII character classes (``sane_ctype``), as wildmatch's ``[:name:]`` tests them.
_ALNUM = frozenset(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_GRAPH = frozenset(range(0x21, 0x7F))
_CTYPE_CLASSES = {
    b"alnum": _ALNUM,
    b"alpha": frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"),
    b"blank": frozenset(b" \t"),
    b"cntrl": frozenset([*range(0x20), 0x7F]),
    b"digit": frozenset(b"0123456789"),
    b"graph": _GRAPH,
    b"lower": frozenset(b"abcdefghijklmnopqrstuvwxyz"),
    b"print": frozenset(range(0x20, 0x7F)),
    b"punct": _GRAPH - _ALNUM,
    b"space": frozenset(b" \t\n\r"),  # not \v or \f: git's isspace is not C's
    b"upper": frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    b"xdigit": frozenset(b"0123456789ABCDEFabcdef"),
}


def compile_class(pattern: bytes, start: int) -> _Class | None:
    """The ``[...]`` class at ``pattern[start]``, read as ``dowild``'s ``case '['`` reads it, or
    None where it gives up (an unclosed class, an unknown ``[:name:]``).

    A leading ``!`` or ``^`` negates it, its first byte is a member even when it is ``]``,
    ``a-z`` is a range of bytes, a backslash makes the next byte a member, and ``[`` not
    followed by ``:name:]`` is a member like any other byte.
    """
    size = len(pattern)
    p = start + 1
    p_ch = pattern[p] if p < size else 0
    if p_ch == 0x5E:  # "^" is "!"
        p_ch = 0x21
    negated = p_ch == 0x21
    if negated:
        p += 1
        p_ch = pattern[p] if p < size else 0
    members = set[int]()
    prev_ch = 0
    while True:
        if p_ch == 0:
            return None
        if p_ch == 0x5C:  # "\"
            p += 1
            p_ch = pattern[p] if p < size else 0
            if p_ch == 0:
                return None
            members.add(p_ch)
        elif p_ch == 0x2D and prev_ch and p + 1 < size and pattern[p + 1] != 0x5D:  # "a-z"
            p += 1
            p_ch = pattern[p]
            if p_ch == 0x5C:
                p += 1
                p_ch = pattern[p] if p < size else 0
                if p_ch == 0:
                    return None
            members.update(range(prev_ch, p_ch + 1))
            p_ch = 0  # the next byte starts no range
        elif p_ch == 0x5B and p + 1 < size and pattern[p + 1] == 0x3A:  # "[:"
            name_start = p + 2
            close = pattern.find(b"]", name_start)
            if close == -1:
                return None
            if close - name_start - 1 < 0 or pattern[close - 1] != 0x3A:
                members.add(0x5B)  # no ":]": the "[" is a member, and ":" is read next
            else:
                named = _CTYPE_CLASSES.get(pattern[name_start : close - 1])
                if named is None:
                    return None
                members.update(named)
                p = close
                p_ch = 0
        else:
            members.add(p_ch)
        prev_ch = p_ch
        p += 1
        p_ch = pattern[p] if p < size else 0
        if p_ch == 0x5D:  # "]"
            return _Class(frozenset(members), negated, p)


# wildmatch's results: a match, no match here, or no match anywhere a "*" (or, only past a
# "/", a "**") further out could try.
_WM_MATCH = 0
_WM_NOMATCH = 1
_WM_ABORT_ALL = -1
_WM_ABORT_TO_STARSTAR = -2


def _dowild(
    pattern: bytes, classes: dict[int, _Class], start: int, text: bytes, t: int, pathname: bool
) -> int:
    """git's ``dowild`` (wildmatch.c, git 2.52, as in 2.43 but for a refactor), line for line:
    ``pattern[start:]`` against ``text[t:]``, with ``WM_PATHNAME`` when ``pathname``.

    Its abort results are what keep it fast: a ``*`` that cannot match by taking the rest of the
    text tells every ``*`` further out to stop (``WM_ABORT_ALL``), so no pattern backtracks
    through every way of splitting the text, as a regular expression would. Each nested call
    starts after a later run of ``*``, so the depth is at most the pattern's runs that recurse
    (``recursing_runs``, at most ``MAX_STAR_RUNS``).
    """
    p = start
    size = len(pattern)
    end = len(text)
    while p < size:
        p_ch = pattern[p]
        t_ch = text[t] if t < end else 0
        if t_ch == 0 and p_ch != 0x2A:
            return _WM_ABORT_ALL
        if p_ch == 0x5C:  # "\": the next byte is literal
            p += 1
            if p >= size or t_ch != pattern[p]:
                return _WM_NOMATCH
        elif p_ch == 0x3F:  # "?": any byte but "/"
            if pathname and t_ch == 0x2F:
                return _WM_NOMATCH
        elif p_ch == 0x5B:  # "["
            members, negated, close = classes[p]
            if (t_ch in members) == negated or (pathname and t_ch == 0x2F):
                return _WM_NOMATCH
            p = close
        elif p_ch == 0x2A:  # "*"
            p += 1
            if p < size and pattern[p] == 0x2A:
                prev_p = p
                p += 1
                while p < size and pattern[p] == 0x2A:
                    p += 1
                if not pathname:
                    match_slash = True  # without WM_PATHNAME, "*" is "**"
                elif (prev_p - start < 2 or pattern[prev_p - 2] == 0x2F) and (
                    p >= size
                    or pattern[p] == 0x2F
                    or (pattern[p] == 0x5C and p + 1 < size and pattern[p + 1] == 0x2F)
                ):
                    # A whole "**" component: "**/" first tries matching no directory at all
                    if (
                        p < size
                        and pattern[p] == 0x2F
                        and _dowild(pattern, classes, p + 1, text, t, pathname) == _WM_MATCH
                    ):
                        return _WM_MATCH
                    match_slash = True
                else:
                    match_slash = False
            else:
                match_slash = not pathname
            if p >= size:
                # A trailing "**" matches everything; a trailing "*" only what holds no "/"
                if not match_slash and text.find(b"/", t) != -1:
                    return _WM_ABORT_TO_STARSTAR
                return _WM_MATCH
            if not match_slash and pattern[p] == 0x2F:
                # One "*" and then "/" matches the rest of this directory's name
                slash = text.find(b"/", t)
                if slash == -1:
                    return _WM_ABORT_ALL
                t = slash
            else:
                while True:
                    if t_ch == 0:
                        break
                    if pattern[p] not in _GLOB_SPECIAL:
                        # The text up to the next byte the literal after "*" names is the "*"'s
                        p_ch = pattern[p]
                        while True:
                            t_ch = text[t] if t < end else 0
                            if t_ch in (0, p_ch) or (not match_slash and t_ch == 0x2F):
                                break
                            t += 1
                        if t_ch != p_ch:
                            return _WM_ABORT_ALL if match_slash else _WM_ABORT_TO_STARSTAR
                    matched = _dowild(pattern, classes, p, text, t, pathname)
                    if matched != _WM_NOMATCH:
                        if not match_slash or matched != _WM_ABORT_TO_STARSTAR:
                            return matched
                    elif not match_slash and t_ch == 0x2F:
                        return _WM_ABORT_TO_STARSTAR
                    t += 1
                    t_ch = text[t] if t < end else 0
                return _WM_ABORT_ALL
        elif t_ch != p_ch:
            return _WM_NOMATCH
        p += 1
        t += 1
    return _WM_NOMATCH if t < end else _WM_MATCH
