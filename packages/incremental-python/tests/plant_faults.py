"""Plants one fault at a time in what the library does inside, where no exported function can be taken out for it, and runs
the tests that are to see it: each of them has to fail. One line per fault and failed test, with its message.

    python tests/plant_faults.py <scratch directory> [<fault>...]"""

from __future__ import annotations

import pathlib
import sys
import time
import xml.etree.ElementTree as ElementTree

from leave_out import SOURCE, TESTS, build, failed, pytest

PROGRAMS = TESTS.with_name("test_watch_programs.py")
PYTHONS_OWN = TESTS.with_name("test_watch_pythons_own.py")

LOCK = """static void put(char kind, const struct part *parts, int count) {
    static _Atomic int busy;
    while (atomic_exchange(&busy, 1)) {}
    struct place *p = enter();
    if (p) put_in(p, kind, parts, count), leave();
    atomic_store(&busy, 0);
}"""

LOOK = "    if (what == LOOKS) return !!(had & LOOKS);"
LEFT_OUT = "    announced = had & ~what;\n    return !!(had & what & ~WRITES);"
OWN = "python_s_own_c_code_asks"
AFTER = "other_code_asks_after"

# name: (what the source says, what the fault makes of it, the tests that are to see it)
FAULTS = {
    "no listing is the import system's": (
        "unsigned found = text ? asker(text, (size_t)size) : 0;",
        "unsigned found = 0;",
        "started_python",
    ),
    "every listing is the import system's": (
        "unsigned found = text ? asker(text, (size_t)size) : 0;",
        "unsigned found = LISTS;",
        "started_python",
    ),
    "who looks for the installed packages lists the project": (
        "for (int i = 0; i < 2; i++) {\n        size_t end",
        "for (int i = 0; i < 0; i++) {\n        size_t end",
        "started_python or installed_packages",
    ),
    "a listing for the installed packages notes no place": (
        "had & PACKAGES ? 2 : 1;",
        "had & PACKAGES ? 1 : 1;",
        "installed_packages",
    ),
    "no library is of the project": (
        "one->project = !installed(info->dlpi_name);",
        "one->project = 0;",
        "of_the_project",
    ),
    "the stage process leaves out nothing that Python announced": (
        LEFT_OUT,
        "    return 0;",
        "what_python_announces",
    ),
    "sys._getframe clears the mark": (
        '!strcmp(event, "sys._getframe") ||',
        '!strcmp(event, "sys._getframe_not") ||',
        "what_python_announces",
    ),
    "no audit hook in the stage process": (
        "hooked = of_python.add_hook && of_python.add_hook(hear_python, NULL) == 0;",
        "hooked = 0;",
        "built_into_the_interpreter",
    ),
    "execveat names a path of the directory that it was not given": (
        "if (me && verdict >= 0) say('X', me, dir, path);",
        "if (me && verdict >= 0) say('X', me, AT_FDCWD, path);",
        "a_started_program_has_the_library",
    ),
    "notes grow past RLIMIT_FSIZE": (
        "return K4(SYS_prlimit64, 0, RLIMIT_FSIZE, 0, &limit) || limit.rlim_cur == RLIM_INFINITY || size <= limit.rlim_cur;",
        "return &limit != NULL;",
        "may_not_grow",
    ),
    "a note changes errno": (
        "(size_t)size);\n    give_room(room);\n    errno = before;\n}",
        "(size_t)size);\n    give_room(room);\n    errno = 99;\n}",
        "errno",
    ),
    "no library has the mark": (
        "verdict = memory_has_mark(info) ? OWN_CALLS : HEARD;",
        "verdict = HEARD;",
        "own_calls or loaded_later",
    ),
    "a started program sees the variables": (
        "char **gone[2] = {watch, ours && !value[self_size] ? preload : NULL};",
        "char **gone[2] = {NULL, NULL};",
        "does_not_see_the_library",
    ),
    "the library hears every program": (
        "static int deaf(int given, const char *path, int depth) {\n",
        "static int deaf(int given, const char *path, int depth) {\n    if (path) return 0;\n",
        "can_not_be_heard or more_rights or script",
    ),
    "a #! line is not followed": (
        "room[1] == '!' && depth < 4",
        "room[1] == '!' && depth < 0",
        "script",
    ),
    "a killed writer is not stepped over": (
        "uint64_t past = at + ((4 + (theirs & ~TAKEN) + 7) & ~7ull);",
        "uint64_t past = at;",
        "killed",
    ),
    "two writers can take one place": (
        "if (atomic_compare_exchange_strong(head, &theirs, (uint32_t)size | TAKEN)) {",
        "if ((atomic_store(head, (uint32_t)size | TAKEN), 1)) {",
        "200_threads",
    ),
    "a note takes a lock": (
        "static void put(char kind, const struct part *parts, int count) {\n    struct place *p = enter();\n"
        "    if (p) put_in(p, kind, parts, count), leave();\n}",
        LOCK,
        "signal_handler or fork_while",
    ),
    "a note is written past the map": ("if (at + total > p->length || (", "if ((", "no_place"),
    "the map is 1 GiB or nothing": (
        "for (; length >= 1ull << 22; length >>= 4) {",
        "for (; length >= 1ull << 30; length >>= 4) {",
        "little_address_space",
    ),
    "the notes grow by a descriptor kept open": (
        "int fd = (int)K3(SYS_openat, AT_FDCWD, PATH_OF(p), O_RDWR | O_CLOEXEC);",
        "int fd = 3;",
        "closes_all",
    ),
    "the notes grow where the disk has no room": (
        "    if (got < 0) return 0;\n    while (ready < want",
        "    while (ready < want",
        "full_disk",
    ),
    "watch_begin does not say why": (
        "    if (fd < 0) return -fd;\n",
        "    if (fd < 0) return 0;\n",
        "says_why",
    ),
    "notes that can not be opened are used": (
        "    int fd = (int)K3(SYS_openat, AT_FDCWD, path, O_RDWR | O_CLOEXEC);\n    if (fd < 0) return NULL;\n",
        "    int fd = (int)K3(SYS_openat, AT_FDCWD, path, O_RDWR | O_CLOEXEC);\n    if (fd < 0) return into->notes = NULL, into;\n",
        "can_not_be_opened",
    ),
    "started programs get no library": (
        "if (!p || !self_size || verdict < 0 || verdict == OTHER_MACHINE",
        "if (1 || !p || !self_size || verdict < 0 || verdict == OTHER_MACHINE",
        "a_started_program_has_the_library",
    ),
    "a name that PATH gives nowhere is not noted": (
        "if (!at[n]) return put('p', &(struct part){file, length}, 1), 0;",
        "if (!at[n]) return 0;",
        "gives_nowhere",
    ),
    "a container is not noted": (
        '!strcmp(name, "docker")',
        '!strcmp(name, "docker-not")',
        "container",
    ),
    "a new stage does not note the libraries again": (
        "if (!is_known || pass->when == BEGIN) say_library(info->dlpi_name, one);",
        "if (!is_known) say_library(info->dlpi_name, one);",
        "in_each_stage",
    ),
    "a program that the process has open is opened": (
        "int fd = given >= 0 || !room || held_here(&s, (char *)room)",
        "int fd = given >= 0 || !room",
        "not_looked_at",
    ),
    "a path that was refused with EFAULT is read": (
        "if (answer >= 0 || (errno != EFAULT && errno != EBADF)) note_at",
        "note_at",
        "can_not_be_read",
    ),
    "a named pipe is opened": (
        "if (got < 0 || !S_ISREG(s.st_mode)) return 0;",
        "if (got < 0) return 0;",
        "named_pipe",
    ),
    "the variables are read without a copy": (
        "if (count < 0 || !starts_readable(me, envp, (size_t)count, room)) return NULL;",
        "if (count < 0) return NULL;",
        "can_not_be_read",
    ),
    "a relative path is kept by its name": (
        "!seen_before(hash_of(hash_of(hash, whole, (size_t)size), more, strlen(more)))",
        "!seen_before(hash_of(hash_of(hash, path, strlen(path)), more, strlen(more)))",
        "relative_name_in_another_directory",
    ),
    "a program that needs the sanitizer's library gets this one": (
        "if (verdict == HEARD && needs_sanitizer(fd, h, e->e_phnum, room + 9216)) verdict = SANITIZER;",
        "",
        "can_not_be_heard",
    ),
    "system hands on the preload that it lent first": (
        "return theirs ? *tail == ':' && !strcmp(tail + 1, theirs) : !*tail;",
        "return 1;",
        "preload_of_the_moment",
    ),
    "an append is a write anew": (
        "(((flags) & O_ACCMODE) == O_WRONLY && !((flags) & O_APPEND))",
        "((flags) & O_ACCMODE) == O_WRONLY",
        "says_how",
    ),
    "an open that failed to make a file is a write": (
        "(unnamed || looks || (flags & O_ACCMODE) == O_WRONLY || KIND(flags) == 'w'))",
        "(unnamed || looks))",
        "failed_to_make",
    ),
    "a write into a part of an old file is no use of it": (
        ": !((flags) & (O_CREAT | O_TRUNC | O_APPEND)) ? 'b' ",
        ": 0 ? 'b' ",
        "cannot_make_the_file",
    ),
    "a program that copies over an old file uses it": (
        ": !((flags) & (O_CREAT | O_TRUNC | O_APPEND)) ? 'b' ",
        ": !((flags) & O_CREAT) ? 'b' ",
        "copy_to_the_same_file or cannot_make_the_file",
    ),
    "the way behind a link is not looked at": (
        "size > 0 && links < 40; links++",
        "size > 0 && links < 1; links++",
        "by_a_link or refused_depended",
    ),
    "the way behind a second link is not looked at": (
        "size > 0 && links < 40; links++",
        "size > 0 && links < 2; links++",
        "by_a_link or refused_depended",
    ),
    "a link to a closed directory is not noted": (
        "        note_at('l', 0, AT_FDCWD, room, from);\n        long folder",
        "        long folder",
        "by_a_link or refused_depended",
    ),
    "an open that asks for a directory reads the file that is there": (
        " || ((flags & O_DIRECTORY) && (error == ENOTDIR || error == ENOENT));",
        ";",
        "asks_for_a_directory",
    ),
    "a failed call notes s without a look": (
        "return !there ? 'l' : there == -EFAULT",
        "return !there ? 's' : there == -EFAULT",
        "failed_for_the_new_name or asks_for_a_directory",
    ),
    "a failed call notes nothing": (
        "else not_changed(errno, kind == 'g', what, dir, path, from);",
        "",
        "cell_of_the_table and mkdir and no",
    ),
    "a failed rename notes only its new name": (
        "} else not_changed(error, 0, 0, od, old, from), not_changed(error, 1, 0, nd, new, from);",
        "} else not_changed(error, 1, 0, nd, new, from);",
        "cell_of_the_table and rename and no",
    ),
    "a failed link notes only its new name": (
        "else failed_at(error, 0, 0, od, old, from), not_changed(error, 0, 0, nd, new, from);",
        "else (void)old, not_changed(error, 0, 0, nd, new, from);",
        "cell_of_the_table and link and no",
    ),
    "a directory that was not empty is no listing": (
        "else if (error == ENOTEMPTY) kind = 'd';",
        "else if (error == ENOTEMPTY) kind = 'l';",
        "cell_of_the_table and rmdir and error",
    ),
    "a name that was there notes nothing": (
        "} else if (error == EEXIST || error == EISDIR || (error == ENOTEMPTY && !lists)) kind = 'l';",
        "} else if (error == EEXIST || error == EISDIR || (error == ENOTEMPTY && !lists)) kind = 0;",
        "failed_to_make",
    ),
    "the names from after a change are those from before": (
        "s.st_size >= LARGE || nanoseconds(s.st_mtim) >= old",
        "s.st_size >= LARGE || nanoseconds(s.st_mtim) < 0 * old",
        "noted_once",
    ),
    "the names are read before each call": (
        "if ((there != -ENOENT && (there || !replaces))",
        "if ((there != -ENOENT && (there || (0 && !replaces)))",
        "where_none_is_new",
    ),
    "the names from before what Python announces are noted too": (
        "|| is_left_out(CHANGES, dir, path, from)) return;",
        "|| (0 && from)) return;",
        "what_python_announces_are_not",
    ),
    "a file below a root of its own counts as the one that the path names": (
        "if (!(how->resolve & RESOLVE_IN_ROOT)) return opened(",
        "return opened(",
        "cell_of_the_table and in-root",
    ),
    "a walk with FTW_CHDIR names its whole path from the directory of the moment": (
        "*at = goes_there ? path + f->base : path;",
        "*at = path;",
        "listing_is_noted",
    ),
    "a listing counts as an import's once one import listed the directory": (
        "    if (out == 1) return;\n",
        "    if (out == 1) return (void)seen_before(hash_of(hash_of(1469598103934665603u ^ (unsigned char)'D', path, strlen(path)), \"\", 0));\n",
        "counts_beside_an_import or started_python",
    ),
    "a look says nothing of what it found": (
        "int is_known = kind == 'l' && !K4(SYS_newfstatat, dir, path, &s, AT_SYMLINK_NOFOLLOW);",
        "int is_known = 0; (void)s;",
        "says_whether_it_found",
    ),
    "a look at a link says what it leads to": (
        "int is_known = kind == 'l' && !K4(SYS_newfstatat, dir, path, &s, AT_SYMLINK_NOFOLLOW);",
        "int is_known = kind == 'l' && !K4(SYS_newfstatat, dir, path, &s, 0);",
        "says_whether_it_found",
    ),
    "a rename leaves its old name there": (
        "note_at(swapped ? 'w' : 'g', 0, od, old, from);",
        "(void)old;",
        "new_name_is_noted or syscall_with",
    ),
    "two names that were swapped take each other away": (
        "note_at(swapped ? 'w' : 'g', 0, od, old, from);",
        "note_at('g', 0, od, old, from);",
        "swapped",
    ),
    "a removal that Python announced is noted again": (
        'else if (!strcmp(rest, "remove") || !strcmp(rest, "rmdir")) now = REMOVES, dir = 1;',
        "",
        "removal_that_python_announces",
    ),
    "a path that was there before is not noted again": (
        "    if (size >= 0) forget_the_other_side(1469598103934665603u, kind, whole, (size_t)size);\n",
        "",
        "made_again",
    ),
    "watch_note notes a path that was there before not again": (
        "    forget_the_other_side(seed, kind, text, size);\n",
        "",
        "notes_a_path_again",
    ),
    "what Python announced from an open directory is noted": (
        LEFT_OUT,
        "    announced = had & ~what;\n    return dir == AT_FDCWD && (had & what & ~WRITES);",
        "announced_from_an_open_directory",
    ),
    "a look from an open directory is noted": (
        "    if (in_stage && what == LOOKS && (had & TOLD)) return 1;",
        "    if (in_stage && what == LOOKS && (had & TOLD)) return dir == AT_FDCWD;",
        "somebody_tells_of_it",
    ),
    "each look from the interpreter's file is left out": (
        "    if (!what || !had || interpreters <= 0 || !from_interpreter(from)) return 0;",
        "    if (!what || interpreters <= 0 || !from_interpreter(from)) return 0;\n"
        "    if (in_stage && what == LOOKS) return 1;",
        OWN,
    ),
    "a look that Python announced is noted": (
        LOOK,
        "    if (what == LOOKS) return 0;",
        OWN,
    ),
    "a look of which Python's hooks tell is noted": (
        "    if (in_stage && what == LOOKS && (had & TOLD)) return 1;",
        "",
        "somebody_tells_of_it",
    ),
    "who tells of a look tells of all after it": (
        "    void *answer = of_python.call(given[0], given + 1, (size_t)count - 1, names);\n    announced = before;",
        "    void *answer = of_python.call(given[0], given + 1, (size_t)count - 1, names);",
        f"asks_after_python or ({OWN} and after)",
    ),
    "Python announces a look, and all after it": (
        "    if (now) {  // what",
        "    if (now == LOOKS) now |= TOLD;\n    if (now) {  // what",
        f"asks_after_python or ({OWN} and after)",
    ),
    "a call that Python announced is any call after that": (
        "    return name && (named[0] == name || named[1] == name);",
        "    return name || dir || path || !path;",
        AFTER,
    ),
    "a refused call has the directory of any other": (
        "    long from = number ? python.number(number) :",
        "    long from = number ? AT_FDCWD :",
        "announced_from_an_open_directory",
    ),
    "an open that names no directory is one from the working directory": (
        "    if (now == OPENS && python.item && python.item(args, 1) == python.none) dir = ANY_PLACE;\n",
        "",
        "announced_from_an_open_directory",
    ),
    "a value that runs code runs it while somebody tells": (
        "    if (plain == all) announced = before | TOLD;",
        "    announced = before | TOLD;",
        AFTER,
    ),
    "what the watch lists in a hook takes away what Python named": (
        "    else announced = before.announced, named[0] = before.named[0], named[1] = before.named[1];",
        "    else announced = before.announced;",
        "own_listing or what_python_announces_are_not",
    ),
    "an event without values is one with values": (
        "    const char *text = !path || path == python.none ? NULL",
        "    const char *text = path == python.none ? NULL",
        "event_of_somebody_else",
    ),
    "the watch does not see that Python's looks come to it": (
        "    if (in_stage) atomic_fetch_add_explicit(&looks, 1, memory_order_relaxed);",
        "",
        f"asks_after_python or {OWN}",
    ),
    "the file of a time zone is not noted": (
        "    if (*zone == '/') return opened_inside(zone, NULL);",
        "    if (*zone == '/') return;",
        "opens_inside_itself",
    ),
    "a time zone is not looked for in TZDIR": (
        '*folder = value_in(environ, "TZDIR=", 6);',
        "*folder = NULL;",
        "a_time_zone_is_looked_for",
    ),
    "a time zone with a colon is a name": (
        "    if (zone && *zone == ':') zone++;",
        "",
        "a_time_zone_is_looked_for",
    ),
    "a file that the C library did not find is read": (
        "&s, 0) ? 's' : 'r', 0, AT_FDCWD, path, NULL);",
        "&s, 0) ? 'r' : 'r', 0, AT_FDCWD, path, NULL);",
        "opens_inside_itself",
    ),
    "nobody says that the C library looks for files itself": (
        "        say_whole('U', (struct part){\"\", 0}, AT_FDCWD, path, why);",
        "        (void)why;",
        "looks_for_files_itself",
    ),
    "a table that the kernel does not open to a change is silent": (
        "opened = 0, library->slot = 0, is_deaf = 1;",
        "opened = 0, library->slot = 0;",
        "cannot_be_opened_to_a_change",
    ),
    "a look that found something notes nothing": (
        "        note_at('l', LOOKS, dir, path, from);\n        struct stat s;",
        "        struct stat s;",
        "cell_of_the_table and yes and (stat or access)",
    ),
    "a readlink that found what is no link notes nothing": (
        "answered(answer >= 0 || errno == EINVAL, AT_FDCWD, p, FROM);",
        "if (answer >= 0 || errno != EINVAL) answered(answer >= 0, AT_FDCWD, p, FROM);",
        "cell_of_the_table and readlink and error",
    ),
    "an unnamed file notes nothing of its directory": (
        "if (unnamed && answer >= 0) note_at",
        "if (unnamed && answer >= 0 && 0) note_at",
        "cell_of_the_table and tmpfile and yes",
    ),
    "a place along PATH where no program was notes nothing": (
        "            if (can_start(AT_FDCWD, into, 0)) return 1;",
        "            if (!K4(SYS_faccessat, AT_FDCWD, into, X_OK, 0)) return 1;",
        "(cell_of_the_table and path and yes) or refused_depended",
    ),
    "a failed exec notes nothing": (
        "    if (me) not_started(before, AT_FDCWD, path);\n    errno = before;",
        "    errno = before;",
        "(cell_of_the_table and (execve or execv or execl) and no) or refused_depended",
    ),
    "a failed spawn notes nothing": (
        "if (answer && path && listening()) not_started(answer, AT_FDCWD, path);",
        "(void)0;",
        "(cell_of_the_table and posix_spawn and no) or (refused_depended and posix_spawn)",
    ),
    "a walk from a path that is not there notes nothing": (
        "if (answer == -1) failed_at(errno, 0, 0, AT_FDCWD, path_, NULL);",
        "(void)path_;",
        "cell_of_the_table and ftw and no",
    ),
    "fts notes no entry that it could not look at": (
        "    FTSENT *e = real_(f);\n"
        "    if (e && e->fts_info == FTS_D) note_at('d', LISTS, AT_FDCWD, e->fts_accpath, NULL);\n"
        "    else if (e && is_shut(e->fts_info, e->fts_errno)) note_rights(X_OK, 0, 0, 0, AT_FDCWD, e->fts_accpath, NULL);\n"
        "    else if (e && ",
        "    FTSENT *e = real_(f);\n"
        "    if (e && e->fts_info == FTS_D) note_at('d', LISTS, AT_FDCWD, e->fts_accpath, NULL);\n"
        "    else if (e && is_shut(e->fts_info, e->fts_errno)) note_rights(X_OK, 0, 0, 0, AT_FDCWD, e->fts_accpath, NULL);\n"
        "    else if (0 && ",
        "walk_that_was_not_let_see_all and stays and fts",
    ),
    "fts notes no directory that it may not go into": (
        "    FTSENT *e = real_(f);\n"
        "    if (e && e->fts_info == FTS_D) note_at('d', LISTS, AT_FDCWD, e->fts_accpath, NULL);\n"
        "    else if (e && ",
        "    FTSENT *e = real_(f);\n"
        "    if (e && e->fts_info == FTS_D) note_at('d', LISTS, AT_FDCWD, e->fts_accpath, NULL);\n"
        "    else if (0 && ",
        "walk_that_was_not_let_see_all and goes and fts",
    ),
    "chdir notes nothing where it worked": (
        "        note_at('l', 0, AT_FDCWD, left, from);",
        "        (void)from;",
        "cell_of_the_table and chdir and yes",
    ),
    "chdir names the directory from the one that it went into": (
        "        note_at('l', 0, AT_FDCWD, left, from);",
        "        note_at('l', 0, AT_FDCWD, path, from);",
        "cell_of_the_table and chdir and yes",
    ),
    "a failed chdir notes nothing": (
        "} else if (answer < 0) failed_at(error, 0, 0, AT_FDCWD, path, from);",
        "}",
        "cell_of_the_table and chdir and (no or error)",
    ),
    "dlopen looks at nothing first": (
        "if (!listening() || !file || !strchr(file, '/') || strchr(file, '$')) return;",
        "if (1) return;",
        "cell_of_the_table and dlopen and (no or error)",
    ),
    "dlopen goes on to the real one from its own return address": (
        '"    jmp *%rax\\n"\n        "1:  mov %rdx, %rax\\n"',
        '"    sub $8, %rsp\\n    call *%rax\\n    add $8, %rsp\\n    ret\\n"\n        "1:  mov %rdx, %rax\\n"',
        "runpath_and_origin",
    ),
    "dlmopen into another namespace is not named": (
        "if (space == LM_ID_BASE) look_before_load(file)",
        "if (space != LM_ID_BASE) file = NULL;\n    if (space == LM_ID_BASE) look_before_load(file)",
        "cell_of_the_table and dlmopen",
    ),
    "a started Python's look for a module notes nothing": (
        "if (!answer && S_ISDIR(mode)) asked_for_module(dir, path, from), errno = error;",
        "(void)mode;",
        "looks_for_a_module",
    ),
    "the module is not the one that find_spec looks for": (
        'void *module = local_of(back, "fullname");',
        'void *module = python.attribute(code, "co_name");',
        "looks_for_a_module",
    ),
    "a path through a link of the process's own is noted as named": (
        "long got = at ? led_to(link, to) : -1;",
        "long got = -1;",
        "through_a_link_of_the_process",
    ),
    "a link of the process's own that leads to no path is followed": (
        "if (got <= 0 || into[0] != '/' || (got >= 10 && !memcmp(into + got - 10, \" (deleted)\", 10))) return -1;",
        "if (got <= 0) return -1;",
        "link_of_the_process_that_leads_to_no_path",
    ),
    "an open does not look whether its path is a symbolic link": (
        "return opened_as(answer, answer, flags, dir, path, from);",
        "return opened_as(answer, -1, flags, dir, path, from);",
        "write_through_a_symbolic_link",
    ),
    "a write through a symbolic link is noted for the link": (
        "note_at(KIND(flags), 0, size > 0 ? AT_FDCWD : dir, size > 0 ? room : path, from);",
        "note_at(KIND(flags), 0, dir, path, from);",
        "write_through_a_symbolic_link",
    ),
    "fopen tells no descriptor of its own": (
        "answer ? fileno(answer) : -1",
        "answer ? 0 : -1",
        "write_through_a_symbolic_link and fopen",
    ),
    "a hard link hands on nothing of its old name": (
        "if (answer == 0) note_at('h', 0, od, old, from), note_at('w', 0, nd, new, from);",
        "if (answer == 0) note_at('w', 0, nd, new, from);",
        "hard_link_hands_on",
    ),
    "nobody says that two names are one file": (
        "if (answer == 0 && listening() && old && *old && new) say_one_file(od, old, nd, new), errno = error;",
        "",
        "hard_link_hands_on or looked_after_a_change",
    ),
    "a rename hands on nothing of its old name": (
        "        note_at('h', 0, od, old, from);\n        if (swapped)",
        "        if (swapped)",
        "rename_hands_on_the_old_name",
    ),
    "a look at a file after a change of it is noted once": (
        'is_made ? "gruls" : "wabmruls"',
        'is_made ? "g" : "wabm"',
        "look_after_a_change",
    ),
    "a listing after a change of a name is noted once": (
        'for (const char *other = "dD"; *other; other++)',
        'for (const char *other = ""; *other; other++)',
        "look_after_a_change",
    ),
    "the library asks for a name that an old libc.so.6 has not": (
        "static int take_tables(int gives_up) {\n",
        "extern int pthread_mutex_trylock(void *);\nstatic long other[16];\n"
        "static int take_tables(int gives_up) {\n    pthread_mutex_trylock(other);\n",
        "has_what_the_library_asks_for",
    ),
    "who loads a library holds what its start or another load waits for": (
        "    void *answer = real_(file, mode);\n",
        "    take_tables(0);\n    void *answer = real_(file, mode);\n    give_tables();\n",
        "waits_for_nobody",
    ),
    "who asks for a function in a walk over the libraries waits for ever": (
        "gives_up ? &limit : NULL",
        "NULL",
        "in_a_walk_over_the_libraries",
    ),
    "nobody is told that the next one can look at the libraries": (
        "    K3(SYS_futex, &at_tables, 129, 1);  // FUTEX_WAKE_PRIVATE\n",
        "",
        "hears_that_it_is_over",
    ),
    "a library that the loader still fills is changed too": (
        "    return !info->dlpi_addr || held >= end;",
        "    return held || 1;",
        "half_loaded",
    ),
    "a part of a library that the loader has open is closed": (
        "long put = closed > 0 ? -EFAULT : put_if_open(slot, ours);",
        "long put = -EFAULT;",
        "half_loaded",
    ),
    "that is so where the kernel writes for nobody": (
        "if (put != -EFAULT && !is_closed(closes, closes_end, &closed)) {",
        "if (0) {",
        "half_loaded",
    ),
    "a library where the kernel writes for nobody is left alone": (
        "if (put != -EFAULT && !is_closed(closes, closes_end, &closed)) {",
        "if (put != -EFAULT) {",
        "while_a_thread_loads",
    ),
    "a library with a function at a small address is still filled for ever": (
        "if (!is_filled(info, slot) && !is_closed(closes, closes_end, &closed)) {",
        "if (!is_filled(info, slot)) {",
        "small_address",
    ),
    "a library that the loader still filled is not looked at again": (
        "        one->headers = NULL;  // so it is new to the next pass too\n",
        "",
        "half_loaded",
    ),
    "a library that the loader fills as the stage ends is not named": (
        "        if (pass->when != LAST) return 0;\n",
        "        return 0;\n",
        "half_loaded",
    ),
    "nobody waits for the rest of a library that the loader still filled": (
        "    if (pass.is_unfilled) library_adds = 0, atomic_store(&is_due, 1);\n",
        "    if (pass.is_unfilled) library_adds = 0;\n",
        "half_loaded",
    ),
    "a library that the loader still filled is not looked for": (
        "    if (pass.is_unfilled) library_adds = 0, atomic_store(&is_due, 1);\n",
        "    if (pass.is_unfilled) atomic_store(&is_due, 1);\n",
        "half_loaded",
    ),
    "a library that is loaded by its name is looked for once": (
        "    asks_kept = 1;\n    struct pass pass",
        "    asks_kept = 1;\n    atomic_store(&is_due, 0);\n    struct pass pass",
        "first_look_for_it",
    ),
    "who loads one by its path ends the look for one by its name": (
        "    if (answer) look_at_libraries(LOADED);\n",
        "    if (answer) look_at_libraries(LOADED), atomic_store(&is_due, 0);\n",
        "loaded_by_its_path",
    ),
    "each real function is asked for at its first call": (
        "    for (struct real *real = __start_reals; real < __stop_reals; real++) next_of(real);\n    has_asked = 1;\n",
        "",
        "waits_for_who_loads or for_its_own_thread",
    ),
    "a started Python is asked for its functions at an import": (
        "    if (!importing.running || !importing.running()) return;\n",
        '    dlsym(RTLD_DEFAULT, "Py_IsInitialized");\n    if (!importing.running || !importing.running()) return;\n',
        "import_of_a_started_python",
    ),
    "a look that is told asks for the types of Python": (
        "    const void *kind = ((void *const *)value)[1], *const *plain = of_python.kinds;\n",
        '    dlsym(RTLD_DEFAULT, "PyUnicode_Type");\n    const void *kind = ((void *const *)value)[1], *const *plain = of_python.kinds;\n',
        "waits_for_who_loads",
    ),
    "each stage asks for a library that the process had before": (
        "    int is_other = others_note && others_note != watch_note;\n",
        '    int is_other = dlsym(RTLD_DEFAULT, "watch_note") && others_note != watch_note;\n',
        "comes_after_the_first_look",
    ),
    "the notes are connected after the look-ups": (
        "    connect_notes();  // first: a dlsym of another library can read a file as it is asked\n"
        "    find_python();\n"
        '    others_note = (__typeof__(others_note))dlsym(RTLD_DEFAULT, "watch_note");\n'
        "    if (others_note == watch_note && dl_iterate_phdr(comes_first, NULL) == 2) came_late = 1;\n"
        "    for (struct real *real = __start_reals; real < __stop_reals; real++) next_of(real);\n"
        "    has_asked = 1;\n",
        "    find_python();\n"
        '    others_note = (__typeof__(others_note))dlsym(RTLD_DEFAULT, "watch_note");\n'
        "    if (others_note == watch_note && dl_iterate_phdr(comes_first, NULL) == 2) came_late = 1;\n"
        "    for (struct real *real = __start_reals; real < __stop_reals; real++) next_of(real);\n"
        "    has_asked = 1;\n"
        "    connect_notes();\n",
        "dlsym_opens",
    ),
    "what gets to a function in another way is passed over": (
        "                is_deaf = 1;  // it gets there in another way than by the address in one place\n",
        "",
        "in_another_way",
    ),
    "what is asked for by its name is the C library's": (
        '{"dlsym", (void *)watch_dlsym}, ',
        "",
        "asked_for_by_its_name or loaded_library_reads",
    ),
    "a library that came late goes past who stands before the C library": (
        "came_late = 1;",
        "came_late = 0;",
        "before_the_c_library_gets",
    ),
    "one that was there from the start takes itself for the next": (
        "dl_iterate_phdr(comes_first, NULL) == 2)",
        "1)",
        "before_the_c_library_gets",
    ),
    "the entry of a program that leads to a library counts as the function": (
        "ELF64_ST_TYPE(s->st_info) == STT_FUNC && s->st_shndx != SHN_UNDEF &&",
        "ELF64_ST_TYPE(s->st_info) == STT_FUNC && s->st_value &&",
        "has_an_entry_of_the_program",
    ),
    "the compiler leaves gaps between the real functions": (
        ", aligned(__alignof__(struct real))",
        "",
        "waits_for_who_loads",
    ),
    "the end of a stage waits for no thread that loads a library": (
        "    if (in_stage) wait_for_loads();\n",
        "",
        "end_of_a_stage_waits",
    ),
    "the end of a stage waits for a load that does not end": (
        "== -ETIMEDOUT) atomic_store(&loads, 0);",
        "== -ETIMEDOUT) {}",
        "library_that_does_not_end",
    ),
    "each later end waits for it once more": (
        "== -ETIMEDOUT) atomic_store(&loads, 0);",
        "== -ETIMEDOUT) return;",
        "library_that_does_not_end",
    ),
    "the end of a stage hears late that a load has ended": (
        "    if (before == 1) K3(SYS_futex, &loads, 129, INT_MAX);\n",
        "",
        "end_of_a_stage_waits",
    ),
    "what C code loads by a path is not looked at": (
        "if (answer) look_at_libraries(LOADED);",
        "",
        "library_that_c_code_loads",
    ),
    "what C code loads by its name alone is not looked at": (
        "return atomic_store(&is_due, 1), (struct loaded){(void *)real_, NULL};",
        "return (struct loaded){(void *)real_, NULL};",
        "library_that_c_code_loads",
    ),
    "a library that no pass reached is not named": (
        "if (!is_known && in_stage && pass->when == LAST)",
        "if (0)",
        "never_asked_is_named",
    ),
    "who asks for what a function holds takes the mark of a listing away": (
        '!strcmp(event, "gc.get_referents")',
        "0",
        "not_noted_twice",
    ),
    "a library at the place of a closed one is taken for that one": (
        "if (pass->is_closed && libraries[i].name",
        "if (0 && libraries[i].name",
        "not_said_of_the_next_one",
    ),
    "a library that was loaded anew at its old place has its old tables": (
        "(!one->slot || *(void **)one->slot == one->ours)",
        "1",
        "comes_to_the_place_of_another",
    ),
    "what the host says is installed counts as the project's": (
        "if ((!inside || !strncmp(place, places, size)) && !strncmp(path, place, strlen(place))) return 1;",
        ";",
        "installed_library_leaves_no_note",
    ),
    "a fork by C code in which Python runs is silent": (
        "    is_unknown_fork = 1;",
        "",
        "fork_that_c_code_makes",
    ),
    "a cut that keeps some of the file is noted as a cut to nothing": (
        "note_at(length ? 'b' : 'w', CUTS, AT_FDCWD, path, from);",
        "note_at('w', CUTS, AT_FDCWD, path, from);",
        "truncate-keep or cut_that_python_announces",
    ),
    "os.truncate is not announced": (
        'else if (!strcmp(rest, "truncate")) now = CUTS;',
        "else if (0) now = CUTS;",
        "cut_that_python_announces",
    ),
    "syscall() with the number of truncate notes nothing": (
        "case SYS_truncate: cut(answer, first, (long long)a[1], from); break;",
        "case SYS_truncate: break;",
        "syscall-truncate",
    ),
    "a look of a row notes nothing where it worked": (
        "    case LOOK:\n        if (answer >= 0)",
        "    case LOOK:\n        if (answer >= 0) (void)0;\n        else if (0)",
        "cell_of_the_table and yes and (utime or statfs)",
    ),
    "syscall() finds no row by its number": (
        "if (numbered[i].number == number) return &numbered[i];",
        "if (0) return &numbered[i];",
        "cell_of_the_table and syscall-chmod",
    ),
    "a temporary file that was made notes nothing": (
        "if (as == TEMP ? answer >= 0 : answer != 0) note_at(",
        "if (0) note_at(",
        "cell_of_the_table and (mkstemp or mkdtemp)",
    ),
    "the name that mktemp gave is not noted": (
        "case NAME: if (answer && path && *path) failed_at(ENOENT, 0, 0, dir, path, from); break;",
        "case NAME: break;",
        "cell_of_the_table and mktemp",
    ),
    "a program that uses io_uring is not named": (
        "case RING: if (answer >= 0) name_this_program(THROUGH_RING); break;",
        "case RING: break;",
        "cell_of_the_table and io_uring",
    ),
    "__secure_getenv of an old program notes no variable": (
        "REAL_OF(__secure_getenv, \"GLIBC_2.2.5\", NULL);\n    note_at('v', 0, AT_FDCWD, n, FROM);",
        'REAL_OF(__secure_getenv, "GLIBC_2.2.5", NULL);',
        "cell_of_the_table and __secure_getenv",
    ),
    "the rights that a program asked for are not noted": (
        "if ((rights & (R_OK | W_OK | X_OK)) && (!answer || refused(error)))",
        "if (0)",
        "which_rights",
    ),
    "each right that a program asked for is that to write": (
        "const char said[2] = {(char)('0' + asked), given",
        "const char said[2] = {'2', given",
        "which_rights",
    ),
    "each right that a program asked for was refused": (
        "given ? '1' : '0'};",
        "'0'};",
        "somebody_else_took",
    ),
    "an open for writing that was refused notes nothing": (
        "if (refused(error) && path && !closed_above(error, what, dir, path, from))\n        note_rights(",
        "if (0) note_rights(",
        "which_rights",
    ),
    "an open that is refused because a directory is there reads a file": (
        "int looks = error == EISDIR || ((flags & O_DIRECTORY)",
        "int looks = ((flags & O_DIRECTORY)",
        "who_opens_a_directory or asks_for_a_directory or open-directory",
    ),
    "a program that opens a directory reads it": (
        "listening() && !K2(SYS_fstat, fd, &s) && S_ISDIR(s.st_mode))\n        took(answer, 'l',",
        "listening() && !K2(SYS_fstat, fd, &s) && S_ISDIR(s.st_mode))\n        took(answer, KIND(flags),",
        "who_opens_a_directory or asks_for_a_directory or open-directory",
    ),
    "a change of names that was refused notes nothing": (
        "if (refused(error)) note_rights(W_OK, 0, 1,",
        "if (0) note_rights(W_OK, 0, 1,",
        "which_rights",
    ),
    "a change of names that was refused is for the name": (
        "if (size > 0 && names) size = without_last_name(room, size);",
        "",
        "which_rights",
    ),
    "a directory that may not be searched is not noted": (
        "found = 1, note_rights(X_OK, 0, 0, 0, AT_FDCWD, room, from);",
        "found = 1;",
        "refused_depended",
    ),
    "a program that may not be run is only looked at": (
        "if (K4(SYS_faccessat, dir, path, X_OK, 0)) return note_rights(X_OK, 0, 0, 0, dir, path, NULL), 0;",
        "if (K4(SYS_faccessat, dir, path, X_OK, 0)) return note_at('l', 0, dir, path, NULL), 0;",
        "refused_depended",
    ),
    "nobody looks for the program that a program names to run it": (
        "int can = !next || !*next || can_start(AT_FDCWD, next, depth + 1);",
        "int can = 1;\n    (void)next;",
        "refused_depended",
    ),
    "a program that names one which can't start is not noted": (
        "if (!can) note_at('r', 0, dir, path, NULL);",
        "",
        "refused_depended",
    ),
    "a program in a format that nobody knows is not noted": (
        "    note_at('r', 0, dir, path, NULL);\n    if (error != ENOEXEC)",
        "    if (error != ENOEXEC)",
        "refused_depended",
    ),
    "a start that failed for a cause that nobody knows is silent": (
        "if (error != ENOEXEC) say_whole(",
        "if (0) say_whole(",
        "nobody_knows_why",
    ),
    "the interpreter of a program that ran could be run by anybody": (
        "if (!installed(at) && K4(SYS_faccessat, AT_FDCWD, at, X_OK, 0) == 0) note_rights(",
        "if (0) note_rights(",
        "that_ran_may",
    ),
    "a file that a shell found as it looked for a program could be run by anybody": (
        "(is_plain_shell() || in_a_place_for_programs(path))",
        "in_a_place_for_programs(path)",
        "a_shell_looks",
    ),
    "a program looks along PATH, and nobody says whether what it found may be run": (
        "(is_plain_shell() || in_a_place_for_programs(path))",
        "is_plain_shell()",
        "a_program_looks",
    ),
    "rights that a program set are not noted": (
        "case SETS: if (answer >= 0) note_at('t', LOOKS, dir, path, from); ",
        "case SETS: ",
        "which_rights",
    ),
    "an append is a read": (
        "     : ((flags) & O_ACCMODE) == O_WRONLY ? 'a' \\",
        "     : ((flags) & O_ACCMODE) == O_WRONLY ? 'b' \\",
        "write_at_the_end or open_says_how or (cell_of_the_table and (open-append or fopen-a))",
    ),
}


# Seen where `ctypes` lies in the interpreter's own file, and in no other Python.
IN_THE_INTERPRETER = {
    "a name that is no text is taken for the number of a directory": (
        "python.item && is_number(python.item(args, 0))",
        "python.item",
        "hides_no_later_list",
    ),
    "what C code makes from the interpreter's file is Python's": (
        "    return (announced & what & ~WRITES) && is_named(what, dir, path);",
        "    return 1;",
        "what_python_announces_are_not",
    ),
    "what is announced for one file is told of each": (
        "    if (!is_named(what, dir, path)) return 0;",
        "",
        AFTER,
    ),
    "who reads a file tells of who writes it": (
        "    if ((what & OPENS) && (had & OPENS) && ((what ^ had) & WRITES)) return 0;",
        "",
        AFTER,
    ),
    "a name that nobody can read is a number": (
        " && python.item && is_number(python.item(args, 0))) named[0]",
        ") named[0]",
        "name_that_is_no_text",
    ),
    "a rename has one name": (
        "    return is_named(what, od, old) && is_named(what, nd, new) && left_out(what, nd, new, from);",
        "    return (is_named(what, od, old) || is_named(what, nd, new)) && left_out(what, nd, new, from);",
        AFTER,
    ),
    "a path that nobody can read is read where a mark is left": (
        "    if ((answer == 0 || is_of_a_path(error)) && both_left_out(RENAMES",
        "    if (both_left_out(RENAMES",
        AFTER,
    ),
}
if "_ctypes" in sys.builtin_module_names:
    FAULTS |= IN_THE_INTERPRETER


def ran(report: pathlib.Path) -> int:
    """How many of the tests in the report ran, that is were not skipped."""
    return sum(
        not list(case.iter("skipped")) for case in ElementTree.parse(report).iter("testcase")
    )


def main() -> int:
    scratch = pathlib.Path(sys.argv[1])
    scratch.mkdir(parents=True, exist_ok=True)
    source = SOURCE.read_text()
    chosen = sys.argv[2:] or list(FAULTS)
    unseen = not_run = 0
    for number, name in enumerate(chosen):
        old, new, tests = FAULTS[name]
        if source.count(old) != 1:
            raise SystemExit(f"{name}: not once in watch.c: {old!r}")
        started = time.monotonic()
        library = scratch / f"fault-{number}.so"
        build(source.replace(old, new), library)
        files = map(str, (TESTS, PROGRAMS, PYTHONS_OWN))
        pytest(library, scratch / f"fault-{number}.xml", *files, "-k", tests)
        bad = failed(scratch / f"fault-{number}.xml")
        verdict = (
            "SEEN"
            if bad
            else "NOT SEEN"
            if ran(scratch / f"fault-{number}.xml")
            else "NOT RUN (each test skipped)"
        )
        unseen += verdict == "NOT SEEN"
        not_run += verdict.startswith("NOT RUN")
        print(f"{name} ({time.monotonic() - started:.0f} s): {verdict} by -k {tests!r}", flush=True)
        for test, message in sorted(bad.items()):
            print(f"    {test}: {message[:300]}", flush=True)
    print(f"{len(chosen) - unseen - not_run} of {len(chosen)} faults seen, {not_run} not run")
    return 1 if unseen or not_run else 0


if __name__ == "__main__":
    sys.exit(main())
