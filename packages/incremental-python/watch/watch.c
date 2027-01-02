// The watch of a stage in C: a library that each program of a stage loads before all others (LD_PRELOAD), and that the
// process of the stage loads before its first one: there its functions go into the tables of each library. It stands in
// for the functions of the C library that open, look at, list, make, rename or link something by its name, read a variable
// or start a program, notes what they were asked, and calls the real one. It hands itself on to each program that is
// started while a stage runs.
//
// The notes: one file for each stage, mapped shared by the process of the stage and by each program that it starts. A note
// is a copy into that memory, with no system call, and survives a process that is killed.
//
//   offset  0  char   magic[8]      "WATCH\0\0\1", written last
//           8  uint64 used          the offset of the next free byte
//          16  uint64 ready         up to here the file has blocks of its own, so that a full disk is no SIGBUS
//          24  uint64 lost          notes that were lost: they had no place, or this library could not make them whole
//          32  uint64 first         the offset of the first record
//          40  uint64 known[4096]   programs and libraries that were looked at: a hash of the stamp of the file or of its
//                                   build id, whose lowest 3 bits say what was found (`enum verdict`)
//       32808  int64  began         when the stage began, by the system's clock in nanoseconds
//       32816  uint64 turn          how many stages are over since then: a process that goes on notes for each what it used
//
// Then the records, each at a multiple of 8: uint32 size (of kind and text, without the padding), char kind, text. Bit 31
// of size is set as the place is taken; when kind and text are there, size is written again without it, with release
// order. A record whose bit 31 stays set had a writer that was killed: a reader steps over it and counts it as lost.
//
//   r w b                  a file opened to read, to write anew, or to change (for both, or to append), after the call,
//                          and r also what could not be opened to read, if it is no u. A directory that was opened is an
//                          l (or a y); w only where it worked. w is also the new name of a rename or a link, after the
//                          call, where it worked. A truncate is w where it cut to nothing, else b
//   O <look><path>         as r, of a file that was opened to read: how it looked then. A look is five numbers, each with a
//                          space after it: its inode, its size, the times of its last write and of its last change in
//                          nanoseconds, and its device
//   c <how><look>          a file that the process changes, as it looked right after that: w where an open emptied or made
//                          it (O_TRUNC, O_EXCL), b where an open to write kept what was in it, x where the process let go
//                          of one that it had open to write (close, fclose, dup2, or the end of a program that got it as
//                          one of its first three), m where a rename, a link or a truncate gave it its name or its end,
//                          and b and then x before and after a call that sets its times;
//                          also where Python announced it. ? without a look: one that a started process will open
//   u                      a file that could not be opened to read, since nothing is there (ENOENT, ENOTDIR), after
//                          the call
//   h                      the old name of a rename or a link that worked: what is in the file goes on under the new one
//   H <old>\0<new>         two names of one file, after a link that worked, also where Python announced it
//   R <link>\0<file>       what was opened to read or listed by a name that is not that thing itself, as a symbolic link is
//                          not, and the path of the thing that was opened, after the call; also where Python announced it
//   W <w, a or b><link>\0<file>
//                          the same of an open for writing through a symbolic link that Python announced, with its kind
//   d                      a directory listed, after the call; by fts, as fts_read gives the directory. Also one that a
//                          call failed to take away or to put in place of, since it was not empty
//   D                      a directory listed, as d, where the code of a started Python itself asked for it (os.listdir,
//                          os.scandir), not its import system: it counts as a listing of the stage's own Python does
//   s                      a look at a path that found nothing (ENOENT, ENOTDIR), after the call. Also a name that a call
//                          failed to make, change or take away, where nothing is there after the call. Where it was to
//                          make one and the directory for it is not there, or is none, an s or an l for that too
//   l                      a look at a path that found something, a link or a real path that was read, or the directory
//                          of an unnamed file (O_TMPFILE), after the call. Also a name that a call failed to make, change
//                          or take away, where something is there after the call, and a symbolic link that an open for
//                          writing went through: its w, a or b is for the file that it led to
//   y z                    as l, where a directory (y) or a regular file (z) was at the path right after the call
//   Q <s, l, y or z><path> as these, of a call that asked for what is at the path itself and goes through no link there (lstat,
//                          O_NOFOLLOW, AT_SYMLINK_NOFOLLOW, and a call that failed to make or take away a name); beside an
//                          r or O, of a file that was opened with O_NOFOLLOW, and beside the d of a directory not empty
//   e                      a call that failed for a cause that says nothing of what is at the path, such as too many open
//                          files: the same call can work the next time. Beside it what the call leaves with any error
//   a                      a file opened only to write at its end (O_WRONLY and O_APPEND, without O_TRUNC or O_EXCL),
//                          after the call, where it worked: it was written and not read
//   m                      a directory that was made, after the call, where it was
//   g                      a file or directory that was removed, or the old name of a rename, after the call, where it
//                          worked
//   i <directory>/<module>
//                          a module that a started Python looked for in a place of sys.path, by its whole name, as the
//                          import system asked for the time of the place; importlib.metadata as the module: it looked
//                          there for the packages that are installed
//   j <directory>/<module> the same, where no name in the directory was one of the module
//   n <directory>\0<entries>
//                          the names in a directory, before a call that gives one there or takes one away, where nobody
//                          changed them since the stage began. An entry is d (a directory), l (a link) or f, then its
//                          name and \0
//   o <rights><given><path>
//                          two digits, then the path: the rights that were asked for (4 to read, 2 to write, 1 to run, or
//                          a sum), and 1 where they were given, else 0. 20 also where the kernel refused an open for writing
//                          or a truncate, for what is there, and for the directory where nothing is there or a call was to
//                          change its names. 10 where a program that was to start may not be run, and for the first
//                          directory on the way to a path that may not be searched; 1 for a program's interpreter, and
//                          for each file that a shell or a program which looks along PATH found. Not where nothing was found. The l of the
//                          same look stays beside it. A forked process says so of what Python asked there (watch_note)
//   t <path>               a name whose rights were set (chmod), after the call, where it worked
//   v                      a variable asked for
//   V <name>\0<file>       a variable that code of this file asked for: a program, or a library that it loaded, and not one that is
//                          installed as far as this process knows
//   p <name>               a program asked for by a name that PATH gives nowhere (execvp, posix_spawnp and the like)
//   P <process> <parent>   a program has this library
//   X <process> <path>     that process is about to become this program; x: it did not
//   S <process> <path>     a program was started as that process
//   C <process> /bin/sh    that process starts a shell (system, popen)
//   U <path>: <why>        a program that this library can't hear, or no longer: it begins notes of its own. Also a library
//                          that did something before anybody could hear it, and a process that C code forked
//   k <text>               a forked process in which Python's own hooks say what they hear (watch_note)
//   L <path>               a loaded library whose machine code calls the kernel itself
//   A <words>              the words of a docker, podman or nerdctl that is started, separated by \x1f
//
// A path is whole: one that was relative begins with the directory that it was relative to; where that directory has no
// path (it was removed), the note is lost. One through a link of the process's own (/proc/self/fd/3/a.txt,
// /proc/self/cwd/a.txt, /dev/stdin) begins with where the link led at the call, where that is a path. A note is written
// after the call, but X, C, v and n before it. What the caller gave is read only where the call did not fail with EFAULT,
// or by a copy that the kernel makes (process_vm_readv), so that a pointer that can't be read fails as it would without
// this library. In the process that called watch_begin (and its forks), a call from the interpreter itself, the main
// program or libpython, is left out where Python's own hooks hear it: a look always, an open, listing, mkdir, rename,
// link, removal or truncate where Python announced it by an audit event just before, in the same thread (see `left_out`).
//
// A program that is started is looked at, by opening its file, unless what was found is kept already. A file that the
// process has open is not opened: closing any descriptor of a file lets go of the locks (fcntl) that the process holds on
// it. That program is not looked at; it starts without this library and is named (U).
//
// Not heard, or not as it should be:
// - calls that the C library makes to itself (nss, locale, iconv), and those of a library loaded with RTLD_DEEPBIND;
// - a process that unmaps the notes, which it did not map, is killed by SIGSEGV at its next call of these functions;
// - what a handler asks for on a stack of its own (sigaltstack) that has little room left, 2 to 16 KiB by the function: a note
//   is lost, and the program goes on as without this library (see `ENTRY`);
// - a relative path costs a getcwd(2), and the first new name in a directory a getdents64(2), which a seccomp filter of the
//   program may forbid;
// - of a directory a right counts as it is when the notes are read, not as the program was told: what is made or taken away
//   in it moves its times too, so they do not say whether somebody set other rights since;
// - a lock (fcntl) that a program holds on a directory itself is let go when its names are noted;
// - constructors that run before this library's, a program that was linked without the C library, and whoever reads
//   /proc/<process>/environ, see INCREMENTAL_WATCH and this library in LD_PRELOAD;
// - what a library does while it is loaded into the process of a stage: its functions come into its tables after that;
// - what a process that outlives watch_end of its stage answers a later one from its memory (what it uses anew is noted);
// - a library that dlopen looks for by a name without a slash, along its own search path, and does not find;
// - an open for writing that posix_spawn_file_actions_addopen gives the child through a symbolic link: it is noted for the
//   link, since the child opens it.
#define _GNU_SOURCE
#undef _FORTIFY_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <emmintrin.h>
#include <errno.h>
#include <fcntl.h>
#include <fts.h>
#include <ftw.h>
#include <glob.h>
#include <limits.h>
#include <libintl.h>
#include <link.h>
#include <locale.h>
#include <mntent.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <utime.h>
#include <linux/openat2.h>
#include <sys/auxv.h>
#include <sys/inotify.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/xattr.h>
#include <unistd.h>

// The C library names a system call that it knew when it was built. The wheel is built against glibc 2.28, which knew
// none of these three; the kernel's headers give their numbers.
#ifndef SYS_io_uring_setup
#define SYS_io_uring_setup __NR_io_uring_setup
#endif
#ifndef SYS_openat2
#define SYS_openat2 __NR_openat2
#endif
#ifndef SYS_faccessat2
#define SYS_faccessat2 __NR_faccessat2
#endif
#if !__GLIBC_PREREQ(2, 30)
ssize_t getdents64(int dir, void *room, size_t size);
#endif
#if !__GLIBC_PREREQ(2, 34)
// glibc has `execveat` since 2.34. Where it has none, this library gives the name all the same, and `REAL` finds no next one.
int execveat(int dir, const char *path, char *const argv[], char *const envp[], int flags);
#endif
#if !__GLIBC_PREREQ(2, 39)
int pidfd_spawn(int *restrict pidfd, const char *restrict path, const posix_spawn_file_actions_t *actions,
                const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]);
int pidfd_spawnp(int *restrict pidfd, const char *restrict file, const posix_spawn_file_actions_t *actions,
                 const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]);
#endif
#if !__GLIBC_PREREQ(2, 43)
int openat2(int dir, const char *path, const struct open_how *how, size_t size);
#endif

#define OUT __attribute__((visibility("default")))
#define FROM __builtin_return_address(0)

extern char **environ;
extern const char __ehdr_start[] __attribute__((visibility("hidden")));

static long kernel6(long n, long a, long b, long c, long d, long e, long f) {
    register long r10 __asm__("r10") = d, r8 __asm__("r8") = e, r9 __asm__("r9") = f;
    long answer;
    __asm__ volatile("syscall" : "=a"(answer) : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9) : "rcx", "r11", "memory");
    return answer;
}
#define K6(n, a, b, c, d, e, f) kernel6(n, (long)(a), (long)(b), (long)(c), (long)(d), (long)(e), (long)(f))
#define K4(n, a, b, c, d) K6(n, a, b, c, d, 0, 0)
#define K3(n, a, b, c) K6(n, a, b, c, 0, 0, 0)
#define K2(n, a, b) K6(n, a, b, 0, 0, 0, 0)
#define K1(n, a) K6(n, a, 0, 0, 0, 0, 0)
#define K0(n) K6(n, 0, 0, 0, 0, 0, 0)

// The notes.

#define KNOWN 4096
#define TAKEN (1u << 31)
#define CHUNK 65536ull

struct notes {
    char magic[8];
    _Atomic uint64_t used, ready, lost, first;
    _Atomic uint64_t known[KNOWN];
    int64_t began;
    _Atomic uint64_t turn;
};
static const __attribute__((used)) char MAGIC[8] = {'W', 'A', 'T', 'C', 'H', 0, 0, 1};
static const char WATCH[] = "INCREMENTAL_WATCH=";
static const char PRELOAD[] = "LD_PRELOAD=";

struct place {
    struct notes *notes;
    uint64_t length;  // of the mapping in this process
    char variable[];  // INCREMENTAL_WATCH=<path>
};
#define PATH_OF(p) ((p)->variable + sizeof WATCH - 1)

// The entry of each function asks these in assembler too (`ENTRY`).
#define IN_ENTRY __attribute__((used))
static IN_ENTRY _Atomic(struct place *) here;
static IN_ENTRY _Atomic long writing;  // calls that may use `here`: while none does, its map can go
static struct place *enter(void) {
    atomic_fetch_add(&writing, 1);
    struct place *p = atomic_load(&here);
    if (!p || memcmp(p->notes->magic, MAGIC, 8)) {
        atomic_fetch_sub(&writing, 1);
        return NULL;
    }
    return p;
}
static void leave(void) { atomic_fetch_sub(&writing, 1); }
static inline int listening(void) { return atomic_load_explicit(&here, memory_order_relaxed) != NULL; }

static int fsize_allows(uint64_t size) {
    struct rlimit limit;
    return K4(SYS_prlimit64, 0, RLIMIT_FSIZE, 0, &limit) || limit.rlim_cur == RLIM_INFINITY || size <= limit.rlim_cur;
}

static int grow(struct place *p, uint64_t need) {
    struct notes *n = p->notes;
    uint64_t ready = atomic_load(&n->ready), want = ready * 2 > need ? ready * 2 : need;
    want = (want + CHUNK - 1) & ~(CHUNK - 1);
    if (want > p->length) want = p->length;
    if (!fsize_allows(want)) want = need;
    if (!fsize_allows(want)) return 0;
    int fd = (int)K3(SYS_openat, AT_FDCWD, PATH_OF(p), O_RDWR | O_CLOEXEC);
    if (fd < 0) return 0;
    long got = K4(SYS_fallocate, fd, 0, ready, want - ready);
    K1(SYS_close, fd);
    if (got < 0) return 0;
    while (ready < want && !atomic_compare_exchange_weak(&n->ready, &ready, want)) {}
    return 1;
}

struct part {
    const char *text;
    size_t size;
};

static void put_in(struct place *p, char kind, const struct part *parts, int count) {
    struct notes *n = p->notes;
    uint64_t size = 1;
    for (int i = 0; i < count; i++) size += parts[i].size;
    if (size >= TAKEN) {
        atomic_fetch_add(&n->lost, 1);
        return;
    }
    uint64_t total = (4 + size + 7) & ~7ull;
    _Atomic uint32_t *head;
    for (;;) {
        uint64_t at = atomic_load(&n->used);
        if (at + total > p->length || (at + total > atomic_load(&n->ready) && !grow(p, at + total))) {
            atomic_fetch_add(&n->lost, 1);
            return;
        }
        head = (_Atomic uint32_t *)((char *)n + at);
        uint32_t theirs = 0;
        if (atomic_compare_exchange_strong(head, &theirs, (uint32_t)size | TAKEN)) {
            atomic_compare_exchange_strong(&n->used, &at, at + total);
            break;
        }
        uint64_t past = at + ((4 + (theirs & ~TAKEN) + 7) & ~7ull);
        atomic_compare_exchange_strong(&n->used, &at, past);
    }
    char *text = (char *)head + 4;
    *text++ = kind;
    for (int i = 0; i < count; i++) memcpy(text, parts[i].text, parts[i].size), text += parts[i].size;
    atomic_store_explicit(head, (uint32_t)size, memory_order_release);
}

static void put(char kind, const struct part *parts, int count) {
    struct place *p = enter();
    if (p) put_in(p, kind, parts, count), leave();
}

static size_t decimal(char *into, long value) {
    char digits[24];
    size_t n = 0, out = 0;
    unsigned long v = value < 0 ? -(unsigned long)value : (unsigned long)value;
    do digits[n++] = (char)('0' + v % 10), v /= 10;
    while (v);
    if (value < 0) into[out++] = '-';
    while (n) into[out++] = digits[--n];
    return out;
}

static void lose(void) {
    struct place *p = enter();
    if (p) atomic_fetch_add(&p->notes->lost, 1), leave();
}

// Room for the paths of a note, off the stack, which may be small (a thread's, a signal's own). Where none is free, the
// note is lost.
#define ROOMS 64
#define ROOM 16384
static _Atomic(char *) rooms;
static _Atomic uint64_t rooms_taken;

static char *free_room(void) {
    char *all = atomic_load(&rooms);
    if (!all) {
        char *made = (char *)K6(SYS_mmap, 0, ROOMS * ROOM, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if ((unsigned long)made > -4096ul) return NULL;
        if (atomic_compare_exchange_strong(&rooms, &all, made)) all = made;
        else K2(SYS_munmap, made, ROOMS * ROOM);
    }
    for (uint64_t taken = atomic_load(&rooms_taken); ~taken;) {
        int one = __builtin_ctzll(~taken);
        if (atomic_compare_exchange_weak(&rooms_taken, &taken, taken | 1ull << one)) return all + (size_t)one * ROOM;
    }
    return NULL;
}

static char *take_room(void) {
    char *room = free_room();
    if (!room) lose();
    return room;
}

static void give_room(char *room) {
    if (room) atomic_fetch_and(&rooms_taken, ~(1ull << ((size_t)(room - atomic_load(&rooms)) / ROOM)));
}

static void proc_fd(char *into, int fd) {
    memcpy(into, "/proc/self/fd/", 14);
    into[14 + decimal(into + 14, fd)] = 0;
}

// What a link of the process's own leads to, in `into`: its size, or -1 where that is no path (a pipe, a socket, a file
// that was taken away).
static long led_to(const char *link, char *into) {
    long got = K4(SYS_readlinkat, AT_FDCWD, link, into, PATH_MAX);
    if (got <= 0 || into[0] != '/' || (got >= 10 && !memcmp(into + got - 10, " (deleted)", 10))) return -1;
    return got;
}

static int begins(const char *path, size_t size, size_t at, const char *with) {
    size_t length = strlen(with);
    return size >= at + length && !memcmp(path + at, with, length);
}

// The end of a number that is a whole part of the path from `at`, or 0.
static size_t number_ends(const char *path, size_t size, size_t at) {
    size_t from = at;
    while (at < size && at - from < 10 && path[at] >= '0' && path[at] <= '9') at++;
    return at > from && (at == size || path[at] == '/') ? at : 0;
}

// Where a whole path begins with a link of the process's own (/proc/self/fd/3, /proc/<number>/cwd, /dev/fd/3,
// /dev/stdin): the size of that part, and in `link` the name of the link to read. Else 0.
static size_t own_link(const char *path, size_t size, char *link) {
    static const char *const standard[] = {"/dev/stdin", "/dev/stdout", "/dev/stderr"};
    for (int i = 0; i < 3; i++) {
        size_t at = strlen(standard[i]);
        if (begins(path, size, 0, standard[i]) && (at == size || path[at] == '/')) return proc_fd(link, i), at;
    }
    size_t at = begins(path, size, 0, "/dev/fd/") ? number_ends(path, size, 8) : 0;
    if (at) {
        memcpy(link, "/proc/self/fd/", 14), memcpy(link + 14, path + 8, at - 8), link[at + 6] = 0;
        return at;
    }
    if (!begins(path, size, 0, "/proc/")) return 0;
    at = begins(path, size, 6, "self/") ? 11 : begins(path, size, 6, "thread-self/") ? 18 : number_ends(path, size, 6) + 1;
    if (begins(path, size, at, "fd/")) at = number_ends(path, size, at + 3);
    else if (begins(path, size, at, "cwd")) at += 3;
    else if (begins(path, size, at, "root")) at += 4;
    else return 0;
    if (!at || (at < size && path[at] != '/')) return 0;
    memcpy(link, path, at), link[at] = 0;
    return at;
}

// A whole path in `room` that leads through a link of the process's own: the path the link leads to, then the rest, read
// now, since the descriptor may be closed before the notes are read. Its size. Another path costs a test of its second
// byte.
static long through_own_link(char *room, long size) {
    char link[32], *to = room + ROOM - PATH_MAX;
    size_t at = size > 4 && (room[1] == 'p' || room[1] == 'd') ? own_link(room, (size_t)size, link) : 0;
    long got = at ? led_to(link, to) : -1;
    if (got < 0) return size;
    if (got == 1 && at < (size_t)size) got = 0;  // "/" before "/the rest"
    memmove(room + got, room + at, (size_t)size - at);
    memcpy(room, to, (size_t)got);
    return got + size - (long)at;
}

// A path that is whole and leads through no link of the process's own, as far as its second byte tells.
static int is_whole(const char *path) { return path[0] == '/' && path[1] != 'p' && path[1] != 'd'; }

// The path made whole in `room`: its size, or -1 where its directory has no path.
static long whole_path(int dir, const char *path, char *room) {
    size_t size = strnlen(path, PATH_MAX), at = 0;
    if (*path != '/') {
        long got;
        if (dir == AT_FDCWD) {
            got = K2(SYS_getcwd, room, PATH_MAX) - 1;
        } else {
            char link[32];
            proc_fd(link, dir);
            got = led_to(link, room);
        }
        if (got <= 0 || room[0] != '/') return -1;
        at = (size_t)got;
        if (!*path || (path[0] == '.' && !path[1])) return (long)at;
        if (room[at - 1] != '/') room[at++] = '/';
    }
    memcpy(room + at, path, size);
    return through_own_link(room, (long)(at + size));
}

// A note of `first`, then the path made whole, then ": <why>" where there is one.
static void say_whole(char kind, struct part first, int dir, const char *path, const char *why) {
    char *room = is_whole(path) ? NULL : take_room();
    long size = is_whole(path) ? (long)strnlen(path, PATH_MAX) : room ? whole_path(dir, path, room) : -2;
    struct part parts[4] = {first, {room ? room : path, (size_t)size}, {": ", why ? 2 : 0}, {why ? why : "", why ? strlen(why) : 0}};
    if (size >= 0) put(kind, parts, 4);
    else if (size == -1) lose();
    give_room(room);
}

// A note of a process and a path: "<process> <path>".
static void say(char kind, long process, int dir, const char *path) {
    char number[24];
    size_t size = decimal(number, process);
    number[size++] = ' ';
    say_whole(kind, (struct part){number, size}, dir, path, NULL);
}

// What each process has noted already, so that a loop notes a path once: a table of hashes, which a hash may push out. It
// holds for one turn: what a process uses again after its stage is over is noted again, for the stage that goes on then.

#define NOTED 65536
static _Atomic(_Atomic uint64_t *) noted;

static _Atomic uint64_t *noted_table(void) {
    _Atomic uint64_t *table = atomic_load(&noted);
    if (table) return table;
    void *made = (void *)K6(SYS_mmap, 0, NOTED * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if ((unsigned long)made > -4096ul) return NULL;
    _Atomic uint64_t *none = NULL;
    if (atomic_compare_exchange_strong(&noted, &none, made)) return made;
    K2(SYS_munmap, made, NOTED * 8);
    return none;
}

static uint64_t hash_of(uint64_t hash, const char *text, size_t size) {
    for (size_t i = 0; i < size; i++) hash = (hash ^ (unsigned char)text[i]) * 1099511628211u;
    return hash;
}

static uint64_t in_this_turn(uint64_t hash) {
    struct place *p = enter();
    if (p) hash ^= atomic_load_explicit(&p->notes->turn, memory_order_relaxed), leave();
    return hash ? hash : 1;
}

// By all of its bits: the top ones are the same for two names that differ in their last letter alone.
static size_t place_of(uint64_t hash) { return hash * 0x9e3779b97f4a7c15u >> 48; }

static int seen_before(uint64_t hash) {
    _Atomic uint64_t *table = noted_table();
    hash = in_this_turn(hash);
    return table && atomic_exchange_explicit(&table[place_of(hash)], hash, memory_order_relaxed) == hash;
}

static void forget(uint64_t hash) {
    _Atomic uint64_t *table = atomic_load(&noted);
    hash = in_this_turn(hash);
    if (table) atomic_compare_exchange_strong_explicit(&table[place_of(hash)], &hash, 0, memory_order_relaxed, memory_order_relaxed);
}

// The order counts: a path that is made after it was taken away, or taken away after it was made, is noted again, and so
// is a look at it, or at the names in its directory, after it was changed.
static void forget_the_other_side(uint64_t seed, char kind, const char *whole, size_t size) {
    int is_made = kind == 'w' || kind == 'a' || kind == 'b' || kind == 'm';
    if (!is_made && kind != 'g') return;
    for (const char *other = is_made ? "grulsQ" : "wabmrulsQ"; *other; other++) forget(hash_of(seed ^ (unsigned char)*other, whole, size));
    while (size > 1 && whole[size - 1] != '/') size--;
    for (const char *other = "dD"; *other; other++) forget(hash_of(seed ^ (unsigned char)*other, whole, size > 1 ? size - 1 : size));
}

static int is_seen(uint64_t hash) {
    _Atomic uint64_t *table = noted_table();
    hash = in_this_turn(hash);
    return table && atomic_load_explicit(&table[place_of(hash)], memory_order_relaxed) == hash;
}

// The calls that somebody else tells of. In the process that called watch_begin, Python's hooks hear a call that Python
// announces by an audit event: the event marks the thread with what it names, and the next call of its kind from the
// interpreter there that names the same is left out. Python announces what it then does not do (an open of a number, or one
// that another hook refuses), and other code can come between (an `opener`, a handler of a signal): those name something
// else, or nothing. But after such a refusal of `os.open` with a `dir_fd`, which the event leaves out, or of a list of an
// open directory, whose number Python makes anew, the next such call is left out in whatever directory. Python announces no look, but what stands in the place of its functions there tells of each, and makes
// it through watch_told_look. Nothing else is left out, wherever its code lies: a Python can have ctypes, sqlite and
// OpenSSL in the interpreter itself, and nobody else hears those. In a started Python,
// a listing that os.listdir announces is left out where the code that asks is the import system's (its file begins with
// "<frozen importlib"), and noted as i <directory>/importlib.metadata where it is that of importlib.metadata or of its
// backport, which list each place of sys.path for the packages that are installed there. A listing that os.listdir or
// os.scandir announces for any other code of that Python is its own, and noted as D: it asked as deliberately as the
// stage's own Python asks, so it counts as such a listing does, above the project too. Where a function of Python that
// tells it is missing, the listing is noted as d.

enum announced {
    OPENS = 1, LISTS = 2, MAKES = 4, RENAMES = 8, LINKS = 16, LOOKS = 32, SCANS = 64, REMOVES = 128, PACKAGES = 256,
    CUTS = 512, OWN = 1024, TOLD = 2048, WRITES = 4096,
    ITSELF = 8192  // beside one of these: the call asks for what is at the path itself, and goes through no link there
};
#define CHANGES (OPENS | MAKES | RENAMES | LINKS | REMOVES | CUTS)
static __thread unsigned announced __attribute__((tls_model("initial-exec")));
static __thread uint64_t named[2] __attribute__((tls_model("initial-exec")));  // the paths, as `name_of` has them
static int hooked = -1;
static int in_stage;
static int is_unknown_fork;  // a process that was forked, and Python's hooks there do not know of it
static __thread int python_forks;  // this thread is about to fork, and Python's hooks know of it (K)
static struct {
    uintptr_t from, to;
} interpreter[8];
static int interpreters = -1;

// Functions of Python's stable ABI, found by find_python.
static struct {
    void *(*frame)(void);
    void *(*code_of)(void *);
    void *(*attribute)(void *, const char *);
    const char *(*text)(void *, ssize_t *);
    void (*drop)(void *);
    void *(*failed)(void);
    void (*clear)(void);
    void *(*item)(void *, ssize_t);
    int (*bytes)(void *, char **, ssize_t *);
    long (*number)(void *);
    void *none;
} python;
static struct {
    int (*lock)(void);
    void (*unlock)(int);
} running;
static struct {  // for asked_for_module
    int (*running)(void);
    void *(*back)(void *);
    void *(*variable)(void *, const char *);
    void *(*item)(void *, const char *);
} importing;

// Who asks for a listing, by the file of its code: LISTS for the import system, LISTS | PACKAGES for importlib.metadata.
static unsigned asker(const char *file, size_t size) {
    static const char *const packages[] = {"/importlib/metadata/__init__.py", "/importlib_metadata/__init__.py"};
    if (size >= 17 && !memcmp(file, "<frozen importlib", 17)) return LISTS;
    for (int i = 0; i < 2; i++) {
        size_t end = strlen(packages[i]);
        if (size >= end && !memcmp(file + size - end, packages[i], end)) return LISTS | PACKAGES;
    }
    return 0;
}

// Who in Python asks now, as `asker` tells it, or OWN for any other code of it. Not where an error was pending before, or
// where Python cannot tell: then 0.
static unsigned asked_by_import(void) {
    if (!python.clear || python.failed()) return 0;
    void *frame = python.frame(), *code = frame ? python.code_of(frame) : NULL;
    void *file = code ? python.attribute(code, "co_filename") : NULL;
    ssize_t size = 0;
    const char *text = file ? python.text(file, &size) : NULL;
    unsigned found = text ? asker(text, (size_t)size) : 0;
    if (text && !found) found = OWN;
    if (file) python.drop(file);
    if (code) python.drop(code);
    if (python.failed()) python.clear();
    return found;
}

// What a call names: the path as it is written, from the directory `dir`. The names in an open directory are asked for by
// its number alone, which Python makes anew.
#define A_NUMBER 1
#define ANY_PLACE INT_MAX  // os.open does not announce its `dir_fd`
static uint64_t name_of(int dir, const char *path, size_t size) {
    return hash_of(1469598103934665603u ^ (uint64_t)(uint32_t)(dir < 0 ? AT_FDCWD : dir) << 8, path, size) | 2;
}

static uint64_t name_in_call(unsigned what, int dir, const char *path) {
    if (!path) return 0;
    if ((what & LISTS) && dir != AT_FDCWD && !strcmp(path, ".")) return A_NUMBER;
    return name_of(dir, path, strnlen(path, PATH_MAX));
}

// The same of what an event names in these places of its values, 0 where that is no path. `dir` is -1 where the event has
// no number of a directory.
static uint64_t name_in_event(void *args, int at, int dir) {
    void *path = python.item(args, at), *number = dir < 0 || dir == ANY_PLACE ? NULL : python.item(args, dir);
    ssize_t size = 0;
    char *bytes = NULL;
    const char *text = !path || path == python.none ? NULL : python.text(path, &size);
    if (path == python.none) text = ".", size = 1;
    else if (path && !text && (python.clear(), python.bytes(path, &bytes, &size) == 0)) text = bytes;
    long from = number ? python.number(number) : dir == ANY_PLACE && text && *text != '/' ? ANY_PLACE : AT_FDCWD;
    if (python.failed()) python.clear();
    return text ? name_of((int)from, text, (size_t)size) : 0;
}

static int is_number(void *value) {
    if (value) python.number(value);
    int is = value && !python.failed();
    python.clear();
    return is;
}

static int is_for_writing(void *args) {
    void *mode = python.item(args, 1), *flags = python.item(args, 2);
    const char *text = mode && mode != python.none ? python.text(mode, NULL) : NULL;
    long asked = flags ? python.number(flags) : 0;
    if (python.failed()) python.clear();
    return (asked & O_ACCMODE) != O_RDONLY || (text && strpbrk(text, "wax+"));
}

// The hooks in Python ask who called, in this thread and in the others, and what that one holds (sys._getframe,
// sys._current_frames, frame.f_code, gc.get_referents). Those events do nothing else, so they keep the mark.
static int hear_python(const char *event, void *args, void *data) {
    (void)data;
    unsigned now = 0;
    int first = 0, second = -1, dir = -1;  // the places of what it names, and of the number of a directory
    if (is_unknown_fork && in_stage) {
        is_unknown_fork = 0;
        static const char text[] = "a process that C code forked: Python there does not know of it";
        put('U', &(struct part){text, sizeof text - 1}, 1);
    }
    if (event[0] == 'o') {
        if (!strcmp(event, "open")) now = OPENS;
        else if (event[1] == 's' && event[2] == '.') {
            const char *rest = event + 3;
            if (!strcmp(rest, "listdir")) now = in_stage ? LISTS : asked_by_import();
            else if (!strcmp(rest, "scandir")) now = in_stage ? SCANS : SCANS | (asked_by_import() & OWN);
            else if (!strcmp(rest, "mkdir")) now = MAKES, dir = 2;
            else if (!strcmp(rest, "rename")) now = RENAMES, second = 1, dir = 2;
            else if (!strcmp(rest, "link")) now = LINKS, second = 1, dir = 2;
            else if (!strcmp(rest, "symlink")) now = LINKS, first = 1, dir = 2;
            else if (!strcmp(rest, "remove") || !strcmp(rest, "rmdir")) now = REMOVES, dir = 1;
            else if (!strcmp(rest, "truncate")) now = CUTS;
            else if (!strcmp(rest, "chmod")) now = LOOKS, dir = 2;
            else if (!strcmp(rest, "chown") || !strcmp(rest, "utime")) now = LOOKS, dir = 3;
            else if (strstr(rest, "xattr")) now = LOOKS;
        } else if (!strcmp(event, "object.__getattr__")) return 0;
    } else if (event[0] == 's' && (!strcmp(event, "sys._getframe") || !strcmp(event, "sys._getframemodulename") ||
                                   !strcmp(event, "sys._current_frames"))) {
        return 0;
    } else if (event[0] == 'g' && !strcmp(event, "gc.get_referents")) {
        return 0;
    }
    if (now == OPENS && python.item && python.item(args, 1) == python.none) dir = ANY_PLACE;
    if (now) {  // what it does not name in the way that Python does is not told: then the call is noted too
        named[0] = python.item ? name_in_event(args, first, dir) : 0;
        named[1] = second < 0 || !named[0] ? 0 : name_in_event(args, second, dir + 1);
        if (!named[0] && (now & (LISTS | SCANS | OWN)) && python.item && is_number(python.item(args, 0))) named[0] = A_NUMBER;
        if (!named[0] || (second >= 0 && !named[1])) now = 0;
        else if (now == OPENS && is_for_writing(args)) now |= WRITES;
    }
    if (announced != now) announced = now;
    return 0;
}

static int find_interpreter(struct dl_phdr_info *info, size_t size, void *first) {
    (void)size;
    int main_program = *(int *)first;
    *(int *)first = 0;
    if (!main_program && !strstr(info->dlpi_name, "/libpython")) return 0;
    for (int i = 0; i < info->dlpi_phnum && interpreters < 8; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type == PT_LOAD && (h->p_flags & PF_X))
            interpreter[interpreters].from = info->dlpi_addr + h->p_vaddr,
            interpreter[interpreters++].to = info->dlpi_addr + h->p_vaddr + h->p_memsz;
    }
    return 0;
}

// Python's own functions, where this process has Python.
static struct {
    int (*add_hook)(int (*)(const char *, void *, void *), void *);
    const void *kinds[4];  // of values that have no code of Python
    void *(*call)(void *, void *const *, size_t, void *);
    ssize_t (*size_of)(void *);
} of_python;

static void find_python(void) {
    of_python.add_hook = (__typeof__(of_python.add_hook))dlsym(RTLD_DEFAULT, "PySys_AddAuditHook");
    if (!of_python.add_hook) return;
    __typeof__(python) found = {dlsym(RTLD_DEFAULT, "PyEval_GetFrame"), dlsym(RTLD_DEFAULT, "PyFrame_GetCode"),
                                dlsym(RTLD_DEFAULT, "PyObject_GetAttrString"), dlsym(RTLD_DEFAULT, "PyUnicode_AsUTF8AndSize"),
                                dlsym(RTLD_DEFAULT, "Py_DecRef"), dlsym(RTLD_DEFAULT, "PyErr_Occurred"),
                                dlsym(RTLD_DEFAULT, "PyErr_Clear"), dlsym(RTLD_DEFAULT, "PyTuple_GetItem"),
                                dlsym(RTLD_DEFAULT, "PyBytes_AsStringAndSize"), dlsym(RTLD_DEFAULT, "PyLong_AsLong"),
                                dlsym(RTLD_DEFAULT, "_Py_NoneStruct")};
    if (found.frame && found.code_of && found.attribute && found.text && found.drop && found.failed && found.clear &&
        found.item && found.bytes && found.number && found.none)
        python = found;
    __typeof__(running) lock = {dlsym(RTLD_DEFAULT, "PyGILState_Ensure"), dlsym(RTLD_DEFAULT, "PyGILState_Release")};
    if (python.clear && lock.lock && lock.unlock) running = lock;
    __typeof__(importing) asks = {dlsym(RTLD_DEFAULT, "Py_IsInitialized"), dlsym(RTLD_DEFAULT, "PyFrame_GetBack"),
                                  dlsym(RTLD_DEFAULT, "PyFrame_GetVarString"), dlsym(RTLD_DEFAULT, "PyMapping_GetItemString")};
    if (asks.running && asks.back && asks.item) importing = asks;
    static const char *const kinds[] = {"PyUnicode_Type", "PyBytes_Type", "PyLong_Type", "PyBool_Type"};
    for (int i = 0; i < 4; i++) of_python.kinds[i] = dlsym(RTLD_DEFAULT, kinds[i]);
    of_python.size_of = (__typeof__(of_python.size_of))dlsym(RTLD_DEFAULT, "PyTuple_Size");
    of_python.call = (__typeof__(of_python.call))dlsym(RTLD_DEFAULT, "PyObject_Vectorcall");
}

// The hook, and where the interpreter's code is: in the process of a stage always, in a started program where it is Python.
static void hook_python(int always) {
    if (hooked < 0) hooked = of_python.add_hook && of_python.add_hook(hear_python, NULL) == 0;
    if (interpreters < 0 && (always || hooked == 1)) {
        int first_one = 1;
        interpreters = 0;
        dl_iterate_phdr(find_interpreter, &first_one);
    }
}

static int from_interpreter(const void *from) {
    for (int i = 0; i < interpreters; i++)
        if ((uintptr_t)from >= interpreter[i].from && (uintptr_t)from < interpreter[i].to) return 1;
    return 0;
}

// Whether an event named what this call names. Of two names, where the call has one, either. Only for a path that the kernel
// has read: it says so of one that nobody can read (EFAULT), and here that is a crash.
static int is_named(unsigned what, int dir, const char *path) {
    uint64_t name = name_in_call(what, dir, path);
    if ((what & OPENS) && path && *path != '/' && named[0] == name_in_call(what, ANY_PLACE, path)) return 1;
    return name && (named[0] == name || named[1] == name);
}

// 1 where the call is left out, 2 where it is a listing for the packages that are installed, 3 where it is a listing
// that a started Python's own code asked for, else 0. What was announced stays where this call names something else.
static int left_out(unsigned what, int dir, const char *path, const void *from) {
    unsigned had = announced;
    if (!what || !had || interpreters <= 0 || !from_interpreter(from)) return 0;
    if (in_stage && what == LOOKS && (had & TOLD)) return 1;
    if (!is_named(what, dir, path)) return 0;
    if (!in_stage) {
        if (!(what & LISTS) || !(had & (LISTS | OWN))) return 0;
        announced = had & ~(LISTS | PACKAGES | OWN | SCANS);
        if (had & OWN) return 3;
        return dir != AT_FDCWD ? 0 : had & PACKAGES ? 2 : 1;
    }
    if (what == LOOKS) return !!(had & LOOKS);  // one call can have more notes: `look_is_over` takes it off
    if ((what & OPENS) && (had & OPENS) && ((what ^ had) & WRITES)) return 0;
    announced = had & ~what;
    return !!(had & what & ~WRITES);
}

// The same for a call that names two.
static int both_left_out(unsigned what, int od, const char *old, int nd, const char *new, const void *from) {
    return is_named(what, od, old) && is_named(what, nd, new) && left_out(what, nd, new, from);
}

// The same for what is noted beside the call itself, which takes the mark off.
static int is_left_out(unsigned what, int dir, const char *path, const void *from) {
    what &= ~(unsigned)ITSELF;
    if (!in_stage || !announced || interpreters <= 0 || !from_interpreter(from)) return 0;
    if (what == LOOKS && (announced & TOLD)) return 1;
    return (announced & what & ~WRITES) && is_named(what, dir, path);
}

static void look_is_over(const void *from) {
    if (in_stage && (announced & LOOKS) && from_interpreter(from)) announced &= ~(unsigned)LOOKS;
}

// By a name that ends so the kernel goes through a link there, also for a call that asks for the link itself.
static int goes_through(const char *path) {
    size_t n = strnlen(path, PATH_MAX);
    return n && (path[n - 1] == '/' || (n > 1 && path[n - 1] == '.' && path[n - 2] == '/'));
}

// A note of `first` and a path that was named, made whole, once in a process. `from` is who called, `what` the kind of call
// for left_out.
static void note_with(char kind, struct part first, unsigned what, int dir, const char *path, const void *from) {
    if (!listening() || !path || !*path) return;
    int out = left_out(what & ~ITSELF, dir, path, from);
    if (out == 1) return;
    char as = kind;
    int is_through = (kind == 'l' || kind == 's') && goes_through(path);
    if (what & ITSELF && !is_through && (kind == 'l' || kind == 's')) kind = 'Q';
    const char *more = out == 2 ? "/importlib.metadata" : "";
    if (out == 2) kind = 'i';
    else if (out == 3 && kind == 'd') kind = 'D';
    int before = errno;
    uint64_t hash = hash_of(1469598103934665603u ^ (unsigned char)kind, first.text, first.size);
    int as_named = kind == 'v' || is_whole(path);
    char *room = as_named ? NULL : take_room();
    long size = !room ? (as_named ? (long)strnlen(path, PATH_MAX) : -2) : whole_path(dir, path, room);
    const char *whole = room ? room : path;
    int is_new = size >= 0 && !seen_before(hash_of(hash_of(hash, whole, (size_t)size), more, strlen(more)));
    // An O is noted again after a change of the path, as an r is, and that is forgotten by the path alone.
    if (size >= 0 && kind == 'O') is_new |= !seen_before(hash_of(1469598103934665603u ^ 'r', whole, (size_t)size));
    if (is_new) {
        struct stat s;
        int is_known = as == 'l' && !is_through && !K4(SYS_newfstatat, dir, path, &s, AT_SYMLINK_NOFOLLOW);
        if (is_known) as = S_ISDIR(s.st_mode) ? 'y' : S_ISREG(s.st_mode) ? 'z' : as;
        if (kind == 'Q') first = (struct part){&as, 1};
        put(kind == 'l' ? as : kind, (struct part[]){first, {whole, (size_t)size}, {more, strlen(more)}}, 2 + (out == 2));
    }
    else if (size == -1) lose();
    if (size >= 0) forget_the_other_side(1469598103934665603u, kind, whole, (size_t)size);
    give_room(room);
    errno = before;
}

static void note_at(char kind, unsigned what, int dir, const char *path, const void *from) {
    note_with(kind, (struct part){"", 0}, what, dir, path, from);
}

// Whether the kernel kept a call from what is there, and did not find nothing.
static int refused(int error) { return error == EACCES || error == EPERM || error == EROFS; }

// Whether the kernel read the path, and says something of what is there.
static int is_of_a_path(int error) {
    return refused(error) || error == ENOENT || error == ENOTDIR || error == EEXIST || error == EISDIR || error == ENOTEMPTY;
}

static long without_last_name(const char *whole, long size) {
    while (size > 1 && whole[size - 1] == '/') size--;
    while (size > 1 && whole[size - 1] != '/') size--;
    while (size > 1 && whole[size - 1] == '/') size--;
    return size;
}

// An o for the path or, for a change of its `names`, for its directory: beside the note of a call of the kind `what`.
static void note_rights(int asked, int given, int names, unsigned what, int dir, const char *path, const void *from) {
    int before = errno;
    char *room = listening() && path && *path && !is_left_out(what, dir, path, from) ? take_room() : NULL;
    long size = room ? whole_path(dir, path, room) : -2;
    if (size > 0 && names) size = without_last_name(room, size);
    const char said[2] = {(char)('0' + asked), given ? '1' : '0'};
    if (size > 0 && !seen_before(hash_of(hash_of(1469598103934665603u ^ 'o', said, sizeof said), room, (size_t)size)))
        put('o', (struct part[]){{said, sizeof said}, {room, (size_t)size}}, 2);
    else if (size == -1) lose();
    give_room(room);
    errno = before;
}

#define MOST_LINKS 40  // by way of which the kernel goes

// Puts where the link at this whole path leads, which is the `n` bytes of `next`, in its place, and gives its new size: 0
// where that would be too long.
static long along(char *room, long size, const char *next, long n) {
    long folder = *next == '/' ? 0 : without_last_name(room, size);
    if (folder + n + 2 > ROOM / 2) return 0;
    if (folder > 1) room[folder++] = '/';
    memcpy(room + folder, next, (size_t)n), room[folder + n] = 0;
    return folder + n;
}

// After a call that failed with EACCES: where a directory on the way to what the path leads to may not be searched, an o for
// the first of these, and an l for each link at the end of the path that led there. Whether there is one.
static int closed_above(int error, unsigned what, int dir, const char *path, const void *from) {
    struct stat s;
    if (error != EACCES || !path || is_left_out(what, dir, path, from) || K4(SYS_newfstatat, dir, path, &s, 0) != -EACCES) return 0;
    char *room = listening() ? take_room() : NULL, *next = room ? room + ROOM / 2 : NULL;
    long size = room ? whole_path(dir, path, room) : -1;
    int found = 0;
    if (size > 0) room[size] = 0;
    for (int links = 0; size > 0 && links < MOST_LINKS; links++) {
        for (long i = 1; i < size && !found; i++)
            if (room[i] == '/') {
                room[i] = 0;
                if (K4(SYS_faccessat, AT_FDCWD, room, X_OK, 0) == -EACCES) found = 1, note_rights(X_OK, 0, 0, 0, AT_FDCWD, room, from);
                room[i] = '/';
            }
        long n = found ? 0 : K4(SYS_readlinkat, AT_FDCWD, room, next, PATH_MAX);
        if (n <= 0) break;
        note_at('l', 0, AT_FDCWD, room, from);
        size = along(room, size, next, n);
    }
    give_room(room);
    return found;
}

// After an open for writing or a truncate that failed: where it was refused, the right to write what is there, or to make it.
static void refused_to_write(int error, unsigned what, int dir, const char *path, const void *from) {
    struct stat s;
    if (refused(error) && path && !closed_above(error, what, dir, path, from))
        note_rights(W_OK, 0, K4(SYS_newfstatat, dir, path, &s, 0) == -ENOENT, what, dir, path, from);
}

static const char *value_in(char *const *envp, const char *name, size_t size);

// Whether the path is a name in a directory of PATH, written as whoever looks for a program there writes it.
static int in_a_place_for_programs(const char *path) {
    const char *at = value_in(environ, "PATH=", 5), *slash = at && path ? strrchr(path, '/') : NULL;
    size_t length = slash ? (size_t)(slash - path) : 0;
    while (length) {
        size_t n = strcspn(at, ":");
        if (n == length && !memcmp(at, path, n)) return 1;
        if (!at[n]) break;
        at += n + 1;
    }
    return 0;
}

// Whether this program is a shell that looks for programs by their mode, in a PATH of its own that no variable tells: dash.
static int is_plain_shell(void) {
    const char *name = program_invocation_short_name;
    return name && (!strcmp(name, "sh") || !strcmp(name, "dash"));
}

// Whether the error hangs on the words of the call alone, which are the same in each run, or on what is at the path, on the
// way there or in its file system, which a note of the path covers. Nobody has a terminal here in one run and none in the
// next (ENXIO of /dev/tty). Each other error is one of this moment: no memory, no descriptor left, a full disk, who uses
// the file now.
static int is_of_the_call_or_path(int error) {
    switch (error) {
        case EFAULT: case EBADF: case EINVAL: case ENAMETOOLONG: case ENOSYS: case E2BIG:
        case ENOENT: case ENOTDIR: case EACCES: case EPERM: case EROFS: case ELOOP: case EEXIST: case EISDIR: case ENOTEMPTY:
        case EXDEV: case ENXIO: case ENODEV: case EOPNOTSUPP: case ENODATA: case ERANGE: case ENOEXEC: case 0:
            return 1;
        default:
            return 0;
    }
}

// An e for such a one. Python itself tries again after a signal.
static void note_cause(int error, int dir, const char *path, const void *from) {
    if (is_of_the_call_or_path(error) || (error == EINTR && in_stage && from_interpreter(from))) return;
    note_at('e', 0, dir, path, from);
}

// What a call that failed leaves, whatever the error: s where nothing is at the path, l where something is, also what leads
// nowhere, has not what was asked for, or needs more room for its answer. 0 where the kernel cannot read the path, and
// where it may not search a directory on the way, for which closed_above leaves a note.
static char at_the_path(int dir, const char *path) {
    struct stat s;
    long there = path ? K4(SYS_newfstatat, dir, path, &s, AT_SYMLINK_NOFOLLOW) : -EFAULT;
    return !there ? 'l' : there == -EFAULT || there == -EBADF || there == -EACCES ? 0 : 's';
}

// After such a call: its note.
static void note_failed(int error, unsigned what, int dir, const char *path, const void *from) {
    note_cause(error, dir, path, from);
    char kind = closed_above(error, what, dir, path, from) ? 0 : at_the_path(dir, path);
    if (kind) note_at(kind, what, dir, path, from);
}

// After a look with these flags (AT_SYMLINK_NOFOLLOW): s where it found nothing, l where it found something. A program that looks for another one by its name takes
// the mode of a file too, and goes on to the next place where it may not be run: so that is noted beside.
static _Atomic uint64_t looks;
static long looked(long answer, int flags, int dir, const char *path, const void *from) {
    const unsigned what = LOOKS | (flags & AT_SYMLINK_NOFOLLOW ? ITSELF : 0);
    int error = errno;
    if (in_stage) atomic_fetch_add_explicit(&looks, 1, memory_order_relaxed);
    if (answer >= 0) {
        note_at('l', what, dir, path, from);
        struct stat s;
        if (!in_stage && listening() && path && strchr(path, '/') && (is_plain_shell() || in_a_place_for_programs(path))
            && !K4(SYS_newfstatat, dir, path, &s, 0) && S_ISREG(s.st_mode))
            note_rights(X_OK, K4(SYS_faccessat, dir, path, X_OK, 0) == 0, 0, LOOKS, dir, path, from);
    } else if (error == ENOENT || error == ENOTDIR) note_at('s', what, dir, path, from);
    else note_failed(error, what, dir, path, from);
    look_is_over(from);
    errno = error;
    return answer;
}

// After access and the calls like it: as a look, and which rights it asked for.
static long asked_rights(long answer, int rights, int flags, int dir, const char *path, const void *from) {
    int error = errno;
    looked(answer, flags, dir, path, from);
    if ((rights & (R_OK | W_OK | X_OK)) && (!answer || refused(error)))
        note_rights(rights & (R_OK | W_OK | X_OK), !answer, 0, LOOKS, dir, path, from);
    errno = error;
    return answer;
}

// The import system of a started Python asks for the time of each place of sys.path before it uses its list of names there
// (FileFinder.find_spec calls _path_stat): such a look of a directory is an i for the module that it looks for, the local
// `fullname` of find_spec. Python is asked with the GIL, and only where it runs and no error was pending.
static int is_text(void *object, const char *text) {
    ssize_t size = 0;
    const char *got = object ? python.text(object, &size) : NULL;
    return got && (size_t)size == strlen(text) && !memcmp(got, text, (size_t)size);
}

static void *local_of(void *frame, const char *name) {
    if (importing.variable) return importing.variable(frame, name);
    void *locals = python.attribute(frame, "f_locals");
    void *found = locals ? importing.item(locals, name) : NULL;
    if (locals) python.drop(locals);
    return found;
}

#define TICK 10000000ll  // how much older than its end a write can look: file systems take the time of the last tick

static int64_t nanoseconds(struct timespec t) { return t.tv_sec * 1000000000ll + t.tv_nsec; }
static uint64_t stamp_key(const struct stat *s);
static int installed(const char *path);

// The names in the directories that were looked through last, up to their first dot, as bits of a hash: whether one is
// there is asked for each module that is imported.
static struct {
    uint64_t stamp;  // of the directory then, or 0
    unsigned char names[4096];
} looked_through[8];
static atomic_flag looking_through = ATOMIC_FLAG_INIT;

static uint64_t name_bit(const char *name, size_t size) { return hash_of(1469598103934665603u, name, size) % (8 * sizeof looked_through[0].names); }

static int read_stems(int fd, unsigned char *names) {
    char *room = take_room();
    long got = room ? 0 : -1;
    memset(names, 0, sizeof looked_through[0].names);
    while (room && (got = K3(SYS_getdents64, fd, room, ROOM)) > 0)
        for (long at = 0; at < got;) {
            const struct dirent64 *e = (const void *)(room + at);
            uint64_t bit = name_bit(e->d_name, strcspn(e->d_name, "."));
            names[bit / 8] |= 1 << bit % 8, at += e->d_reclen;
        }
    give_room(room);
    return got == 0;
}

// Whether the directory can have a name of the module: the last part of the module's, alone or before a dot. 1 too where
// that is not known.
static int can_have(int dir, const char *path, const char *module, size_t size) {
    for (size_t i = size; i > 0; i--)
        if (module[i - 1] == '.') {
            module += i, size -= i;
            break;
        }
    struct stat s;
    struct timespec now;
    if (atomic_flag_test_and_set(&looking_through)) return 1;
    int fd = (int)K3(SYS_openat, dir, path, O_RDONLY | O_DIRECTORY | O_CLOEXEC), is_known = 0;
    uint64_t bit = name_bit(module, size), stamp = fd >= 0 && K2(SYS_fstat, fd, &s) == 0 ? stamp_key(&s) : 0;
    __typeof__(&looked_through[0]) one = &looked_through[stamp ? s.st_ino % 8 : 0];
    if (stamp && !(is_known = one->stamp == stamp)) {
        is_known = read_stems(fd, one->names);
        // One that changed a moment ago can change once more and keep its time.
        int is_old = clock_gettime(CLOCK_REALTIME, &now) == 0 && nanoseconds(s.st_ctim) < nanoseconds(now) - TICK;
        one->stamp = is_known && is_old ? stamp : 0;
    }
    int can = !is_known || one->names[bit / 8] >> bit % 8 & 1;
    if (fd >= 0) K1(SYS_close, fd);
    atomic_flag_clear(&looking_through);
    return can;
}

static void asked_for_module(int dir, const char *path, const void *from) {
    if (in_stage || !running.lock || !from_interpreter(from) || !listening()) return;
    if (!importing.running || !importing.running()) return;
    char *room = take_room();
    if (!room) return;
    size_t at = strnlen(path, PATH_MAX), size = 0;
    int had = running.lock(), can = 1;
    if (!python.failed()) {
        void *frame = python.frame(), *back = frame ? importing.back(frame) : NULL;
        void *code = back ? python.code_of(back) : NULL;
        void *file = code ? python.attribute(code, "co_filename") : NULL, *name = code ? python.attribute(code, "co_name") : NULL;
        ssize_t length = 0;
        const char *text = file ? python.text(file, &length) : NULL;
        if (text && asker(text, (size_t)length) == LISTS && is_text(name, "find_spec")) {
            void *module = local_of(back, "fullname");
            const char *got = module ? python.text(module, &length) : NULL;
            if (got && length > 0 && at + 1 + (size_t)length < ROOM)
                memcpy(room, path, at), room[at] = '/', memcpy(room + at + 1, got, (size_t)length), size = at + 1 + (size_t)length,
                can = installed(path) || can_have(dir, path, got, (size_t)length);
            if (module) python.drop(module);
        }
        if (name) python.drop(name);
        if (file) python.drop(file);
        if (code) python.drop(code);
        if (back) python.drop(back);
        if (python.failed()) python.clear();
    }
    running.unlock(had);
    if (size) room[size] = 0, note_at(can ? 'i' : 'j', 0, dir, room, from);
    give_room(room);
}

// After a look of the stat family: as `looked`, and one of the import system of a started Python is for a module.
static long looked_stat(long answer, mode_t mode, int flags, int dir, const char *path, const void *from) {
    int error = errno;
    if (!answer && S_ISDIR(mode)) asked_for_module(dir, path, from), errno = error;
    return looked(answer, flags, dir, path, from);
}

// After a call that reads a link or makes a real path: an l where it had an answer. A readlink that found what is no link
// (EINVAL) has an answer.
static long answered(int worked, unsigned what, int dir, const char *path, const void *from) {
    if (worked) note_at('l', what, dir, path, from);
    else if (errno == ENOENT || errno == ENOTDIR) note_at('s', what, dir, path, from);
    else note_failed(errno, what, dir, path, from);
    look_is_over(from);
    return worked;
}

// How a file looks, as an O and a c have it: who writes it moves its times, and another file in its place has another inode.
#define STAMP 128  // room for one
static size_t look_of(const struct stat *s, char *into) {
    const long parts[] = {(long)s->st_ino, s->st_size, nanoseconds(s->st_mtim), nanoseconds(s->st_ctim), (long)s->st_dev};
    size_t at = 0;
    for (int i = 0; i < 5; i++) at += decimal(into + at, parts[i]), into[at++] = ' ';
    return at;
}

static void note_own(char how, const struct stat *s) {
    char look[1 + STAMP];
    look[0] = how;
    size_t size = 1 + look_of(s, look + 1);
    if (S_ISREG(s->st_mode) && !seen_before(hash_of(1469598103934665603u ^ 'c', look, size))) put('c', &(struct part){look, size}, 1);
}

static void note_own_at(char how, int dir, const char *path, int flags) {
    struct stat s;
    if (listening() && !K4(SYS_newfstatat, dir, path, &s, flags)) note_own(how, &s);
}

// The descriptors that an open to write ever gave. What one of them is when the process lets go of it, the kernel says.
#define WRITTEN 1024
static _Atomic uint64_t written[WRITTEN / 64];

static int is_written(int fd) {
    return fd >= 0 && fd < WRITTEN && (atomic_load_explicit(&written[fd / 64], memory_order_relaxed) >> fd % 64 & 1);
}

static void mark_written(int fd) {
    if (fd >= 0 && fd < WRITTEN && !is_written(fd)) atomic_fetch_or(&written[fd / 64], 1ull << fd % 64);
}

static int is_to_write(long flags) { return flags >= 0 && (flags & O_ACCMODE) != O_RDONLY && !(flags & O_PATH); }

// Before the process lets go of a descriptor.
static void lets_go(int fd) {
    struct stat s;
    if (is_written(fd) && listening() && is_to_write(K3(SYS_fcntl, fd, F_GETFL, 0)) && !K2(SYS_fstat, fd, &s)) note_own('x', &s);
}

// After a call that failed to make a name, since something on the way there is missing or is no directory: an s or an l for
// the directory of the name, where it is that. An open goes through links to the name that it makes.
__attribute__((noinline)) static void note_folder(int error, int goes_through, int dir, const char *path, const void *from) {
    if ((error != ENOENT && error != ENOTDIR) || !path || !*path) return;
    char *room = listening() ? take_room() : NULL, *next = room ? room + ROOM / 2 : NULL;
    long size = room ? whole_path(dir, path, room) : -1;
    if (size > 0) room[size] = 0;
    for (int links = 0; goes_through && size > 0 && links < MOST_LINKS; links++) {
        long n = K4(SYS_readlinkat, AT_FDCWD, room, next, PATH_MAX);
        if (n <= 0) break;
        size = along(room, size, next, n);
    }
    if (size > 0) size = without_last_name(room, size);
    struct stat s;
    if (size > 0) {
        room[size] = 0;
        long there = K4(SYS_newfstatat, AT_FDCWD, room, &s, 0);
        if (there || !S_ISDIR(s.st_mode)) note_at(at_the_path(AT_FDCWD, room) == 'l' ? 'l' : 's', 0, AT_FDCWD, room, from);
    }
    give_room(room);
}

// After a call that failed to make, change or take away a name: what the failure depended on. ENOENT and ENOTDIR can be
// about another part of the path or the other name, so an s only where nothing is there when this looks, else an l. An
// l for a name that was there (EEXIST, EISDIR), a d for a directory that was not empty where it is the one that `lists`, an
// o for a directory on the way that may not be searched, and for each other error what is at the path.
static void failed_at(int error, int lists, unsigned what, int dir, const char *path, const void *from) {
    char kind = 0;
    note_cause(error, dir, path, from);
    if (error == ENOENT || error == ENOTDIR) {
        kind = at_the_path(dir, path) == 'l' ? 'l' : path ? 's' : 0;
    } else if (error == EEXIST || error == EISDIR || (error == ENOTEMPTY && !lists)) kind = 'l';
    else if (error == ENOTEMPTY) kind = 'd';
    else if (what & OPENS || !closed_above(error, what, dir, path, from)) kind = at_the_path(dir, path);
    if (kind) note_at(kind, what, dir, path, from);
}

// The same where the call was to change the names in the directory of the path: an o for that directory where it was refused,
// and what hindered it where the directory is missing or none. It asks for the name itself, and goes through no link there.
static void not_changed(int error, int lists, int makes, unsigned what, int dir, const char *path, const void *from) {
    int out = !is_of_a_path(error) || is_left_out(what, dir, path, from);
    if (refused(error)) note_rights(W_OK, 0, 1, what, dir, path, from);
    failed_at(error, lists, what | ITSELF, dir, path, from);
    if (!out && lists && error == ENOTEMPTY) note_at('l', ITSELF, dir, path, from);
    if (!out && makes) note_folder(error, 0, dir, path, from);
}

static long made(long answer, char kind, unsigned what, int dir, const char *path, const void *from) {
    if (answer == 0) note_at(kind, what, dir, path, from);
    else not_changed(errno, kind == 'g', kind != 'g', what, dir, path, from);
    return answer;
}

// After a rename that worked: an h for the old name, whose file the new name now has, the new name w, and the old one g;
// where the two were swapped (RENAME_EXCHANGE), each is handed on and written. Where it failed, what that depended on, of
// both names.
static long moved(long answer, int od, const char *old, int nd, const char *new, unsigned flags, const void *from) {
    int error = errno, swapped = !!(flags & RENAME_EXCHANGE);
    if (answer == 0) note_own_at('m', nd, new, AT_SYMLINK_NOFOLLOW);
    if (answer == 0 && swapped) note_own_at('m', od, old, AT_SYMLINK_NOFOLLOW);
    if ((answer == 0 || is_of_a_path(error)) && both_left_out(RENAMES, od, old, nd, new, from)) return answer;
    if (answer == 0) {
        note_at('h', 0, od, old, from);
        if (swapped) note_at('h', 0, nd, new, from);
        note_at('w', 0, nd, new, from);
        note_at(swapped ? 'w' : 'g', 0, od, old, from);
    } else not_changed(error, 0, 0, 0, od, old, from), not_changed(error, 1, 1, 0, nd, new, from);
    return answer;
}

static void say_one_file(int od, const char *old, int nd, const char *new) {
    char *room = take_room();
    if (!room) return;
    long size = is_whole(old) ? (long)strnlen(old, PATH_MAX - 1) : whole_path(od, old, room);
    if (size > 0) {
        if (is_whole(old)) memcpy(room, old, (size_t)size);
        room[size] = 0;
        say_whole('H', (struct part){room, (size_t)size + 1}, nd, new, NULL);
    }
    give_room(room);
}

// After a link that worked: an h for the old name, whose file the new name now has too, a w for the new name, and an H for
// both. A link of a descriptor (AT_EMPTY_PATH) has no old name. Where it failed, what that depended on, of both names.
static long linked(long answer, int od, const char *old, int nd, const char *new, const void *from) {
    int error = errno;
    if (answer == 0) note_own_at('m', nd, new, AT_SYMLINK_NOFOLLOW);
    if (answer == 0 && listening() && old && *old && new) say_one_file(od, old, nd, new), errno = error;
    if ((answer == 0 || is_of_a_path(error)) && both_left_out(LINKS, od, old, nd, new, from)) return answer;
    if (answer == 0) note_at('h', 0, od, old, from), note_at('w', 0, nd, new, from);
    else failed_at(error, 0, 0, od, old, from), not_changed(error, 0, 1, 0, nd, new, from);
    return answer;
}

// After a call that took the path, unless it failed with EFAULT or EBADF: a note of its kind.
static long took(long answer, char kind, unsigned what, int dir, const char *path, const void *from) {
    if (answer < 0) note_cause(errno, dir, path, from);
    if (answer >= 0 || (errno != EFAULT && errno != EBADF)) note_at(kind, what, dir, path, from);
    return answer;
}

// Without O_CREAT, O_TRUNC and O_APPEND it changes a part of what somebody made before, so that counts as used too (b). With
// O_TRUNC it does not: so `cp` opens what is there, and where nothing is there it makes the file.
#define KIND(flags) \
    (((flags) & O_ACCMODE) == O_RDONLY ? 'r' \
     : !((flags) & (O_CREAT | O_TRUNC | O_APPEND)) ? 'b' \
     : ((flags) & (O_TRUNC | O_EXCL)) || (((flags) & O_ACCMODE) == O_WRONLY && !((flags) & O_APPEND)) ? 'w' \
     : ((flags) & O_ACCMODE) == O_WRONLY ? 'a' \
     : 'b')

// The names in a directory, from before a call that gives one there or takes one away.

#define LARGE (1 << 20)        // in bytes, a directory whose names are not read: it has some 30,000
#define NAMES (4ul << 20)      // room for the names of one that is smaller

// Reads the names of the open directory into `into`, each as in the note: their size, or -1.
static long read_names(int fd, char *into) {
    size_t used = 0;
    for (;;) {
        size_t at = (used + 7) & ~7ul;
        long got = at < NAMES ? K3(SYS_getdents64, fd, into + at, NAMES - at) : -1;
        if (got <= 0) return got ? -1 : (long)used;
        // What is kept of an entry is shorter than the entry, so it never reaches the next one.
        for (size_t end = at + (size_t)got; at < end;) {
            struct dirent64 *e = (void *)(into + at);
            const char *name = e->d_name;
            at += e->d_reclen;
            if (name[0] == '.' && (!name[1] || (name[1] == '.' && !name[2]))) continue;
            if (e->d_type == DT_UNKNOWN) return -1;
            size_t size = strlen(name) + 1;
            into[used++] = e->d_type == DT_DIR ? 'd' : e->d_type == DT_LNK ? 'l' : 'f';
            memmove(into + used, name, size), used += size;
        }
    }
}

// Memory that one thread gives back and another gets. The kernel puts the two in order, but ThreadSanitizer does not see
// these calls: without this it reports a race.
static _Atomic unsigned given_back;

// Notes the names of a directory, where they are those from the stage's begin. /tmp and the like, where everybody may write,
// are left aside.
static void note_names(const char *folder, size_t size) {
    struct place *p = enter();
    if (!p) return;
    int64_t old = p->notes->began - TICK;
    leave();
    struct stat s, after;
    if (K4(SYS_newfstatat, AT_FDCWD, folder, &s, 0) || !S_ISDIR(s.st_mode) || (s.st_mode & S_ISVTX)) return;
    if (s.st_size >= LARGE || nanoseconds(s.st_mtim) >= old) return;
    int fd = (int)K3(SYS_openat, AT_FDCWD, folder, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return;
    char *all = (char *)K6(SYS_mmap, 0, NAMES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    atomic_load(&given_back);
    if ((unsigned long)all <= -4096ul) {
        long names = read_names(fd, all);
        if (names >= 0 && !K2(SYS_fstat, fd, &after) && nanoseconds(after.st_mtim) == nanoseconds(s.st_mtim))
            put('n', (struct part[]){{folder, size}, {"", 1}, {all, (size_t)names}}, 3);
        atomic_fetch_add(&given_back, 1);
        K2(SYS_munmap, all, NAMES);
    }
    K1(SYS_close, fd);
}

// Before a call that may give `path` a name, or another file or none (`replaces`): a note of the names in its directory.
// The first change of the stage gives the directory a new time, so each process looks at a directory once, and one reads
// its names.
// Whoever comes while another still reads them reads them too: the first to change them has noted them. What Python
// announced its hooks hear.
static void names_before(int dir, const char *path, int replaces, const void *from) {
    if (!listening() || !path) return;
    struct stat s;
    long there = K4(SYS_newfstatat, dir, path, &s, AT_SYMLINK_NOFOLLOW);  // the kernel can read the path, or it is left alone
    if ((there != -ENOENT && (there || !replaces)) || is_left_out(CHANGES, dir, path, from)) return;
    char *room = free_room();
    long size = room ? without_last_name(room, whole_path(dir, path, room)) : -1;
    if (size > 0) {
        room[size] = 0;
        uint64_t hash = hash_of(1469598103934665603u ^ 'n', room, (size_t)size);
        if (!is_seen(hash)) note_names(room, (size_t)size), seen_before(hash);
    }
    give_room(room);
}

// A note of this kind of a name and of the path of what `fd` has, where that is another one and has a path. A name that the
// stage gave something itself says nothing of what that leads to, and where a link leads can change before the notes are read.
static void say_led(char kind, char how, int fd, int dir, const char *path) {
    char link[32], *real = take_room(), *name = real ? take_room() : NULL;
    proc_fd(link, fd);
    long end = name ? led_to(link, real) : -1, size = end < 0 ? -1 : is_whole(path) ? (long)strnlen(path, PATH_MAX - 1) : whole_path(dir, path, name);
    if (size > 0) {
        if (is_whole(path)) memcpy(name, path, (size_t)size);
        name[size++] = 0;
        uint64_t hash = hash_of(1469598103934665603u ^ (unsigned char)kind ^ (uint64_t)(unsigned char)how << 8, name, (size_t)size);
        int is_itself = size == end + 1 && !memcmp(name, real, (size_t)end);
        if (!is_itself && !seen_before(hash_of(hash, real, (size_t)end)))
            put(kind, (struct part[]){{&how, how != 0}, {name, (size_t)size}, {real, (size_t)end}}, 3);
    }
    give_room(name), give_room(real);
}

// After an open to read, or a list, that worked: an R where what `fd` has is not what is at the path itself. One look of
// the kernel, and one more of the descriptor where nobody has looked at that yet.
static void led_by(int fd, const struct stat *known, int dir, const char *path) {
    struct stat own, named;
    if (!known && (!listening() || K2(SYS_fstat, fd, &own))) return;
    const struct stat *s = known ? known : &own;
    if (!K4(SYS_newfstatat, dir, path, &named, AT_SYMLINK_NOFOLLOW) && named.st_ino == s->st_ino && named.st_dev == s->st_dev) return;
    say_led('R', 0, fd, dir, path);
}

// After an open for writing that worked, where its path is a symbolic link: an l for the link, and what it opened for, for
// the file that `fd` tells it opened; a W where Python announced it. 0 where its path is no link. Where the path is no more
// what was opened, it can have been one: what it opened for counts for the file of `fd` too, and the answer is 0. Two looks.
static int through_link(long fd, int flags, int dir, const char *path, const void *from) {
    struct stat s, own;
    if (fd < 0 || KIND(flags) == 'r' || (flags & (O_NOFOLLOW | O_PATH)) || (flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL))
        return 0;
    if (!listening()) return 0;
    int is_there = !K4(SYS_newfstatat, dir, path, &s, AT_SYMLINK_NOFOLLOW), is_link = is_there && S_ISLNK(s.st_mode);
    if (is_there && !is_link && (K2(SYS_fstat, fd, &own) || (own.st_ino == s.st_ino && own.st_dev == s.st_dev))) return 0;
    if (!is_link && is_left_out(OPENS | WRITES, dir, path, from)) return say_led('W', KIND(flags), (int)fd, dir, path), 0;
    if (is_link && left_out(OPENS | WRITES, dir, path, from)) return say_led('W', KIND(flags), (int)fd, dir, path), 1;
    char link[32], *room = take_room();
    proc_fd(link, (int)fd);
    long size = room ? led_to(link, room) : -1;
    if (size > 0) room[size] = 0;
    if (is_link) note_at('l', 0, dir, path, from);
    if (size > 0) note_at(KIND(flags), 0, AT_FDCWD, room, from);
    else if (is_link) note_at(KIND(flags), 0, dir, path, from);
    give_room(room);
    return is_link;
}

// After an open that worked: of which file it was, where that was one to write.
static void to_write(long fd, int flags) {
    struct stat s;
    if (!is_to_write(flags) || !listening()) return;
    mark_written((int)fd);
    if (fd < 0) put('c', &(struct part){"?", 1}, 1);
    else if (!K2(SYS_fstat, fd, &s)) note_own(flags & O_TRUNC || (flags & O_CREAT && flags & O_EXCL) ? 'w' : 'b', &s);
}

// After an open that gave the descriptor `fd`, or -1 where it is not in this process: what it opened for, but a file to
// write anew only where it worked, since one that was there is not new; where it failed, what that depended on. One that
// asks for a directory and finds none reads nothing: it is a look, and so is one that finds a directory, whose names a
// list gives. An unnamed file (O_TMPFILE) asks for its directory.
static long opened_as(long answer, long fd, int flags, int dir, const char *path, const void *from) {
    struct stat s;
    const unsigned what = OPENS | ((flags & O_ACCMODE) == O_RDONLY ? 0 : WRITES);
    int unnamed = (flags & O_TMPFILE) == O_TMPFILE, error = errno;
    int looks = error == EISDIR || (flags & (O_DIRECTORY | O_NOFOLLOW | O_CREAT)) || error == ELOOP;
    int stays = flags & O_NOFOLLOW || (flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL);
    int out = (answer < 0 && !is_of_a_path(error)) || is_left_out(what, dir, path, from);
    const unsigned at = what | (stays ? ITSELF : 0);
    int is_read = fd >= 0 && KIND(flags) == 'r' && listening() && !K2(SYS_fstat, fd, &s);
    if (answer >= 0) to_write(fd, flags);
    if (answer < 0 && (unnamed || KIND(flags) != 'r')) refused_to_write(error, what, dir, path, from), errno = error;
    if (is_read && stays && !out && S_ISREG(s.st_mode)) note_at('l', ITSELF, dir, path, from);
    if (unnamed && answer >= 0) note_at('l', what, dir, path, from);
    else if (answer < 0 && (unnamed || looks || KIND(flags) != 'r')) {
        failed_at(error, 0, at, dir, path, from);
        if (flags & O_CREAT && !out) note_folder(error, !stays, dir, path, from);
    } else if (is_read && !S_ISREG(s.st_mode) && (S_ISDIR(s.st_mode) || S_ISLNK(s.st_mode))) took(answer, 'l', at, dir, path, from);
    else if (!through_link(fd, flags, dir, path, from)) {
        if (is_read) led_by((int)fd, &s, dir, path);
        char look[STAMP];
        if (is_read && S_ISREG(s.st_mode)) return note_with('O', (struct part){look, look_of(&s, look)}, what, dir, path, from), answer;
        int is_nothing = answer < 0 && KIND(flags) == 'r' && (error == ENOENT || error == ENOTDIR);
        took(answer, is_nothing ? 'u' : KIND(flags), what, dir, path, from);
    }
    return answer;
}

static long opened(long answer, int flags, int dir, const char *path, const void *from) {
    return opened_as(answer, answer, flags, dir, path, from);
}

// What was found of a program or a library, kept in `known`.

enum verdict { HEARD = 1, NO_LOADER, GO, OWN_CALLS, OTHER_MACHINE, SANITIZER, OTHER_LOADER };

static const char *const WHY[] = {
    [NO_LOADER] = "it does not load the C library",
    [GO] = "it is a program of Go and calls the kernel itself",
    [OWN_CALLS] = "its machine code calls the kernel itself",
    [OTHER_MACHINE] = "it is a program of 32 bits or for another machine",
    [SANITIZER] = "its sanitizer's library has to come before any other",
    [OTHER_LOADER] = "it loads another C library",
};
#define RIGHTS 8  // more rights than its user: from the file's mode, so never kept
#define UNSEEN 9  // not looked at, so never kept
static const char MORE_RIGHTS[] = "it has more rights than its user", NOT_SEEN[] = "it was not looked at";

static const char *why_of(int verdict) { return verdict == RIGHTS ? MORE_RIGHTS : verdict == UNSEEN ? NOT_SEEN : WHY[verdict]; }

static int known_verdict(struct place *p, uint64_t key) {
    for (unsigned i = 0; i < 16; i++) {
        uint64_t one = atomic_load_explicit(&p->notes->known[((key >> 3) + i) % KNOWN], memory_order_relaxed);
        if (!one) return 0;
        if ((one & ~7ull) == (key & ~7ull)) return (int)(one & 7);
    }
    return 0;
}

static void keep_verdict(_Atomic uint64_t *known, uint64_t key, int verdict) {
    uint64_t one = (key & ~7ull) | (uint64_t)verdict;
    for (unsigned i = 0; i < 16; i++) {
        uint64_t there = 0;
        if (atomic_compare_exchange_strong(&known[((key >> 3) + i) % KNOWN], &there, one) || (there & ~7ull) == (key & ~7ull)) return;
    }
}

static uint64_t stamp_key(const struct stat *s) {
    uint64_t parts[7] = {s->st_dev, s->st_ino, (uint64_t)s->st_size, (uint64_t)s->st_mtim.tv_sec, (uint64_t)s->st_mtim.tv_nsec,
                         (uint64_t)s->st_ctim.tv_sec, (uint64_t)s->st_ctim.tv_nsec};
    uint64_t key = hash_of(1469598103934665603u, (const char *)parts, sizeof parts);
    return key & ~7ull ? key : 8;
}

// Where the instruction syscall (0f 05) stands next, or NULL. The libraries that a stage loads can have 50 MB of code, and
// memmem takes them byte by byte: ten times as long, while the stage waits.
static const unsigned char *next_syscall(const unsigned char *c, const unsigned char *end) {
    const __m128i first = _mm_set1_epi8(0x0f), second = _mm_set1_epi8(0x05);
    for (; end - c > 16; c += 16) {
        __m128i here = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)c), first);
        __m128i next = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(c + 1)), second);
        int found = _mm_movemask_epi8(_mm_and_si128(here, next));
        if (found) return c + __builtin_ctz((unsigned)found);
    }
    for (; end - c > 1; c++)
        if (c[0] == 0x0f && c[1] == 0x05) return c;
    return NULL;
}

// The length of the instruction at c, where that only gives a register a value: a mov, xor or lea. *to gets the number of the
// register, and *value the number that it gets, or GIVEN where that comes from another register or from memory. 0 for any
// other. At the end stands an instruction syscall, so one byte more can be read.
enum { GIVEN = -1, NO_NUMBER = -2 };
static int sets_at(const unsigned char *c, const unsigned char *end, int *to, int *value) {
    const unsigned char *at = c;
    int rex = (*at & 0xf0) == 0x40 ? *at++ : 0;
    *value = 0;
    if (at < end && (*at & 0xf8) == 0xb8) {
        int size = 1 + (rex & 8 ? 8 : 4);
        *to = (*at & 7) | (rex & 1) << 3;
        if (end - at < size) return 0;
        memcpy(value, at + 1, sizeof *value);
        return (int)(at - c) + size;
    }
    if (end - at < 2) return 0;
    int what = *at++, mode = *at++, kind = mode >> 6, memory = mode & 7;
    int reads = what == 0x8b || what == 0x8d || what == 0x63 || what == 0x33;
    if (!reads && (kind != 3 || (what != 0x89 && what != 0x31 && what != 0xc7))) return 0;
    *to = reads ? (mode >> 3 & 7) | (rex & 4) << 1 : memory | (rex & 1) << 3;
    if (kind != 3) {
        int base = memory == 4 ? *at++ & 7 : memory;
        at += kind == 1 ? 1 : kind == 2 || base == 5 ? 4 : 0;
    }
    if (what == 0x8b || what == 0x89) *value = GIVEN;
    if (what == 0xc7) at += 4;
    if (at > end) return 0;
    if (what == 0xc7) memcpy(value, at - 4, sizeof *value);
    return (int)(at - c);
}

// The number of the call that the instruction syscall at c makes: what rax got last, where between that and c only other
// registers get a value. NO_NUMBER where it does not look so.
static int number_of_call(const unsigned char *code, const unsigned char *c) {
    int number = NO_NUMBER;
    for (long back = 2; back <= 48 && c - back >= code; back++) {
        const unsigned char *at = c - back;
        int to, value, next, size = sets_at(at, c, &to, &value);
        if (!size || to != 0) continue;
        do at += size;
        while (at < c && (size = sets_at(at, c, &to, &next)) && to != 0);
        if (at != c) continue;
        if (value != GIVEN) return value;
        number = GIVEN;
    }
    return number;
}

// Does machine code open files by an instruction of its own? Then the C library has no part in it. The mark: the number of
// openat or openat2 is loaded (b8 nn nn 00 00) at most 24 bytes before the instruction syscall (0f 05), or that of the old
// open, which is 2 and stands there by chance in large libraries too, where nothing but registers is set in between. A
// program that makes whatever call it is told to has the mark as well. A library has not: that of OpenMP waits so.
static int has_mark(const unsigned char *code, size_t size, int is_program) {
    for (const unsigned char *c = code; (c = next_syscall(c, code + size)); c += 2) {
        for (long back = 5; back <= 29 && c - back >= code; back++)
            if (c[-back] == 0xb8 && c[-back + 2] < 2 && !c[-back + 3] && !c[-back + 4]) {
                int number = c[-back + 1] | c[-back + 2] << 8;
                if (number == SYS_openat || number == SYS_openat2) return 1;
                break;
            }
        int number = number_of_call(code, c);
        if (number == SYS_open || (number == GIVEN && is_program)) return 1;
    }
    return 0;
}

static int file_has_mark(int fd, const Elf64_Phdr *h, int count) {
    for (int i = 0; i < count; i++) {
        if (h[i].p_type != PT_LOAD || !(h[i].p_flags & PF_X)) continue;
        size_t before = h[i].p_offset % 4096, size = h[i].p_filesz + before;
        void *code = (void *)K6(SYS_mmap, 0, size, PROT_READ, MAP_PRIVATE, fd, h[i].p_offset - before);
        if ((unsigned long)code > -4096ul) return 1;  // nobody looked: say so rather than nothing
        int found = has_mark((unsigned char *)code + before, h[i].p_filesz, 1);
        K2(SYS_munmap, code, size);
        if (found) return 1;
    }
    return 0;
}

// Whether the program needs a sanitizer's library (DT_NEEDED), whose runtime does not start where another comes before.
static int needs_sanitizer(int fd, const Elf64_Phdr *h, int count, unsigned char *room) {
    const Elf64_Phdr *dynamic = NULL;
    for (int i = 0; i < count; i++)
        if (h[i].p_type == PT_DYNAMIC) dynamic = &h[i];
    if (!dynamic) return 0;
    long m = K4(SYS_pread64, fd, room, 7168, dynamic->p_offset);
    if (m > (long)dynamic->p_filesz) m = (long)dynamic->p_filesz;
    const Elf64_Dyn *d = (const void *)room;
    long entries = m > 0 ? m / (long)sizeof *d : 0;
    uint64_t strings = 0;
    for (long j = 0; j < entries && d[j].d_tag != DT_NULL; j++)
        if (d[j].d_tag == DT_STRTAB) strings = d[j].d_un.d_ptr;
    for (int i = 0; i < count; i++) {
        if (h[i].p_type != PT_LOAD || strings < h[i].p_vaddr || strings >= h[i].p_vaddr + h[i].p_filesz) continue;
        uint64_t at = strings - h[i].p_vaddr + h[i].p_offset;
        for (long j = 0; j < entries && d[j].d_tag != DT_NULL; j++) {
            char name[16];
            long got = d[j].d_tag == DT_NEEDED ? K4(SYS_pread64, fd, name, sizeof name, at + d[j].d_un.d_val) : 0;
            if ((got >= 8 && !memcmp(name, "libasan.", 8)) || (got >= 16 && !memcmp(name, "libclang_rt.asan", 16))) return 1;
        }
        break;
    }
    return 0;
}

static int verdict_of_elf(int fd, unsigned char *room, long n) {
    const Elf64_Ehdr *e = (const void *)room;
    if (room[EI_CLASS] != ELFCLASS64 || e->e_machine != EM_X86_64) return OTHER_MACHINE;
    if (e->e_phoff + (size_t)e->e_phnum * sizeof(Elf64_Phdr) > (size_t)n) return HEARD;
    const Elf64_Phdr *h = (const void *)(room + e->e_phoff);
    int verdict = NO_LOADER;
    for (int i = 0; i < e->e_phnum; i++) {
        if (h[i].p_type == PT_INTERP) {
            char *loader = (char *)room + 4096;
            long m = K4(SYS_pread64, fd, loader, PATH_MAX - 1, h[i].p_offset);
            loader[m > 0 ? m : 0] = 0;
            const char *name = strrchr(loader, '/');
            verdict = name && !strncmp(name, "/ld-linux-x86-64.so", 19) ? HEARD : OTHER_LOADER;
        } else if (h[i].p_type == PT_NOTE) {
            unsigned char *notes = room + 8192;
            long m = K4(SYS_pread64, fd, notes, 1024, h[i].p_offset);
            if (m > (long)h[i].p_filesz) m = (long)h[i].p_filesz;
            for (long at = 0; at + 16 <= m; at += 4)
                if (!memcmp(notes + at, "\4\0\0\0", 4) && !memcmp(notes + at + 8, "\4\0\0\0Go\0\0", 8)) return GO;
        }
    }
    if (verdict == HEARD && needs_sanitizer(fd, h, e->e_phnum, room + 9216)) verdict = SANITIZER;
    if (verdict == HEARD && file_has_mark(fd, h, e->e_phnum)) verdict = OWN_CALLS;
    return verdict;
}

// Whether this process has the file open, or that can't be told.
static int held_here(const struct stat *s, char *room) {
    int dir = (int)K3(SYS_openat, AT_FDCWD, "/proc/thread-self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0) return 1;
    long n = 0;
    int held = 0;
    while (!held && (n = K3(SYS_getdents64, dir, room, ROOM)) > 0)
        for (long at = 0; at < n && !held; at += ((struct dirent64 *)(room + at))->d_reclen) {
            const char *name = ((struct dirent64 *)(room + at))->d_name;
            if (*name < '0' || *name > '9') continue;
            int fd = 0;
            while (*name >= '0' && *name <= '9') fd = fd * 10 + *name++ - '0';
            struct stat t;
            held = fd != dir && K2(SYS_fstat, fd, &t) == 0 && t.st_dev == s->st_dev && t.st_ino == s->st_ino;
        }
    K1(SYS_close, dir);
    return held || n < 0;
}

// Why this library would not hear that program: a verdict, RIGHTS, UNSEEN, 0 where it hears it, or -1 where the path
// can't be read. Where `given` is a descriptor, the program is looked at by it, and `path` names it.
static int deaf(int given, const char *path, int depth) {
    struct stat s;
    long got = given >= 0 ? K2(SYS_fstat, given, &s) : K4(SYS_newfstatat, AT_FDCWD, path, &s, 0);
    if (got == -EFAULT) return -1;
    if (got < 0 || !S_ISREG(s.st_mode)) return 0;
    if (((s.st_mode & S_ISUID) && s.st_uid != (uid_t)K0(SYS_geteuid)) || ((s.st_mode & S_ISGID) && s.st_gid != (gid_t)K0(SYS_getegid)))
        return RIGHTS;
    uint64_t key = stamp_key(&s);
    struct place *p = enter();
    int verdict = p ? known_verdict(p, key) : 0;
    if (verdict) {
        leave();
        return verdict == HEARD ? 0 : verdict;
    }
    unsigned char *room = (unsigned char *)take_room();
    int fd = given >= 0 || !room || held_here(&s, (char *)room)
                 ? given
                 : (int)K3(SYS_openat, AT_FDCWD, path, O_RDONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC);
    long n = room && fd >= 0 ? K4(SYS_pread64, fd, room, 4096, 0) : -1;
    if (n < 0) {
        verdict = UNSEEN;
    } else if (n > 4 && !memcmp(room, ELFMAG, 4)) {
        verdict = verdict_of_elf(fd, room, n);
        if (verdict == HEARD && (given >= 0 ? K4(SYS_fgetxattr, fd, "security.capability", 0, 0)
                                            : K4(SYS_getxattr, path, "security.capability", 0, 0)) >= 0)
            verdict = RIGHTS;
        if (p && verdict != RIGHTS) keep_verdict(p->notes->known, key, verdict);
    } else if (n > 2 && room[0] == '#' && room[1] == '!' && depth < 4) {
        char *at = (char *)room + 2;
        room[n < 4096 ? n : 4095] = 0;
        at += strspn(at, " \t");
        at[strcspn(at, " \t\r\n")] = 0;
        if (*at) {
            if (p) leave(), p = NULL;
            note_at('r', 0, AT_FDCWD, at, NULL);
            if (!installed(at) && K4(SYS_faccessat, AT_FDCWD, at, X_OK, 0) == 0) note_rights(X_OK, 1, 0, 0, AT_FDCWD, at, NULL);
            verdict = deaf(-1, at, depth + 1);
        }
    }
    if (fd >= 0 && fd != given) K1(SYS_close, fd);
    give_room((char *)room);
    if (p) leave();
    return verdict == HEARD ? 0 : verdict;
}

// Loaded libraries whose machine code calls the kernel itself (L), and those that are not installed, whose content the
// loader read (r). Each is looked at once in a process; the answer about the mark is kept by its build id, or by the stamp
// of its file where it has none.

static char self[PATH_MAX];
static size_t self_size;

// The libraries of this process, in the order in which dl_iterate_phdr has them. A pass over them finds each where it was
// in the last one, and only one that came since is looked at.
struct library {
    uintptr_t base;
    const void *headers;
    uint64_t name;   // its hash: another library can come to the place of one that was closed
    uintptr_t slot;  // of its tables, one that holds ours, to see that it still does
    void *ours;
    int marked, project, deaf;
};
static struct library libraries[4096];
static int library_count;
static unsigned long long library_adds, library_subs;
static _Atomic int is_due;  // one was loaded by its name alone: from then on each dlsym looks whether another has come
static _Atomic int at_tables;  // the thread whose pass over the libraries runs, or 0
static _Atomic int loads;  // so many threads load one by its path: see dlopen_first

// pthread_mutex_lock would do, but before glibc 2.34 it is in libpthread, and each program that a stage starts would have to
// load that. Who holds it asks the loader for nothing that it does under its own lock, so that what a library does as it is
// loaded can wait for it too. But a dlsym can come from a walk over the loader's list (dl_iterate_phdr), for which the pass
// waits: that one gives up. 0 then, and in a signal handler of the thread that holds it.
static int take_tables(int gives_up) {
    static const struct timespec limit = {2, 0};
    int me = (int)K0(SYS_gettid);
    for (int held = 0; !atomic_compare_exchange_strong(&at_tables, &held, me); held = 0) {
        if (held == me) return 0;
        // FUTEX_WAIT_PRIVATE, while it has this value
        if (K4(SYS_futex, &at_tables, 128, held, gives_up ? &limit : NULL) == -ETIMEDOUT) return 0;
    }
    return 1;
}

static void give_tables(void) {
    atomic_store(&at_tables, 0);
    K3(SYS_futex, &at_tables, 129, 1);  // FUTEX_WAKE_PRIVATE
}

static void load_ends(void) {
    int before = atomic_load(&loads);
    while (before > 0 && !atomic_compare_exchange_weak(&loads, &before, before - 1)) {}
    if (before == 1) K3(SYS_futex, &loads, 129, INT_MAX);
}

// Until nobody loads a library by its path, or it would be one that nobody could hear. The load can wait for what this
// thread holds, and its thread can be ended meanwhile: then it is called just that.
static void wait_for_loads(void) {
    struct timespec until;
    if (atomic_load(&loads) <= 0 || clock_gettime(CLOCK_MONOTONIC, &until)) return;
    until.tv_sec += 10;
    for (int left; (left = atomic_load(&loads)) > 0;)  // FUTEX_WAIT_BITSET_PRIVATE, which takes the time when it ends
        if (K6(SYS_futex, &loads, 137, left, &until, NULL, -1) == -ETIMEDOUT) atomic_store(&loads, 0);
}

// For another thread the loader still fills the tables of this library.
#define UNFILLED (-1)
static int put_in_tables(const struct dl_phdr_info *info, struct library *one);

static uint64_t build_id_key(const struct dl_phdr_info *info) {
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type != PT_NOTE) continue;
        const char *at = (const char *)(info->dlpi_addr + h->p_vaddr), *end = at + h->p_memsz;
        while (at + sizeof(ElfW(Nhdr)) <= end) {
            const ElfW(Nhdr) *note = (const void *)at;
            const char *name = at + sizeof *note, *desc = name + ((note->n_namesz + 3) & ~3u);
            if (note->n_type == NT_GNU_BUILD_ID && note->n_namesz == 4 && !memcmp(name, "GNU", 4) && desc + note->n_descsz <= end) {
                uint64_t key = hash_of(0x6c62272e07bb0142u, desc, note->n_descsz);
                return key & ~7ull ? key : 8;
            }
            at = desc + ((note->n_descsz + 3) & ~3u);
        }
    }
    return 0;
}

// Or one that it loads for itself, at any time and in any thread: those read what is the system's alone.
static int is_of_the_c_library(const struct dl_phdr_info *info) {
    const char *name = strrchr(info->dlpi_name, '/');
    return name && (!strcmp(name, "/libc.so.6") || !strncmp(name, "/ld-linux", 9) || !strncmp(name, "/libnss_", 8) ||
                    !strcmp(name, "/libgcc_s.so.1") || strstr(info->dlpi_name, "/gconv/"));
}

static int memory_has_mark(const struct dl_phdr_info *info) {
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type == PT_LOAD && (h->p_flags & PF_X) && has_mark((const void *)(info->dlpi_addr + h->p_vaddr), h->p_filesz, 0))
            return 1;
    }
    return 0;
}

// In the process of a stage, what the host says: the root, and then each place where something is installed, each with a
// null at its end (watch_places).
static char places[65536];
static int places_changed;

static int installed(const char *path) {
    if (!*places) return !strncmp(path, "/usr/", 5) || !strncmp(path, "/lib/", 5) || !strncmp(path, "/lib64/", 7);
    size_t size = strlen(places);
    int inside = !strncmp(path, places, size);
    for (const char *place = places + size + 1; *place; place += strlen(place) + 1)
        if ((!inside || !strncmp(place, places, size)) && !strncmp(path, place, strlen(place))) return 1;
    return 0;
}

#define NO_TABLE "its table of functions can't be changed"
#define TOO_LATE "it was loaded by its name alone, and what it did before anybody saw that is not known"

static void say_library(const char *path, const struct library *one) {
    if (one->marked) note_at('L', 0, AT_FDCWD, path, NULL);
    if (one->project) note_at('r', 0, AT_FDCWD, path, NULL);
    if (one->deaf) say_whole('U', (struct part){"", 0}, AT_FDCWD, path, NO_TABLE);
}

static int read_kept(struct place *p);
static int asks_kept;  // this pass has not yet asked what other processes found

static int calls_the_kernel(const struct dl_phdr_info *info) {
    uint64_t key = build_id_key(info);
    struct stat s;
    if (!key && K4(SYS_newfstatat, AT_FDCWD, info->dlpi_name, &s, 0) == 0) key = stamp_key(&s);
    struct place *p = enter();
    int verdict = p && key ? known_verdict(p, key) : 0;
    if (!verdict && p && key && asks_kept) {  // the processes of a run start together, before the first of them knows any
        asks_kept = 0;
        if (read_kept(p)) verdict = known_verdict(p, key);
    }
    if (!verdict) {
        verdict = memory_has_mark(info) ? OWN_CALLS : HEARD;
        if (p && key) keep_verdict(p->notes->known, key, verdict);
    }
    if (p) leave();
    return verdict == OWN_CALLS;
}

// IF_NEW: where nothing was loaded or closed since the last pass, there is none. LOADED: this thread loaded one, which
// another thread may have seen half done. BEGIN: the notes of a new stage get what is known of each. LAST: whatever is
// new came where nobody could see it.
enum when { IF_NEW, LOADED, BEGIN, LAST };
struct pass {
    enum when when;
    int at, is_closed, is_unfilled;
};

static int look_at_library(struct dl_phdr_info *info, size_t size, void *state) {
    (void)size;
    struct pass *pass = state;
    int at = pass->at++, is_program = at == 0;
    if (is_program) {
        if (pass->when != LOADED && pass->when != BEGIN && info->dlpi_adds == library_adds && info->dlpi_subs == library_subs) return 1;
        pass->is_closed = info->dlpi_subs != library_subs;
        library_adds = info->dlpi_adds, library_subs = info->dlpi_subs;
    }
    if (at >= (int)(sizeof libraries / sizeof *libraries)) return lose(), 1;
    struct library *one = &libraries[at];
    uint64_t name = 0;
    int is_known = 0;
    for (int i = at; i < library_count && !is_known; i++) {
        if (libraries[i].base != info->dlpi_addr || libraries[i].headers != info->dlpi_phdr) continue;
        if (pass->is_closed && libraries[i].name != (name = hash_of(0, info->dlpi_name, strlen(info->dlpi_name)))) continue;
        struct library found = libraries[i];
        libraries[i] = *one, *one = found;
        is_known = 1;
    }
    int is_whole = is_known && (!one->slot || *(void **)one->slot == one->ours);
    if (is_whole && (pass->when != BEGIN || !(one->name || one->slot))) return 0;
    int is_file = strchr(info->dlpi_name, '/') != NULL;
    if (!is_known) *one = (struct library){.base = info->dlpi_addr, .headers = info->dlpi_phdr};
    if (at >= library_count) library_count = at + 1;
    if (info->dlpi_addr == (uintptr_t)__ehdr_start || info->dlpi_addr == getauxval(AT_BASE) || is_of_the_c_library(info) ||
        (!is_file && !is_program))
        return 0;
    if (in_stage && !is_whole && (one->deaf = put_in_tables(info, one)) == UNFILLED) {
        one->deaf = 0;
        one->headers = NULL;  // so it is new to the next pass too
        pass->is_unfilled = 1;
        if (pass->when != LAST) return 0;
    }
    if (!is_file) return 0;
    if (!is_known) {
        one->name = name ? name : hash_of(0, info->dlpi_name, strlen(info->dlpi_name));
        one->marked = calls_the_kernel(info);
    }
    if (!is_known || places_changed) one->project = !installed(info->dlpi_name);
    if (!is_known || pass->when == BEGIN) say_library(info->dlpi_name, one);
    if (!is_known && in_stage && pass->when == LAST)
        say_whole('U', (struct part){"", 0}, AT_FDCWD, info->dlpi_name, TOO_LATE);
    return 0;
}

extern int __register_atfork(void (*)(void), void (*)(void), void (*)(void), void *);  // pthread_atfork, without its start files
static void in_a_fork(void) {
    atomic_store(&at_tables, 0), atomic_store(&loads, 0);
    is_unknown_fork = !python_forks;
    python_forks = 0;
}
static void after_a_fork(void) { python_forks = 0; }

static void look_at_libraries(enum when when) {
    if (!listening()) return;
    int before = errno;
    int locks = in_stage;
    if (locks && !take_tables(when == IF_NEW)) return;
    asks_kept = 1;
    struct pass pass = {when, 0, 0, 0};
    dl_iterate_phdr(look_at_library, &pass);
    if (pass.at > 1) library_count = pass.at;
    if (pass.is_unfilled) library_adds = 0, atomic_store(&is_due, 1);
    if (when == BEGIN) places_changed = 0;
    if (locks) give_tables();
    errno = before;
}

// Programs that are started get this library and the notes, as two variables. What the caller gave is read by copies
// that the kernel makes: where it can't be read, it goes to the call as it is, which fails with EFAULT, and the note is
// lost.

static size_t count_of(char *const *envp) {
    size_t n = 0;
    while (envp && envp[n]) n++;
    return n;
}

static const char *value_in(char *const *envp, const char *name, size_t size) {
    for (size_t i = 0; envp && envp[i]; i++)
        if (!strncmp(envp[i], name, size)) return envp[i] + size;
    return NULL;
}

static long copy_in(long me, void *into, const void *from, size_t size) {
    struct iovec local = {into, size}, remote = {(void *)from, size};
    return K6(SYS_process_vm_readv, me, &local, 1, &remote, 1, 0);
}

// How many pointers come before the NULL that ends `list`, or -1 where they can't be read.
static long count_safely(long me, char *const *list, char *room) {
    if ((uintptr_t)list & 7) return -1;
    for (size_t n = 0;;) {
        size_t size = 4096 - ((uintptr_t)(list + n) & 4095);
        if (copy_in(me, room, list + n, size) != (long)size) return -1;
        for (size_t i = 0; i < size / sizeof *list; i++)
            if (!((char **)room)[i]) return (long)(n + i);
        n += size / sizeof *list;
    }
}

// Whether each of `count` strings can be read as far as hand_on compares them.
static int starts_readable(long me, char *const *list, size_t count, char *room) {
    enum { BATCH = 256, START = sizeof WATCH - 1 };
    struct iovec *local = (struct iovec *)room, *remote = local + BATCH;
    char *copies = (char *)(remote + BATCH);
    for (size_t first = 0; first < count; first += BATCH) {
        size_t n = count - first < BATCH ? count - first : BATCH;
        long total = 0;
        for (size_t i = 0; i < n; i++) {
            size_t size = 4096 - ((uintptr_t)list[first + i] & 4095);
            local[i] = (struct iovec){copies + START * i, size < START ? size : START};
            remote[i] = (struct iovec){list[first + i], local[i].iov_len};
            total += (long)local[i].iov_len;
        }
        if (K6(SYS_process_vm_readv, me, local, n, remote, n, 0) != total) return 0;
        for (size_t i = 0; i < n; i++)
            if (local[i].iov_len < START && !memchr(local[i].iov_base, 0, local[i].iov_len) &&
                copy_in(me, copies, list[first + i], START) != START)
                return 0;
    }
    return 1;
}

// The string at `from` copied into `into` of `size` bytes: its length, or -1 where it can't be read or does not fit.
static long copy_string(long me, char *into, const char *from, size_t size) {
    for (size_t n = 0; n < size;) {
        size_t part = 4096 - ((uintptr_t)(from + n) & 4095);
        if (part > size - n) part = size - n;
        if (copy_in(me, into + n, from + n, part) != (long)part) return -1;
        char *end = memchr(into + n, 0, part);
        if (end) return end - into;
        n += part;
    }
    return -1;
}

// The variables made for the last start in this thread. A child of vfork leaves them to its parent, which unmaps them at
// its next start.
static __thread struct {
    char *const *at;
    long process;
} made_for __attribute__((tls_model("initial-exec")));

static void let_go(char *const *made) {
    if (made_for.at == made) made_for.at = NULL;
    size_t *start = (size_t *)made - 1;
    K2(SYS_munmap, start, *start);
}

static char *const *made_variables(long me, struct place *p, char *const *envp, char *room) {
    long count = envp ? count_safely(me, envp, room) : 0;
    if (count < 0 || !starts_readable(me, envp, (size_t)count, room)) return NULL;
    const char *theirs = value_in(envp, PRELOAD, sizeof PRELOAD - 1);
    long size = theirs ? copy_string(me, room, theirs, ROOM) : 0;
    if (size < 0) return NULL;
    size_t length = sizeof(size_t) + (size_t)(count + 3) * sizeof(char *) + sizeof PRELOAD + self_size + 1 + (size_t)size;
    size_t *start = (size_t *)K6(SYS_mmap, 0, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if ((unsigned long)start > -4096ul) return NULL;
    *start = length;
    char **with = (char **)(start + 1), *preload = (char *)(with + count + 3), *at = preload;
    memcpy(at, PRELOAD, sizeof PRELOAD - 1), at += sizeof PRELOAD - 1;
    int is_first = theirs && !strncmp(room, self, self_size) && (!room[self_size] || room[self_size] == ':');
    if (!is_first) memcpy(at, self, self_size), at += self_size;
    if (theirs && !is_first) *at++ = ':';
    if (theirs) memcpy(at, room, (size_t)size), at += size;
    *at = 0;
    size_t have = 0;
    for (long i = 0; i < count; i++)
        if (strncmp(envp[i], PRELOAD, sizeof PRELOAD - 1) && strncmp(envp[i], WATCH, sizeof WATCH - 1)) with[have++] = envp[i];
    with[have++] = preload;
    with[have++] = p->variable;
    with[have] = NULL;
    return with;
}

// The variables for a program that this library hears, or `envp` itself.
static char *const *hand_on(char *const *envp, int verdict) {
    struct place *p = atomic_load(&here);
    if (!p || !self_size || verdict < 0 || verdict == OTHER_MACHINE || verdict == SANITIZER || verdict == OTHER_LOADER || verdict == UNSEEN)
        return envp;
    long me = K0(SYS_getpid);
    if (made_for.at && made_for.process != me) let_go(made_for.at);
    char *room = take_room();
    char *const *made = room ? made_variables(me, p, envp, room) : NULL;
    give_room(room);
    if (!made) {
        if (room) lose();
        return envp;
    }
    made_for.at = made, made_for.process = me;
    return made;
}

static const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

// The words of a program, separated by \x1f.
static void say_words(char *const argv[]) {
    char *room = take_room();
    long me = K0(SYS_getpid), count = room ? count_safely(me, argv, room) : -2, at = 0;
    for (long i = 0; i < count && at >= 0; i++) {
        if (i) room[at++] = '\x1f';
        long size = copy_string(me, room + at, argv[i], ROOM - (size_t)at);
        at = size < 0 ? -1 : at + size;
    }
    if (count >= 0 && at >= 0) put('A', &(struct part){room, (size_t)at}, 1);
    else if (count != -2) lose();
    give_room(room);
}

// Before a program starts: X (where `self_process` > 0), U where it can't be heard, A for a container. The verdict, or -1
// where the path can't be read.
static int before_start(int given, const char *path, char *const argv[], long self_process) {
    if (!listening() || !path) return 0;
    int verdict = deaf(given, path, 0);
    if (verdict < 0) return verdict;
    if (self_process > 0) say('X', self_process, AT_FDCWD, path);
    if (verdict) say_whole('U', (struct part){"", 0}, AT_FDCWD, path, why_of(verdict));
    const char *name = base_name(path);
    if (argv && (!strcmp(name, "docker") || !strcmp(name, "podman") || !strcmp(name, "nerdctl"))) say_words(argv);
    return verdict;
}

// The real functions: the next definition after this library. A thread that is finding one, in a dlsym of another library that
// calls these functions, gets the C library's own, which is not kept.

static __thread volatile int finding __attribute__((tls_model("initial-exec")));  // dlsym is declared a leaf function

static uintptr_t table_address(const struct dl_phdr_info *info, uintptr_t value) {
    return value >= info->dlpi_addr ? value : info->dlpi_addr + value;
}

struct wanted {
    const char *name, *version;
    void *found;
    int from_the_first;
};

static int version_named(const char *strings, const ElfW(Verdef) *d, unsigned index, const char *version) {
    for (; d; d = d->vd_next ? (const void *)((const char *)d + d->vd_next) : NULL)
        if (d->vd_ndx == index) return !strcmp(strings + ((const ElfW(Verdaux) *)((const char *)d + d->vd_aux))->vda_name, version);
    return 0;
}

static int is_c_library(const struct dl_phdr_info *info) {
    const char *name = strrchr(info->dlpi_name, '/');
    return name && !strcmp(name, "/libc.so.6");
}

// A function of the C library by its table of hashes (DT_GNU_HASH): the default version, or the one named. Or the first of
// that name from the program on, as the loader finds it: not the entry of a program that only leads to the one in a library.
static int find_function(struct dl_phdr_info *info, size_t size, void *state) {
    (void)size;
    struct wanted *w = state;
    int is_last = is_c_library(info);
    if (!is_last && !w->from_the_first) return 0;
    const ElfW(Dyn) *dynamic = NULL;
    for (int i = 0; i < info->dlpi_phnum; i++)
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) dynamic = (const void *)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
    uintptr_t strings = 0, symbols = 0, hashes = 0, versions = 0, definitions = 0;
    for (const ElfW(Dyn) *d = dynamic; d && d->d_tag != DT_NULL; d++) switch (d->d_tag) {
        case DT_STRTAB: strings = table_address(info, d->d_un.d_ptr); break;
        case DT_SYMTAB: symbols = table_address(info, d->d_un.d_ptr); break;
        case DT_GNU_HASH: hashes = table_address(info, d->d_un.d_ptr); break;
        case DT_VERSYM: versions = table_address(info, d->d_un.d_ptr); break;
        case DT_VERDEF: definitions = table_address(info, d->d_un.d_ptr); break;
        }
    if (!strings || !symbols || !hashes) return is_last;
    const uint32_t *h = (const void *)hashes, buckets = h[0], first = h[1], words = h[2], shift = h[3];
    const uint64_t *bloom = (const void *)(h + 4);
    const uint32_t *bucket = (const void *)(bloom + words), *chain = bucket + buckets;
    uint32_t want = 5381;
    for (const unsigned char *c = (const void *)w->name; *c; c++) want = want * 33 + *c;
    uint64_t word = bloom[(want / 64) % words];
    if (!((word >> (want % 64)) & (word >> ((want >> shift) % 64)) & 1)) return is_last;
    for (uint32_t i = bucket[want % buckets]; i && i >= first; i++) {
        uint32_t link = chain[i - first];
        const ElfW(Sym) *s = (const ElfW(Sym) *)symbols + i;
        unsigned version = versions ? ((const uint16_t *)versions)[i] : 1;
        if ((link | 1) == (want | 1) && ELF64_ST_TYPE(s->st_info) == STT_FUNC && s->st_shndx != SHN_UNDEF &&
            !strcmp((const char *)strings + s->st_name, w->name) &&
            (w->version && definitions ? version_named((const char *)strings, (const void *)definitions, version & 0x7fff, w->version)
                        : !(version & 0x8000))) {
            w->found = (void *)(info->dlpi_addr + s->st_value);
            break;
        }
        if (link & 1) break;
    }
    return is_last || w->found;
}

// The real functions that ours stand in for. To ask the loader for one waits for each thread that loads a library, and what
// a library does as it is loaded can wait for this thread in turn: for a call of one of our functions, or for Python's lock.
// So `start` asks for all of them and for Python's own, while this library is loaded itself, and nobody does later. Only a
// constructor that runs before `start` asks for the one that it calls.
//
// A library that was there from the start stands before the others, and gets what comes after it. One that is loaded later
// gets what the process itself finds first: that can be a function of somebody who stands before the C library as well. It
// does not where a library like this one was there from the start, which would note each call too.
struct real {
    const char *name, *version;
    _Atomic(void *) found;
};
// With its alignment said, the compiler leaves no gap between two.
#define IS_REAL __attribute__((section("reals"), used, aligned(__alignof__(struct real))))
extern struct real __start_reals[], __stop_reals[];
static int came_late, has_asked;

// In the loader's list, what was there from the start comes before the C library, and what was loaded later after it: 1 where
// this library is the first of the two.
static int comes_first(struct dl_phdr_info *info, size_t size, void *state) {
    (void)size, (void)state;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type == PT_LOAD && (uintptr_t)comes_first - info->dlpi_addr - h->p_vaddr < h->p_memsz) return 1;
    }
    return is_c_library(info) ? 2 : 0;
}

static void *next_of(struct real *real) {
    struct wanted w = {real->name, real->version, NULL, came_late};
    if (finding || has_asked || came_late) dl_iterate_phdr(find_function, &w);
    void *found = w.found;
    if (finding || has_asked) return found;
    finding = 1;
    if (!found) found = real->version ? dlvsym(RTLD_NEXT, real->name, real->version) : dlsym(RTLD_NEXT, real->name);
    finding = 0;
    if (found) atomic_store_explicit(&real->found, found, memory_order_relaxed);
    return found;
}

#define REAL_IN(slot, name, ...) \
    __typeof__(&name) real_ = (__typeof__(&name))atomic_load_explicit(&slot.found, memory_order_relaxed); \
    if (!real_) real_ = (__typeof__(&name))next_of(&slot); \
    if (!real_) return errno = ENOSYS, __VA_ARGS__
#define REAL(name, ...) REAL_IN(real_of_##name, name, __VA_ARGS__)

// A handler can run on a stack of its own (sigaltstack) that has little room left, so that the real function still fits there
// and what this library does besides does not: then the program would end by SIGSEGV, and only because it is heard. So each
// function has an entry that looks, with registers alone, how much is left. Where that is less than `room`, the real function
// goes on as if this library were not there, and a note is lost. Elsewhere ours does, by the name in_<name>.
//
// What stands below an ENTRY is no name that others see: theirs is the entry.
//
// The most that ours take is 1,700 bytes, and up to 3,500 where a program is started. A real function that takes more than a
// call of the kernel has the largest room, since ours keep up to 200 bytes while it runs.
#define LITTLE 2048
#define STARTS 4096
#define MUCH 16384
#define NOT_ASKED 1
// Where this thread's ends, 0 where it has none. A thread can have got its own before anybody hears it, or by the call itself:
// so the first function that it calls asks.
static __thread uintptr_t own_stack IN_ENTRY = NOT_ASKED;

// The runtime of a sanitizer calls sigaltstack before it can take a call, and before a dlsym may be asked.
#define BEFORE_ALL __attribute__((no_sanitize("address", "thread", "undefined")))

BEFORE_ALL static void look_at_own_stack(void) {
    stack_t now;
    if (!K2(SYS_sigaltstack, 0, &now)) own_stack = now.ss_flags & SS_DISABLE ? 0 : (uintptr_t)now.ss_sp;
}

_Static_assert(offsetof(struct real, found) == 16 && offsetof(struct place, notes) == 0 && offsetof(struct notes, lost) == 24,
               "as the entries have it");
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)
#define IF_NO_ROOM(room) \
    "    mov own_stack@gottpoff(%rip), %r11\n" \
    "    cmpq $" TEXT(NOT_ASKED) ", %fs:(%r11)\n" \
    "    jne 6f\n" \
    "    call ask_for_own_stack\n" \
    "6:  mov %rsp, %r10\n" \
    "    sub %fs:(%r11), %r10\n" \
    "    cmp $" TEXT(room) ", %r10\n" \
    "    jb 9f\n"
// What `look_at_own_stack` does, in 64 bytes, and all but %r10 stays as it is.
_Static_assert(SYS_sigaltstack == 131 && SS_DISABLE == 2 && sizeof(stack_t) == 24 && offsetof(stack_t, ss_flags) == 8, "as below");
__asm__(".text\n"
        ".p2align 4\n"
        ".type ask_for_own_stack, @function\n"
        "ask_for_own_stack:\n"
        "    push %rax\n"
        "    push %rcx\n"
        "    push %rsi\n"
        "    push %rdi\n"
        "    sub $24, %rsp\n"
        "    xor %edi, %edi\n"
        "    mov %rsp, %rsi\n"
        "    mov $131, %eax\n"
        "    syscall\n"
        "    xor %ecx, %ecx\n"
        "    test %rax, %rax\n"
        "    jnz 1f\n"
        "    testl $2, 8(%rsp)\n"
        "    jnz 1f\n"
        "    mov (%rsp), %rcx\n"
        "1:  mov own_stack@gottpoff(%rip), %r11\n"
        "    mov %rcx, %fs:(%r11)\n"
        "    add $24, %rsp\n"
        "    pop %rdi\n"
        "    pop %rsi\n"
        "    pop %rcx\n"
        "    pop %rax\n"
        "    ret\n"
        ".size ask_for_own_stack, .-ask_for_own_stack\n");
// %r10 is the real function. %rax, %r10 and %r11 are nobody's at the start of a function.
__asm__(".text\n"
        ".p2align 4\n"
        ".type pass_by, @function\n"
        "pass_by:\n"
        "    lock incq writing(%rip)\n"
        "    mov here(%rip), %r11\n"
        "    test %r11, %r11\n"
        "    jz 1f\n"
        "    mov (%r11), %r11\n"
        "    mov MAGIC(%rip), %rax\n"
        "    cmp %rax, (%r11)\n"
        "    jne 1f\n"
        "    lock incq 24(%r11)\n"
        "1:  lock decq writing(%rip)\n"
        "    jmp *%r10\n"
        ".size pass_by, .-pass_by\n");
#define ENTRY_OF(name, as, version, room) \
    static struct real real_of_##name __asm__("real_of_" #name) IS_REAL = {#as, version, NULL}; \
    extern __typeof__(as) name __asm__("in_" #name); \
    extern const char entry_##name[] __asm__(#name); \
    __asm__(".text\n" \
            ".p2align 4\n" \
            ".globl " #name "\n" \
            ".type " #name ", @function\n" \
            #name ":\n" \
            "    endbr64\n" \
            IF_NO_ROOM(room) \
            "8:  jmp in_" #name "\n" \
            "9:  mov real_of_" #name "+16(%rip), %r10\n" \
            "    test %r10, %r10\n" \
            "    jz 8b\n" \
            "    jmp pass_by\n" \
            ".size " #name ", .-" #name "\n");
#define ENTRY(name, room) ENTRY_OF(name, name, NULL, room)
#define ENTRY_OF_FIRST(name, room) ENTRY_OF(old_##name, name, "GLIBC_2.2.5", room)

// The program that a file names to run it: the interpreter of its first line, or the loader of an ELF file. NULL where it
// names none, "" where the file can't be read.
static const char *runs_by(int dir, const char *path, char *room) {
    int fd = (int)K4(SYS_openat, dir, path, O_RDONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC, 0);
    if (fd < 0) return "";
    long n = K4(SYS_pread64, fd, room, 4095, 0);
    char *name = NULL;
    if (n > 2 && room[0] == '#' && room[1] == '!') {
        room[n] = 0;
        name = room + 2 + strspn(room + 2, " \t");
        name[strcspn(name, " \t\n")] = 0;
    } else if (n >= (long)sizeof(Elf64_Ehdr) && !memcmp(room, ELFMAG, 4) && room[EI_CLASS] == ELFCLASS64) {
        const Elf64_Ehdr *e = (const void *)room;
        const Elf64_Phdr *h = (const void *)(room + e->e_phoff);
        for (int i = 0; !name && e->e_phoff + (size_t)e->e_phnum * sizeof *h <= (size_t)n && i < e->e_phnum; i++)
            if (h[i].p_type == PT_INTERP && h[i].p_filesz < PATH_MAX) {
                name = room + 4096;
                long m = K4(SYS_pread64, fd, name, h[i].p_filesz, h[i].p_offset);
                name[m > 0 ? m : 0] = 0;
            }
    }
    K1(SYS_close, fd);
    return name;
}

// Whether the kernel can start this program, as far as its file and what that names to run it say. Where not, what that
// depends on is noted: an s for a name with nothing there, an o for the right to run it or to search a directory on the way,
// and an r for each file that names the next one. A file that this process has open is not opened here: to close it would
// give up its locks.
static int can_start(int dir, const char *path, int depth) {
    struct stat s;
    long got = K4(SYS_newfstatat, dir, path, &s, 0);
    if (got) return failed_at((int)-got, 0, 0, dir, path, NULL), 0;
    if (!S_ISREG(s.st_mode)) return note_at('l', 0, dir, path, NULL), 0;
    if (K4(SYS_faccessat, dir, path, X_OK, 0)) return note_rights(X_OK, 0, 0, 0, dir, path, NULL), 0;
    char *room = depth < 5 ? take_room() : NULL;
    const char *next = room && !held_here(&s, room) ? runs_by(dir, path, room) : NULL;
    int can = !next || !*next || can_start(AT_FDCWD, next, depth + 1);
    if (!can) note_at('r', 0, dir, path, NULL);
    give_room(room);
    return can;
}

static const char NOT_STARTED[] = "it did not start, and nobody knows what that depends on";  // as in _library.py

// After a start that failed. A file in a format that the kernel does not know (ENOEXEC) is what it is by its content.
static void not_started(int error, int dir, const char *path) {
    if (!path || error == EFAULT || !*path) return;
    if (!can_start(dir, path, 0)) return;
    note_at('r', 0, dir, path, NULL);
    if (error != ENOEXEC) say_whole('U', (struct part){"", 0}, dir, path, NOT_STARTED);
}

ENTRY(execve, STARTS)
ENTRY(execv, STARTS)
ENTRY(execl, STARTS)
ENTRY(execle, STARTS)
ENTRY(execveat, STARTS)
ENTRY(fexecve, STARTS)
ENTRY(execvpe, MUCH)
ENTRY(execvp, MUCH)
ENTRY(execlp, MUCH)

static int run_execve(const char *path, char *const argv[], char *const envp[]) {
    REAL(execve, -1);
    int before = errno;
    long me = listening() ? K0(SYS_getpid) : 0;
    int verdict = before_start(-1, path, argv, me);
    char *const *env = hand_on(envp, verdict);
    errno = before;
    real_(path, argv, env);
    before = errno;
    if (env != envp) let_go(env);
    if (me && verdict >= 0) say('x', me, AT_FDCWD, path);
    if (me) not_started(before, AT_FDCWD, path);
    errno = before;
    return -1;
}

// Where PATH leads for a name, as execvp does it. Of each place where no program can start it is noted why (can_start), and a
// name that PATH gives nowhere (p): a program that can start there later changes what runs.
static int find(const char *file, char *into) {
    if (strchr(file, '/')) {
        size_t n = strnlen(file, PATH_MAX - 1);
        memcpy(into, file, n), into[n] = 0;
        return 1;
    }
    const char *at = value_in(environ, "PATH=", 5);
    if (!at) at = "/bin:/usr/bin";
    size_t length = strlen(file);
    for (;;) {
        size_t n = strcspn(at, ":");
        if (n + length + 2 <= PATH_MAX) {
            memcpy(into, at, n);
            size_t m = n ? (into[n] = '/', n + 1) : 0;
            memcpy(into + m, file, length + 1);
            if (installed(into) && K4(SYS_faccessat, AT_FDCWD, into, X_OK, 0) == 0) return 1;
            if (can_start(AT_FDCWD, into, 0)) return 1;
        }
        if (!at[n]) return put('p', &(struct part){file, length}, 1), 0;
        at += n + 1;
    }
}

// The room of the path is given back before the call: a child of vfork that becomes the program would keep it taken.
static int run_execvpe(const char *file, char *const argv[], char *const envp[]) {
    REAL(execvpe, -1);
    int before = errno;
    char *path = listening() ? take_room() : NULL;
    long me = path && find(file, path) ? K0(SYS_getpid) : 0;
    int verdict = me ? before_start(-1, path, argv, me) : 0;
    give_room(path);
    char *const *env = hand_on(envp, verdict);
    errno = before;
    real_(file, argv, env);
    before = errno;
    if (env != envp) let_go(env);
    if (me && (path = take_room())) {
        if (find(file, path)) {
            if (verdict >= 0) say('x', me, AT_FDCWD, path);
            not_started(before, AT_FDCWD, path);
        }
        give_room(path);
    }
    errno = before;
    return -1;
}

static int run_execveat(int dir, const char *path, char *const argv[], char *const envp[], int flags) {
    REAL(execveat, -1);
    int before = errno;
    struct stat s;
    char *room = listening() && K6(SYS_newfstatat, dir, path, &s, AT_EMPTY_PATH, 0, 0) != -EFAULT ? take_room() : NULL;
    long me = room ? K0(SYS_getpid) : 0;
    const char *examined = path;
    if (room && *path != '/' && dir != AT_FDCWD) {
        proc_fd(room, dir);
        size_t at = strlen(room), more = strnlen(path, PATH_MAX);
        if (more) room[at++] = '/';
        memcpy(room + at, path, more), room[at + more] = 0;
        examined = room;
    }
    int given = room && !*path && (flags & AT_EMPTY_PATH) ? dir : -1;
    int verdict = room ? before_start(given, examined, argv, 0) : 0;
    if (me && verdict >= 0) say('X', me, dir, path);
    give_room(room);
    char *const *env = hand_on(envp, verdict);
    errno = before;
    real_(dir, path, argv, env, flags);
    before = errno;
    if (env != envp) let_go(env);
    if (me && verdict >= 0) say('x', me, dir, path);
    if (me) not_started(before, dir, path);
    errno = before;
    return -1;
}

int execve(const char *path, char *const argv[], char *const envp[]) { return run_execve(path, argv, envp); }
int execv(const char *path, char *const argv[]) { return run_execve(path, argv, environ); }
int execvpe(const char *file, char *const argv[], char *const envp[]) { return run_execvpe(file, argv, envp); }
int execvp(const char *file, char *const argv[]) { return run_execvpe(file, argv, environ); }
int execveat(int dir, const char *path, char *const argv[], char *const envp[], int flags) {
    return run_execveat(dir, path, argv, envp, flags);
}
int fexecve(int fd, char *const argv[], char *const envp[]) { return run_execveat(fd, "", argv, envp, AT_EMPTY_PATH); }

#define LIST(last) \
    va_list a; \
    size_t n = 1; \
    va_start(a, arg); \
    while (va_arg(a, char *)) n++; \
    va_end(a); \
    char *argv[n + 1]; \
    argv[0] = (char *)arg; \
    va_start(a, arg); \
    for (size_t i = 1; i <= n; i++) argv[i] = va_arg(a, char *); \
    last; \
    va_end(a);
int execl(const char *path, const char *arg, ...) {
    LIST()
    return run_execve(path, argv, environ);
}
int execlp(const char *file, const char *arg, ...) {
    LIST()
    return run_execvpe(file, argv, environ);
}
int execle(const char *path, const char *arg, ...) {
    char *const *envp;
    LIST(envp = va_arg(a, char *const *))
    return run_execve(path, argv, envp);
}

// The process that `pidfd` stands for, which nobody has waited for yet: from the kernel's text about the descriptor.
static pid_t process_of(int pidfd) {
    char path[48] = "/proc/self/fdinfo/", text[512];
    path[18 + decimal(path + 18, pidfd)] = 0;
    int fd = (int)K4(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0);
    if (fd < 0) return 0;
    long n = K3(SYS_read, fd, text, sizeof text - 1);
    K1(SYS_close, fd);
    text[n > 0 ? n : 0] = 0;
    const char *at = strstr(text, "\nPid:\t");
    pid_t pid = 0;
    for (at = at ? at + 6 : ""; *at >= '0' && *at <= '9'; at++) pid = pid * 10 + (*at - '0');
    return pid;
}

// posix_spawn and posix_spawnp (`search`), of either version, and the two that give a descriptor of the process (`by_fd`).
static int spawn(__typeof__(&posix_spawn) real, int search, int by_fd, pid_t *pid, const char *file,
                 const posix_spawn_file_actions_t *actions, const posix_spawnattr_t *attr, char *const argv[], char *const envp[]) {
    int before = errno;
    pid_t child = 0;
    char *room = search && listening() ? take_room() : NULL;
    const char *path = !search ? file : room && find(file, room) ? room : NULL;
    int verdict = path ? before_start(-1, path, argv, 0) : 0;
    char *const *env = hand_on(envp, verdict);
    errno = before;
    int answer = real(&child, file, actions, attr, argv, env);
    before = errno;
    if (env != envp) let_go(env);
    if (!answer && path && listening() && verdict >= 0) say('S', by_fd ? process_of(child) : child, AT_FDCWD, path);
    if (answer && path && listening()) not_started(answer, AT_FDCWD, path);
    give_room(room);
    if (pid) *pid = child;
    errno = before;
    return answer;
}

// A program that was built against an older C library asks for its version of some of these: name@GLIBC_2.2.5.
#define FIRST(name) __asm__(".symver old_" #name ", " #name "@GLIBC_2.2.5, remove")

ENTRY(posix_spawn, STARTS)
ENTRY(posix_spawnp, STARTS)
ENTRY(pidfd_spawn, STARTS)
ENTRY(pidfd_spawnp, STARTS)
ENTRY_OF_FIRST(posix_spawn, STARTS)
ENTRY_OF_FIRST(posix_spawnp, STARTS)
int posix_spawn(pid_t *restrict pid, const char *restrict path, const posix_spawn_file_actions_t *actions,
                    const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]) {
    REAL(posix_spawn, ENOSYS);
    return spawn(real_, 0, 0, pid, path, actions, attr, argv, envp);
}
int posix_spawnp(pid_t *restrict pid, const char *restrict file, const posix_spawn_file_actions_t *actions,
                     const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]) {
    REAL(posix_spawnp, ENOSYS);
    return spawn(real_, 1, 0, pid, file, actions, attr, argv, envp);
}
int old_posix_spawn(pid_t *restrict pid, const char *restrict path, const posix_spawn_file_actions_t *actions,
                        const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]) {
    REAL_IN(real_of_old_posix_spawn, posix_spawn, ENOSYS);
    return spawn(real_, 0, 0, pid, path, actions, attr, argv, envp);
}
int old_posix_spawnp(pid_t *restrict pid, const char *restrict file, const posix_spawn_file_actions_t *actions,
                         const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]) {
    REAL_IN(real_of_old_posix_spawnp, posix_spawnp, ENOSYS);
    return spawn(real_, 1, 0, pid, file, actions, attr, argv, envp);
}
FIRST(posix_spawn);
FIRST(posix_spawnp);
// Since glibc 2.39.
int pidfd_spawn(int *restrict pidfd, const char *restrict path, const posix_spawn_file_actions_t *actions,
                    const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]) {
    REAL(pidfd_spawn, ENOSYS);
    return spawn(real_, 0, 1, pidfd, path, actions, attr, argv, envp);
}
int pidfd_spawnp(int *restrict pidfd, const char *restrict file, const posix_spawn_file_actions_t *actions,
                     const posix_spawnattr_t *restrict attr, char *const argv[restrict], char *const envp[restrict]) {
    REAL(pidfd_spawnp, ENOSYS);
    return spawn(real_, 1, 1, pidfd, file, actions, attr, argv, envp);
}

// An open that a started program will make: noted where it was asked for, from the directory of the moment.
ENTRY(posix_spawn_file_actions_addopen, MUCH)
int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t *restrict actions, int fd, const char *restrict p, int flags, mode_t mode) {
    REAL(posix_spawn_file_actions_addopen, ENOSYS);
    if (flags & O_CREAT) names_before(AT_FDCWD, p, 0, FROM);
    int answer = real_(actions, fd, p, flags, mode);
    if (!answer) opened_as(0, -1, flags, AT_FDCWD, p, FROM);
    return answer;
}

// system and popen start the shell by the variables of this process, so these have the two while they run. An array that
// was lent stays, for a thread that reads it then, and serves again while the variables are the same.
static char **lent;
static size_t lent_count;
static struct place *lent_for;

// The same, LD_PRELOAD aside, and LD_PRELOAD as it was when they were lent.
static int same_as_lent(char **before) {
    size_t j = 0;
    for (size_t i = 0; before && before[i]; i++)
        if (strncmp(before[i], PRELOAD, sizeof PRELOAD - 1) && strncmp(before[i], WATCH, sizeof WATCH - 1))
            if (j >= lent_count || lent[j++] != before[i]) return 0;
    if (j + 2 != lent_count) return 0;
    const char *theirs = value_in(before, PRELOAD, sizeof PRELOAD - 1), *tail = lent[j] + sizeof PRELOAD - 1 + self_size;
    return theirs ? *tail == ':' && !strcmp(tail + 1, theirs) : !*tail;
}

// The variables as they were, or NULL where nothing was lent: then they need not come back.
static char **lend(void) {
    char **before = environ;
    struct place *p = atomic_load(&here);
    if (!p || !self_size || before == lent) return NULL;
    if (!lent || lent_for != p || !same_as_lent(before)) {
        char *const *made = hand_on(before, 0);
        if (made == before) return NULL;
        made_for.at = NULL;
        lent = (char **)made, lent_count = count_of(made), lent_for = p;
    }
    environ = lent;
    return before;
}

static void give_back(char **before) {
    char **now = lent;
    if (before) __atomic_compare_exchange_n(&environ, &now, before, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

static void say_shell(void) {
    if (listening()) say('C', K0(SYS_getpid), AT_FDCWD, "/bin/sh");
}

ENTRY(system, MUCH)
ENTRY(popen, MUCH)
int system(const char *command) {
    REAL(system, -1);
    say_shell();
    char **before = lend();
    int answer = real_(command);
    int error = errno;
    give_back(before);
    errno = error;
    return answer;
}

FILE *popen(const char *command, const char *mode) {
    REAL(popen, NULL);
    say_shell();
    char **before = lend();
    FILE *answer = real_(command, mode);
    int error = errno;
    give_back(before);
    errno = error;
    return answer;
}

// dlopen and dlmopen read their caller's return address for its namespace, its RUNPATH and $ORIGIN, so these look first
// and then jump on to the real ones. A name with a slash and no $: what the load will depend on, s where nothing is there,
// else r where the file is not installed, as look_at_libraries notes a library once it is loaded. dlmopen into another
// namespace loads a C library there without this one: the library is named (U).
#define IN_NAMESPACE "dlmopen loads it into a namespace without this library"
static struct real real_of_dlopen __asm__("real_of_dlopen") IS_REAL = {"dlopen", NULL, NULL};
static struct real real_of_dlmopen __asm__("real_of_dlmopen") IS_REAL = {"dlmopen", NULL, NULL};
static void *no_dlopen(const char *file, int mode) { return (void)file, (void)mode, NULL; }
static void *no_dlmopen(Lmid_t space, const char *file, int mode) { return (void)space, (void)file, (void)mode, NULL; }

static void look_before_load(const char *file) {
    if (!listening() || !file || !strchr(file, '/') || strchr(file, '$')) return;
    struct stat s;
    long there = K4(SYS_newfstatat, AT_FDCWD, file, &s, 0);
    if (there) failed_at((int)-there, 0, 0, AT_FDCWD, file, NULL);
    else if (!installed(file)) note_at('r', 0, AT_FDCWD, file, NULL);
}

// Where to go on, or NULL and then the answer.
struct loaded {
    void *next, *answer;
};

// In the process of a stage a library is loaded here where its name has a directory: then the caller tells the loader
// nothing, and our functions are in its tables before anybody calls it. The end of a stage waits for that.
__attribute__((used)) struct loaded dlopen_first(const char *file, int mode) {
    REAL(dlopen, (struct loaded){(void *)no_dlopen, NULL});
    int before = errno;
    look_before_load(file);
    errno = before;
    if (!in_stage || !file) return (struct loaded){(void *)real_, NULL};
    if (!strchr(file, '/') || strchr(file, '$')) return atomic_store(&is_due, 1), (struct loaded){(void *)real_, NULL};
    atomic_fetch_add(&loads, 1);
    void *answer = real_(file, mode);
    if (answer) look_at_libraries(LOADED);
    load_ends();
    return (struct loaded){NULL, answer};
}

__attribute__((used)) void *dlmopen_first(Lmid_t space, const char *file) {
    REAL(dlmopen, (void *)no_dlmopen);
    int before = errno;
    if (space == LM_ID_BASE) look_before_load(file), atomic_store(&is_due, 1);
    else if (listening() && file && strchr(file, '/')) say_whole('U', (struct part){"", 0}, AT_FDCWD, file, IN_NAMESPACE);
    else if (listening() && file)
        put('U', (struct part[]){{file, strlen(file)}, {": ", 2}, {IN_NAMESPACE, sizeof IN_NAMESPACE - 1}}, 3);
    errno = before;
    return (void *)real_;
}

__asm__(".text\n"
        ".p2align 4\n"
        ".globl dlopen\n"
        ".type dlopen, @function\n"
        "dlopen:\n"
        "    endbr64\n"
        IF_NO_ROOM(MUCH)
        "8:\n"
        "    push %rdi\n"
        "    push %rsi\n"
        "    sub $8, %rsp\n"
        "    call dlopen_first\n"
        "    add $8, %rsp\n"
        "    pop %rsi\n"
        "    pop %rdi\n"
        "    test %rax, %rax\n"
        "    jz 1f\n"
        "    jmp *%rax\n"
        "1:  mov %rdx, %rax\n"
        "    ret\n"
        "9:  mov real_of_dlopen+16(%rip), %r10\n"
        "    test %r10, %r10\n"
        "    jz 8b\n"
        "    jmp pass_by\n"
        ".size dlopen, .-dlopen\n"
        ".p2align 4\n"
        ".globl dlmopen\n"
        ".type dlmopen, @function\n"
        "dlmopen:\n"
        "    endbr64\n"
        IF_NO_ROOM(MUCH)
        "8:\n"
        "    push %rdi\n"
        "    push %rsi\n"
        "    push %rdx\n"
        "    call dlmopen_first\n"
        "    pop %rdx\n"
        "    pop %rsi\n"
        "    pop %rdi\n"
        "    jmp *%rax\n"
        "9:  mov real_of_dlmopen+16(%rip), %r10\n"
        "    test %r10, %r10\n"
        "    jz 8b\n"
        "    jmp pass_by\n"
        ".size dlmopen, .-dlmopen\n");

// Files, directories, looks, variables.

// The mode of an open that makes a file, and before it the names in the directory `dir`.
#define MODE(dir) \
    mode_t mode = 0; \
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) { \
        va_list a; \
        va_start(a, flags); \
        mode = va_arg(a, mode_t); \
        va_end(a); \
        names_before(dir, p, 0, FROM); \
    }

ENTRY(open, LITTLE)
ENTRY(open64, LITTLE)
ENTRY(openat, LITTLE)
ENTRY(openat64, LITTLE)
ENTRY(openat2, LITTLE)
ENTRY(creat, LITTLE)
ENTRY(creat64, LITTLE)
int open(const char *p, int flags, ...) {
    MODE(AT_FDCWD) REAL(open, -1);
    return (int)opened(real_(p, flags, mode), flags, AT_FDCWD, p, FROM);
}
int open64(const char *p, int flags, ...) {
    MODE(AT_FDCWD) REAL(open64, -1);
    return (int)opened(real_(p, flags, mode), flags, AT_FDCWD, p, FROM);
}
int openat(int d, const char *p, int flags, ...) {
    MODE(d) REAL(openat, -1);
    return (int)opened(real_(d, p, flags, mode), flags, d, p, FROM);
}
int openat64(int d, const char *p, int flags, ...) {
    MODE(d) REAL(openat64, -1);
    return (int)opened(real_(d, p, flags, mode), flags, d, p, FROM);
}
#define IN_A_ROOT "it opens files in a root of its own, and this library does not hear which"
static void name_this_program(const char *why);
// What an openat2 found. The kernel refuses a question that it does not understand before it looks for the file.
static long opened_how(long answer, const struct open_how *how, int dir, const char *p, const void *from) {
    int error = errno;
    if (answer < 0 && (error == EFAULT || error == EINVAL || error == E2BIG)) return answer;
    if (!(how->resolve & RESOLVE_IN_ROOT)) return opened(answer, (int)how->flags, dir, p, from);
    name_this_program(IN_A_ROOT);
    look_is_over(from);
    return errno = error, answer;
}
static long kernel_answer(long answer);

// glibc has it since 2.43. Where it has none the kernel is asked, for a library that brings a function of this name.
int openat2(int d, const char *p, const struct open_how *how, size_t size) {
    __typeof__(&openat2) real_ = (__typeof__(&openat2))atomic_load_explicit(&real_of_openat2.found, memory_order_relaxed);
    if (!real_) real_ = (__typeof__(&openat2))next_of(&real_of_openat2);
    names_before(d, p, 0, FROM);  // its flags are in memory that may not be there
    return (int)opened_how(real_ ? real_(d, p, how, size) : kernel_answer(K4(SYS_openat2, d, p, how, size)), how, d, p, FROM);
}
int creat(const char *p, mode_t m) {
    REAL(creat, -1);
    names_before(AT_FDCWD, p, 0, FROM);
    return (int)opened(real_(p, m), O_WRONLY | O_CREAT | O_TRUNC, AT_FDCWD, p, FROM);
}
int creat64(const char *p, mode_t m) {
    REAL(creat64, -1);
    names_before(AT_FDCWD, p, 0, FROM);
    return (int)opened(real_(p, m), O_WRONLY | O_CREAT | O_TRUNC, AT_FDCWD, p, FROM);
}
extern int __open_2(const char *, int), __open64_2(const char *, int), __openat_2(int, const char *, int), __openat64_2(int, const char *, int);
ENTRY(__open_2, LITTLE)
ENTRY(__open64_2, LITTLE)
ENTRY(__openat_2, LITTLE)
ENTRY(__openat64_2, LITTLE)
int __open_2(const char *p, int flags) {
    REAL(__open_2, -1);
    return (int)opened(real_(p, flags), flags, AT_FDCWD, p, FROM);
}
int __open64_2(const char *p, int flags) {
    REAL(__open64_2, -1);
    return (int)opened(real_(p, flags), flags, AT_FDCWD, p, FROM);
}
int __openat_2(int d, const char *p, int flags) {
    REAL(__openat_2, -1);
    return (int)opened(real_(d, p, flags), flags, d, p, FROM);
}
int __openat64_2(int d, const char *p, int flags) {
    REAL(__openat64_2, -1);
    return (int)opened(real_(d, p, flags), flags, d, p, FROM);
}
extern int __open(const char *, int, ...), __open64(const char *, int, ...);
ENTRY(__open, LITTLE)
ENTRY(__open64, LITTLE)
int __open(const char *p, int flags, ...) {
    MODE(AT_FDCWD) REAL(__open, -1);
    return (int)opened(real_(p, flags, mode), flags, AT_FDCWD, p, FROM);
}
int __open64(const char *p, int flags, ...) {
    MODE(AT_FDCWD) REAL(__open64, -1);
    return (int)opened(real_(p, flags, mode), flags, AT_FDCWD, p, FROM);
}

static int flags_of(const char *mode) {
    int flags = !mode || *mode == 'r' ? O_RDONLY : *mode == 'a' ? O_WRONLY | O_CREAT | O_APPEND : O_WRONLY | O_CREAT | O_TRUNC;
    if (mode && strchr(mode, '+')) flags = (flags & ~O_ACCMODE) | O_RDWR;
    return mode && strchr(mode, 'x') ? flags | O_EXCL : flags;
}
static void fopens(const char *mode, const char *path, const void *from) {
    if (mode && *mode != 'r') names_before(AT_FDCWD, path, 0, from);
}
static FILE *fopened(FILE *answer, const char *mode, const char *path, const void *from) {
    opened_as(answer ? 0 : -1, answer ? fileno(answer) : -1, flags_of(mode), AT_FDCWD, path, from);
    return answer;
}
ENTRY(fopen, MUCH)
ENTRY(fopen64, MUCH)
ENTRY(freopen, MUCH)
ENTRY(freopen64, MUCH)
FILE *fopen(const char *p, const char *m) {
    REAL(fopen, NULL);
    fopens(m, p, FROM);
    return fopened(real_(p, m), m, p, FROM);
}
FILE *fopen64(const char *p, const char *m) {
    REAL(fopen64, NULL);
    fopens(m, p, FROM);
    return fopened(real_(p, m), m, p, FROM);
}
FILE *freopen(const char *p, const char *m, FILE *f) {
    REAL(freopen, NULL);
    fopens(m, p, FROM);
    return fopened(real_(p, m, f), m, p, FROM);
}
FILE *freopen64(const char *p, const char *m, FILE *f) {
    REAL(freopen64, NULL);
    fopens(m, p, FROM);
    return fopened(real_(p, m, f), m, p, FROM);
}

// What the process had open to write, as it lets go of it.
ENTRY(close, LITTLE)
ENTRY(dup2, LITTLE)
ENTRY(fclose, MUCH)
int close(int fd) {
    REAL(close, -1);
    lets_go(fd);
    return real_(fd);
}
int fclose(FILE *f) {
    REAL(fclose, EOF);
    int before = errno, fd = fileno(f);
    if (is_written(fd)) fflush(f), lets_go(fd);
    errno = before;
    return real_(f);
}
int dup2(int old, int new) {
    REAL(dup2, -1);
    if (old != new) lets_go(new);
    if (is_written(old)) mark_written(new);
    return real_(old, new);
}

ENTRY(opendir, MUCH)
ENTRY(fdopendir, MUCH)
ENTRY(scandir, MUCH)
ENTRY(scandir64, MUCH)
ENTRY(scandirat, MUCH)
ENTRY(scandirat64, MUCH)
ENTRY(getdents64, LITTLE)
DIR *opendir(const char *p) {
    REAL(opendir, NULL);
    DIR *answer = real_(p);
    if (answer) led_by(dirfd(answer), NULL, AT_FDCWD, p);
    took(answer ? 0 : -1, 'd', LISTS | SCANS, AT_FDCWD, p, FROM);
    return answer;
}
DIR *fdopendir(int d) {
    REAL(fdopendir, NULL);
    DIR *answer = real_(d);
    took(answer ? 0 : -1, 'd', LISTS | SCANS, d, ".", FROM);
    return answer;
}
typedef int (*chooser)(const struct dirent *);
typedef int (*order)(const struct dirent **, const struct dirent **);
int scandir(const char *p, struct dirent ***l, chooser f, order c) {
    REAL(scandir, -1);
    return (int)took(real_(p, l, f, c), 'd', LISTS | SCANS, AT_FDCWD, p, FROM);
}
int scandir64(const char *p, struct dirent64 ***l, int (*f)(const struct dirent64 *),
                  int (*c)(const struct dirent64 **, const struct dirent64 **)) {
    REAL(scandir64, -1);
    return (int)took(real_(p, l, f, c), 'd', LISTS | SCANS, AT_FDCWD, p, FROM);
}
int scandirat(int d, const char *p, struct dirent ***l, chooser f, order c) {
    REAL(scandirat, -1);
    return (int)took(real_(d, p, l, f, c), 'd', LISTS | SCANS, d, p, FROM);
}
int scandirat64(int d, const char *p, struct dirent64 ***l, int (*f)(const struct dirent64 *),
                    int (*c)(const struct dirent64 **, const struct dirent64 **)) {
    REAL(scandirat64, -1);
    return (int)took(real_(d, p, l, f, c), 'd', LISTS | SCANS, d, p, FROM);
}
ssize_t getdents64(int d, void *b, size_t n) {
    REAL(getdents64, -1);
    return (ssize_t)took(real_(d, b, n), 'd', LISTS, d, ".", FROM);
}

// glob lists by the functions that it is given (GLOB_ALTDIRFUNC): this library's, where the caller gave none.
#define GLOBBED(type, read, look, find) \
    if (flags & GLOB_ALTDIRFUNC) return real_(pattern, flags, error, g); \
    type kept = *g; \
    g->gl_opendir = (void *)opendir, g->gl_readdir = (void *)read, g->gl_closedir = (void *)closedir; \
    g->gl_lstat = (void *)look, g->gl_stat = (void *)find; \
    int answer = real_(pattern, flags | GLOB_ALTDIRFUNC, error, g); \
    g->gl_flags &= ~GLOB_ALTDIRFUNC; \
    g->gl_opendir = kept.gl_opendir, g->gl_readdir = kept.gl_readdir, g->gl_closedir = kept.gl_closedir; \
    g->gl_lstat = kept.gl_lstat, g->gl_stat = kept.gl_stat; \
    return answer
typedef int (*glob_error)(const char *, int);
ENTRY(glob, MUCH)
ENTRY(glob64, MUCH)
ENTRY_OF_FIRST(glob, MUCH)
ENTRY_OF_FIRST(glob64, MUCH)
int glob(const char *restrict pattern, int flags, glob_error error, glob_t *restrict g) {
    REAL(glob, GLOB_ABORTED);
    GLOBBED(glob_t, readdir, lstat, stat);
}
int glob64(const char *restrict pattern, int flags, glob_error error, glob64_t *restrict g) {
    REAL(glob64, GLOB_ABORTED);
    GLOBBED(glob64_t, readdir64, lstat64, stat64);
}
int old_glob(const char *restrict pattern, int flags, glob_error error, glob_t *restrict g) {
    REAL_IN(real_of_old_glob, glob, GLOB_ABORTED);
    GLOBBED(glob_t, readdir, lstat, stat);
}
int old_glob64(const char *restrict pattern, int flags, glob_error error, glob64_t *restrict g) {
    REAL_IN(real_of_old_glob64, glob64, GLOB_ABORTED);
    GLOBBED(glob64_t, readdir64, lstat64, stat64);
}
FIRST(glob);
FIRST(glob64);

// ftw and nftw, from the caller's function, which is kept for the walk in this thread: a directory that the walk read, or
// could not read (FTW_DNR); what it depended on that it could not look at an entry (FTW_NS); and that it may not go into a
// directory, with which a walk that goes there ends.
static __thread struct {
    void *function;
    int flags;
} walking __attribute__((tls_model("initial-exec")));

static int walked(const char *path, int flag, int answer, const struct FTW *f) {
    int goes_there = f && (walking.flags & FTW_CHDIR);
    const char *at = goes_there ? path + f->base : path;
    if ((flag == FTW_D && !answer) || flag == FTW_DP || flag == FTW_DNR) note_at('d', LISTS, AT_FDCWD, at, NULL);
    else if (flag == FTW_NS) failed_at(EACCES, 0, 0, AT_FDCWD, at, NULL);
    if (flag == FTW_D && !answer && goes_there && K4(SYS_faccessat, AT_FDCWD, at, X_OK, 0) == -EACCES)
        note_rights(X_OK, 0, 0, 0, AT_FDCWD, at, NULL);
    return answer;
}
static int walk_old(const char *path, const struct stat *s, int flag) {
    return walked(path, flag, ((__ftw_func_t)walking.function)(path, s, flag), NULL);
}
static int walk_new(const char *path, const struct stat *s, int flag, struct FTW *f) {
    return walked(path, flag, ((__nftw_func_t)walking.function)(path, s, flag, f), f);
}
#define WALK(function_, flags_, path_, ...) \
    __typeof__(walking) before = walking; \
    walking.function = (void *)function_, walking.flags = flags_; \
    int answer = real_(path_, __VA_ARGS__); \
    walking = before; \
    if (answer == -1) failed_at(errno, 0, 0, AT_FDCWD, path_, NULL); \
    else note_at('l', LOOKS, AT_FDCWD, path_, NULL); \
    return answer
#define AS(type, function) ((type)(void (*)(void))function)
ENTRY(ftw, MUCH)
ENTRY(ftw64, MUCH)
ENTRY(nftw, MUCH)
ENTRY(nftw64, MUCH)
ENTRY_OF_FIRST(nftw, MUCH)
ENTRY_OF_FIRST(nftw64, MUCH)
int ftw(const char *p, __ftw_func_t f, int n) {
    REAL(ftw, -1);
    WALK(f, 0, p, walk_old, n);
}
int ftw64(const char *p, __ftw64_func_t f, int n) {
    REAL(ftw64, -1);
    WALK(f, 0, p, AS(__ftw64_func_t, walk_old), n);
}
int nftw(const char *p, __nftw_func_t f, int n, int flags) {
    REAL(nftw, -1);
    WALK(f, flags, p, walk_new, n, flags);
}
int nftw64(const char *p, __nftw64_func_t f, int n, int flags) {
    REAL(nftw64, -1);
    WALK(f, flags, p, AS(__nftw64_func_t, walk_new), n, flags);
}
int old_nftw(const char *p, __nftw_func_t f, int n, int flags) {
    REAL_IN(real_of_old_nftw, nftw, -1);
    WALK(f, flags, p, walk_new, n, flags);
}
int old_nftw64(const char *p, __nftw64_func_t f, int n, int flags) {
    REAL_IN(real_of_old_nftw64, nftw64, -1);
    WALK(f, flags, p, AS(__nftw64_func_t, walk_new), n, flags);
}
FIRST(nftw);
FIRST(nftw64);

// fts: a directory that it is about to read, by the path from the directory where fts is then; an entry that it could not
// look at (FTS_NS), what that depended on; that it may not go into a directory, whose entries it then leaves out; and an l
// for a path that was given and is no directory. Where it may not go in, older C libraries give the directory once more as
// left (FTS_DP), and glibc 2.44 as an error (FTS_ERR), both with EACCES.
static int is_given(int level, int info) { return level == FTS_ROOTLEVEL && info != FTS_DP; }
static int is_shut(int info, int error) { return (info == FTS_DP || info == FTS_ERR) && error == EACCES; }
ENTRY(fts_read, MUCH)
ENTRY(fts64_read, MUCH)
FTSENT *fts_read(FTS *f) {
    REAL(fts_read, NULL);
    FTSENT *e = real_(f);
    if (e && e->fts_info == FTS_D) note_at('d', LISTS, AT_FDCWD, e->fts_accpath, NULL);
    else if (e && is_shut(e->fts_info, e->fts_errno)) note_rights(X_OK, 0, 0, 0, AT_FDCWD, e->fts_accpath, NULL);
    else if (e && e->fts_info == FTS_NS) failed_at(e->fts_errno, 0, 0, AT_FDCWD, e->fts_accpath, NULL);
    else if (e && is_given(e->fts_level, e->fts_info)) note_at('l', LOOKS, AT_FDCWD, e->fts_accpath, NULL);
    return e;
}
FTSENT64 *fts64_read(FTS64 *f) {
    REAL(fts64_read, NULL);
    FTSENT64 *e = real_(f);
    if (e && e->fts_info == FTS_D) note_at('d', LISTS, AT_FDCWD, e->fts_accpath, NULL);
    else if (e && is_shut(e->fts_info, e->fts_errno)) note_rights(X_OK, 0, 0, 0, AT_FDCWD, e->fts_accpath, NULL);
    else if (e && e->fts_info == FTS_NS) failed_at(e->fts_errno, 0, 0, AT_FDCWD, e->fts_accpath, NULL);
    else if (e && is_given(e->fts_level, e->fts_info)) note_at('l', LOOKS, AT_FDCWD, e->fts_accpath, NULL);
    return e;
}

ENTRY(stat, LITTLE)
ENTRY(stat64, LITTLE)
ENTRY(lstat, LITTLE)
ENTRY(lstat64, LITTLE)
ENTRY(fstatat, LITTLE)
ENTRY(fstatat64, LITTLE)
ENTRY(statx, LITTLE)
ENTRY(ftok, LITTLE)
int stat(const char *p, struct stat *s) {
    REAL(stat, -1);
    int answer = real_(p, s);
    return (int)looked_stat(answer, answer ? 0 : s->st_mode, 0, AT_FDCWD, p, FROM);
}
int stat64(const char *p, struct stat64 *s) {
    REAL(stat64, -1);
    int answer = real_(p, s);
    return (int)looked_stat(answer, answer ? 0 : s->st_mode, 0, AT_FDCWD, p, FROM);
}
int lstat(const char *p, struct stat *s) {
    REAL(lstat, -1);
    int answer = real_(p, s);
    return (int)looked_stat(answer, answer ? 0 : s->st_mode, AT_SYMLINK_NOFOLLOW, AT_FDCWD, p, FROM);
}
int lstat64(const char *p, struct stat64 *s) {
    REAL(lstat64, -1);
    int answer = real_(p, s);
    return (int)looked_stat(answer, answer ? 0 : s->st_mode, AT_SYMLINK_NOFOLLOW, AT_FDCWD, p, FROM);
}
int fstatat(int d, const char *p, struct stat *s, int f) {
    REAL(fstatat, -1);
    int answer = real_(d, p, s, f);
    return (int)looked_stat(answer, answer ? 0 : s->st_mode, f, d, p, FROM);
}
int fstatat64(int d, const char *p, struct stat64 *s, int f) {
    REAL(fstatat64, -1);
    int answer = real_(d, p, s, f);
    return (int)looked_stat(answer, answer ? 0 : s->st_mode, f, d, p, FROM);
}
int statx(int d, const char *restrict p, int f, unsigned m, struct statx *restrict s) {
    REAL(statx, -1);
    int answer = real_(d, p, f, m, s);
    return (int)looked_stat(answer, answer ? 0 : s->stx_mode, f, d, p, FROM);
}
// It makes its number of the file's, and nobody can tell whether another file has that one: only whether there is one.
key_t ftok(const char *p, int i) {
    REAL(ftok, -1);
    return (key_t)looked(real_(p, i), 0, AT_FDCWD, p, FROM);
}
// The names of the same looks before glibc 2.33. Programs that were built on an older system ask for these.
#define OLD(name, type, flags) \
    extern int name(int, const char *, struct type *); \
    ENTRY(name, LITTLE) \
    int name(int v, const char *p, struct type *s) { \
        REAL(name, -1); \
        int answer = real_(v, p, s); \
        return (int)looked_stat(answer, answer ? 0 : s->st_mode, flags, AT_FDCWD, p, FROM); \
    }
OLD(__xstat, stat, 0)
OLD(__xstat64, stat64, 0)
OLD(__lxstat, stat, AT_SYMLINK_NOFOLLOW)
OLD(__lxstat64, stat64, AT_SYMLINK_NOFOLLOW)
#define OLD_AT(name, type) \
    extern int name(int, int, const char *, struct type *, int); \
    ENTRY(name, LITTLE) \
    int name(int v, int d, const char *p, struct type *s, int f) { \
        REAL(name, -1); \
        int answer = real_(v, d, p, s, f); \
        return (int)looked_stat(answer, answer ? 0 : s->st_mode, f, d, p, FROM); \
    }
OLD_AT(__fxstatat, stat)
OLD_AT(__fxstatat64, stat64)
ENTRY(access, LITTLE)
ENTRY(faccessat, LITTLE)
ENTRY(euidaccess, LITTLE)
ENTRY(eaccess, LITTLE)
ENTRY(readlink, LITTLE)
ENTRY(readlinkat, LITTLE)
int access(const char *p, int m) {
    REAL(access, -1);
    return (int)asked_rights(real_(p, m), m, 0, AT_FDCWD, p, FROM);
}
int faccessat(int d, const char *p, int m, int f) {
    REAL(faccessat, -1);
    return (int)asked_rights(real_(d, p, m, f), m, f, d, p, FROM);
}
int euidaccess(const char *p, int m) {
    REAL(euidaccess, -1);
    return (int)asked_rights(real_(p, m), m, 0, AT_FDCWD, p, FROM);
}
int eaccess(const char *p, int m) {
    REAL(eaccess, -1);
    return (int)asked_rights(real_(p, m), m, 0, AT_FDCWD, p, FROM);
}
ssize_t readlink(const char *restrict p, char *restrict b, size_t n) {
    REAL(readlink, -1);
    ssize_t answer = real_(p, b, n);
    answered(answer >= 0 || errno == EINVAL, LOOKS | ITSELF, AT_FDCWD, p, FROM);
    return answer;
}
ssize_t readlinkat(int d, const char *restrict p, char *restrict b, size_t n) {
    REAL(readlinkat, -1);
    ssize_t answer = real_(d, p, b, n);
    answered(answer >= 0 || errno == EINVAL, LOOKS | ITSELF, d, p, FROM);
    return answer;
}
// After a call that makes a real path: each part of the way there is asked whether it is a link, by an l or an s for that
// part itself. What a link there leads to is the way from there on.
static void note_way(int dir, const char *path, const void *from) {
    if (!path || !*path || is_left_out(LOOKS, dir, path, from)) return;
    int before = errno, links = 0;
    char *room = listening() ? take_room() : NULL, *next = room ? room + ROOM / 2 : NULL;
    long size = room ? whole_path(dir, path, room) : -1;
    for (long i = 1; i <= size; i++) {
        if (i < size && room[i] != '/') continue;
        if (room[i - 1] == '/') continue;
        room[i] = 0;
        long n = K4(SYS_readlinkat, AT_FDCWD, room, next, PATH_MAX), rest = size - i;
        if (n > 0 || n == -EINVAL || n == -ENOENT) note_at(n == -ENOENT ? 's' : 'l', ITSELF, AT_FDCWD, room, from);
        if (i < size) room[i] = '/';
        if (n == -EINVAL) continue;
        if (n <= 0 || ++links > MOST_LINKS || n + size + 2 > ROOM / 2) break;
        memcpy(next + n, room + i, (size_t)rest);
        long folder = *next == '/' ? 0 : without_last_name(room, i);
        if (folder > 1) room[folder++] = '/';
        memcpy(room + folder, next, (size_t)(n + rest));
        size = folder + n + rest, i = folder ? folder - 1 : 0;
    }
    give_room(room);
    errno = before;
}

ENTRY(realpath, MUCH)
ENTRY(canonicalize_file_name, MUCH)
ENTRY_OF_FIRST(realpath, MUCH)
char *realpath(const char *restrict p, char *restrict b) {
    REAL(realpath, NULL);
    char *answer = real_(p, b);
    note_way(AT_FDCWD, p, FROM);
    answered(answer != NULL, LOOKS, AT_FDCWD, p, FROM);
    return answer;
}
char *old_realpath(const char *restrict p, char *restrict b) {
    REAL_IN(real_of_old_realpath, realpath, NULL);
    char *answer = real_(p, b);
    note_way(AT_FDCWD, p, FROM);
    answered(answer != NULL, LOOKS, AT_FDCWD, p, FROM);
    return answer;
}
FIRST(realpath);
extern char *__realpath_chk(const char *, char *, size_t);
ENTRY(__realpath_chk, MUCH)
char *__realpath_chk(const char *p, char *b, size_t n) {
    REAL(__realpath_chk, NULL);
    char *answer = real_(p, b, n);
    note_way(AT_FDCWD, p, FROM);
    answered(answer != NULL, LOOKS, AT_FDCWD, p, FROM);
    return answer;
}
char *canonicalize_file_name(const char *p) {
    REAL(canonicalize_file_name, NULL);
    char *answer = real_(p);
    note_way(AT_FDCWD, p, FROM);
    answered(answer != NULL, LOOKS, AT_FDCWD, p, FROM);
    return answer;
}

ENTRY(mkdir, LITTLE)
ENTRY(mkdirat, LITTLE)
ENTRY(rename, LITTLE)
ENTRY(renameat, LITTLE)
ENTRY(renameat2, LITTLE)
ENTRY(link, LITTLE)
ENTRY(linkat, LITTLE)
ENTRY(symlink, LITTLE)
ENTRY(symlinkat, LITTLE)
ENTRY(unlink, LITTLE)
ENTRY(unlinkat, LITTLE)
ENTRY(rmdir, LITTLE)
ENTRY(remove, LITTLE)
int mkdir(const char *p, mode_t m) {
    REAL(mkdir, -1);
    names_before(AT_FDCWD, p, 0, FROM);
    return (int)made(real_(p, m), 'm', MAKES, AT_FDCWD, p, FROM);
}
int mkdirat(int d, const char *p, mode_t m) {
    REAL(mkdirat, -1);
    names_before(d, p, 0, FROM);
    return (int)made(real_(d, p, m), 'm', MAKES, d, p, FROM);
}
int rename(const char *old, const char *new) {
    REAL(rename, -1);
    names_before(AT_FDCWD, old, 1, FROM), names_before(AT_FDCWD, new, 1, FROM);
    return (int)moved(real_(old, new), AT_FDCWD, old, AT_FDCWD, new, 0, FROM);
}
int renameat(int od, const char *old, int nd, const char *new) {
    REAL(renameat, -1);
    names_before(od, old, 1, FROM), names_before(nd, new, 1, FROM);
    return (int)moved(real_(od, old, nd, new), od, old, nd, new, 0, FROM);
}
int renameat2(int od, const char *old, int nd, const char *new, unsigned flags) {
    REAL(renameat2, -1);
    names_before(od, old, 1, FROM), names_before(nd, new, 1, FROM);
    return (int)moved(real_(od, old, nd, new, flags), od, old, nd, new, flags, FROM);
}
int link(const char *old, const char *new) {
    REAL(link, -1);
    names_before(AT_FDCWD, new, 0, FROM);
    return (int)linked(real_(old, new), AT_FDCWD, old, AT_FDCWD, new, FROM);
}
int linkat(int od, const char *old, int nd, const char *new, int flags) {
    REAL(linkat, -1);
    names_before(nd, new, 0, FROM);
    return (int)linked(real_(od, old, nd, new, flags), od, old, nd, new, FROM);
}
int symlink(const char *target, const char *new) {
    REAL(symlink, -1);
    names_before(AT_FDCWD, new, 0, FROM);
    return (int)made(real_(target, new), 'w', LINKS, AT_FDCWD, new, FROM);
}
int symlinkat(const char *target, int nd, const char *new) {
    REAL(symlinkat, -1);
    names_before(nd, new, 0, FROM);
    return (int)made(real_(target, nd, new), 'w', LINKS, nd, new, FROM);
}
int unlink(const char *p) {
    REAL(unlink, -1);
    names_before(AT_FDCWD, p, 1, FROM);
    return (int)made(real_(p), 'g', REMOVES, AT_FDCWD, p, FROM);
}
int unlinkat(int d, const char *p, int flags) {
    REAL(unlinkat, -1);
    names_before(d, p, 1, FROM);
    return (int)made(real_(d, p, flags), 'g', REMOVES, d, p, FROM);
}
int rmdir(const char *p) {
    REAL(rmdir, -1);
    names_before(AT_FDCWD, p, 1, FROM);
    return (int)made(real_(p), 'g', REMOVES, AT_FDCWD, p, FROM);
}
int remove(const char *p) {
    REAL(remove, -1);
    names_before(AT_FDCWD, p, 1, FROM);
    return (int)made(real_(p), 'g', REMOVES, AT_FDCWD, p, FROM);
}

// chdir: the directory, l, where it worked, by its path from the directory that it left, which is read before; where it
// failed, what that depended on.
static char *chdir_leaves(void) {
    char *room = listening() ? take_room() : NULL;
    if (room && (K2(SYS_getcwd, room, PATH_MAX) <= 0 || room[0] != '/')) give_room(room), room = NULL;
    return room;
}
static long went_into(long answer, char *left, const char *path, const void *from) {
    int error = errno;
    if (answer == 0 && left && path && *path == '/') note_at('l', 0, AT_FDCWD, path, from);
    else if (answer == 0 && left && path && *path) {
        size_t at = strlen(left), size = strnlen(path, PATH_MAX);
        if (left[at - 1] != '/') left[at++] = '/';
        memcpy(left + at, path, size), left[at + size] = 0;
        note_at('l', 0, AT_FDCWD, left, from);
    } else if (answer < 0) failed_at(error, 0, 0, AT_FDCWD, path, from);
    give_room(left);
    errno = error;
    return answer;
}
ENTRY(chdir, LITTLE)
int chdir(const char *p) {
    REAL(chdir, -1);
    char *left = chdir_leaves();
    return (int)went_into(real_(p), left, p, FROM);
}

// The calls that are alike, one row each, in the order of their names: the function; the number of the kernel's call that
// does the same with the same arguments, or NO_NUMBER; where among the arguments a0, a1, ... are the directory (N: none)
// and the path (N: the directory itself); what the answer tells; the type of the answer and the arguments. A kernel's call that no function of the C library makes is a row of NUMBERS.
//
//   LOOK     l where it worked, else what the failure depended on (failed_at)
//   ITS      as LOOK, of a link itself
//   SETS     as LOOK, and t where it worked
//   TIMES    as LOOK, and a c for the file before (b) and after that (x): what is in it stays, as with one that is opened to
//            write and closed again
//   LINK     as readlink: l where it had an answer or found what is no link (EINVAL)
//   MAKE     w for the new name where it worked, else what the failure depended on; the names of the directory before
//   LIST     d for the directory
//   TEMP     w for the name that the template became, else what the failure depended on; the names before
//   TEMPDIR  m for the directory that the template became, as TEMP
//   NAME     s for the name that the template became, which was not there
//   RING     the program is named (U): what it reads and writes through io_uring is not heard
enum heard_as { LOOK, ITS, SETS, TIMES, LINK, MAKE, LIST, TEMP, TEMPDIR, NAME, RING };
#define NO_NUMBER (-1)
#define ROWS(ROW) \
    ROW(__readlink_chk, NO_NUMBER, N, 0, LINK, ssize_t, (const char *a0, char *a1, size_t a2, size_t a3), (a0, a1, a2, a3)) \
    ROW(__readlinkat_chk, NO_NUMBER, 0, 1, LINK, ssize_t, (int a0, const char *a1, char *a2, size_t a3, size_t a4), \
        (a0, a1, a2, a3, a4)) \
    ROW(chmod, SYS_chmod, N, 0, SETS, int, (const char *a0, mode_t a1), (a0, a1)) \
    ROW(chown, SYS_chown, N, 0, LOOK, int, (const char *a0, uid_t a1, gid_t a2), (a0, a1, a2)) \
    ROW(fchmodat, SYS_fchmodat, 0, 1, SETS, int, (int a0, const char *a1, mode_t a2, int a3), (a0, a1, a2, a3)) \
    ROW(fchownat, SYS_fchownat, 0, 1, LOOK, int, (int a0, const char *a1, uid_t a2, gid_t a3, int a4), (a0, a1, a2, a3, a4)) \
    ROW(futimesat, SYS_futimesat, 0, 1, LOOK, int, (int a0, const char *a1, const struct timeval a2[2]), (a0, a1, a2)) \
    ROW(getdirentries, NO_NUMBER, 0, N, LIST, ssize_t, (int a0, char *a1, size_t a2, off_t *a3), (a0, a1, a2, a3)) \
    ROW(getdirentries64, NO_NUMBER, 0, N, LIST, ssize_t, (int a0, char *a1, size_t a2, off64_t *a3), (a0, a1, a2, a3)) \
    ROW(getxattr, SYS_getxattr, N, 0, LOOK, ssize_t, (const char *a0, const char *a1, void *a2, size_t a3), (a0, a1, a2, a3)) \
    ROW(inotify_add_watch, NO_NUMBER, N, 1, LOOK, int, (int a0, const char *a1, uint32_t a2), (a0, a1, a2)) \
    ROW(lchown, SYS_lchown, N, 0, ITS, int, (const char *a0, uid_t a1, gid_t a2), (a0, a1, a2)) \
    ROW(lgetxattr, SYS_lgetxattr, N, 0, ITS, ssize_t, (const char *a0, const char *a1, void *a2, size_t a3), (a0, a1, a2, a3)) \
    ROW(listxattr, SYS_listxattr, N, 0, LOOK, ssize_t, (const char *a0, char *a1, size_t a2), (a0, a1, a2)) \
    ROW(llistxattr, SYS_llistxattr, N, 0, ITS, ssize_t, (const char *a0, char *a1, size_t a2), (a0, a1, a2)) \
    ROW(lremovexattr, SYS_lremovexattr, N, 0, ITS, int, (const char *a0, const char *a1), (a0, a1)) \
    ROW(lsetxattr, SYS_lsetxattr, N, 0, ITS, int, (const char *a0, const char *a1, const void *a2, size_t a3, int a4), \
        (a0, a1, a2, a3, a4)) \
    ROW(lutimes, NO_NUMBER, N, 0, ITS, int, (const char *a0, const struct timeval a1[2]), (a0, a1)) \
    ROW(mkdtemp, NO_NUMBER, N, 0, TEMPDIR, char *, (char *a0), (a0)) \
    ROW(mkfifo, NO_NUMBER, N, 0, MAKE, int, (const char *a0, mode_t a1), (a0, a1)) \
    ROW(mkfifoat, NO_NUMBER, 0, 1, MAKE, int, (int a0, const char *a1, mode_t a2), (a0, a1, a2)) \
    ROW(mknod, SYS_mknod, N, 0, MAKE, int, (const char *a0, mode_t a1, dev_t a2), (a0, a1, a2)) \
    ROW(mknodat, SYS_mknodat, 0, 1, MAKE, int, (int a0, const char *a1, mode_t a2, dev_t a3), (a0, a1, a2, a3)) \
    ROW(mkostemp, NO_NUMBER, N, 0, TEMP, int, (char *a0, int a1), (a0, a1)) \
    ROW(mkostemp64, NO_NUMBER, N, 0, TEMP, int, (char *a0, int a1), (a0, a1)) \
    ROW(mkostemps, NO_NUMBER, N, 0, TEMP, int, (char *a0, int a1, int a2), (a0, a1, a2)) \
    ROW(mkostemps64, NO_NUMBER, N, 0, TEMP, int, (char *a0, int a1, int a2), (a0, a1, a2)) \
    ROW(mkstemp, NO_NUMBER, N, 0, TEMP, int, (char *a0), (a0)) \
    ROW(mkstemp64, NO_NUMBER, N, 0, TEMP, int, (char *a0), (a0)) \
    ROW(mkstemps, NO_NUMBER, N, 0, TEMP, int, (char *a0, int a1), (a0, a1)) \
    ROW(mkstemps64, NO_NUMBER, N, 0, TEMP, int, (char *a0, int a1), (a0, a1)) \
    ROW(mktemp, NO_NUMBER, N, 0, NAME, char *, (char *a0), (a0)) \
    ROW(name_to_handle_at, SYS_name_to_handle_at, 0, 1, LOOK, int, \
        (int a0, const char *a1, struct file_handle *a2, int *a3, int a4), (a0, a1, a2, a3, a4)) \
    ROW(pathconf, NO_NUMBER, N, 0, LOOK, long, (const char *a0, int a1), (a0, a1)) \
    ROW(removexattr, SYS_removexattr, N, 0, LOOK, int, (const char *a0, const char *a1), (a0, a1)) \
    ROW(setxattr, SYS_setxattr, N, 0, LOOK, int, (const char *a0, const char *a1, const void *a2, size_t a3, int a4), \
        (a0, a1, a2, a3, a4)) \
    ROW(statfs, SYS_statfs, N, 0, LOOK, int, (const char *a0, struct statfs *a1), (a0, a1)) \
    ROW(statfs64, NO_NUMBER, N, 0, LOOK, int, (const char *a0, struct statfs64 *a1), (a0, a1)) \
    ROW(statvfs, NO_NUMBER, N, 0, LOOK, int, (const char *a0, struct statvfs *a1), (a0, a1)) \
    ROW(statvfs64, NO_NUMBER, N, 0, LOOK, int, (const char *a0, struct statvfs64 *a1), (a0, a1)) \
    ROW(utime, SYS_utime, N, 0, TIMES, int, (const char *a0, const struct utimbuf *a1), (a0, a1)) \
    ROW(utimensat, SYS_utimensat, 0, 1, TIMES, int, (int a0, const char *a1, const struct timespec a2[2], int a3), \
        (a0, a1, a2, a3)) \
    ROW(utimes, SYS_utimes, N, 0, TIMES, int, (const char *a0, const struct timeval a1[2]), (a0, a1))
#define NUMBERS(NUMBER) \
    NUMBER(getdents, SYS_getdents, 0, N, LIST) \
    NUMBER(io_uring_setup, SYS_io_uring_setup, N, N, RING)

#define THROUGH_RING "it reads and writes through io_uring, which this library does not hear"
static void name_this_program(const char *why) {
    if (!listening() || seen_before(hash_of(1469598103934665603u ^ 'U', why, strlen(why)))) return;
    char *room = take_room();
    long size = room ? K4(SYS_readlinkat, AT_FDCWD, "/proc/self/exe", room, PATH_MAX - 1) : -1;
    if (size > 0) room[size] = 0, say_whole('U', (struct part){"", 0}, AT_FDCWD, room, why);
    else lose();
    give_room(room);
}

static long heard(enum heard_as as, long answer, int dir, const char *path, const void *from) {
    int error = errno;
    switch (as) {
    case SETS:
    case TIMES:
        if (answer >= 0 && as == SETS) note_at('t', LOOKS, dir, path, from);
        if (answer >= 0 && as == TIMES) note_own_at('x', dir, path, 0);
        __attribute__((fallthrough));
    case LOOK:
    case ITS:
        if (answer >= 0) note_at('l', as == ITS ? LOOKS | ITSELF : LOOKS, dir, path, from);
        else failed_at(error, 0, as == ITS ? LOOKS | ITSELF : LOOKS, dir, path, from);
        break;
    case LINK: answered(answer >= 0 || error == EINVAL, LOOKS | ITSELF, dir, path, from); break;
    case MAKE: made(answer, 'w', 0, dir, path, from); break;
    case LIST: took(answer, 'd', LISTS, dir, path, from); break;
    case TEMP:
    case TEMPDIR:
        if (as == TEMP && answer >= 0) to_write(answer, O_RDWR | O_CREAT | O_EXCL);
        if (as == TEMP ? answer >= 0 : answer != 0) note_at(as == TEMP ? 'w' : 'm', 0, dir, path, from);
        else not_changed(error, 0, 1, 0, dir, path, from);
        break;
    case NAME: if (answer && path && *path) failed_at(ENOENT, 0, 0, dir, path, from); break;
    case RING: if (answer >= 0) name_this_program(THROUGH_RING); break;
    }
    look_is_over(from);
    errno = error;
    return answer;
}

#define AT_N AT_FDCWD
#define AT_0 (int)a0
#define PATH_N "."
#define PATH_0 (const char *)a0
#define PATH_1 (const char *)a1
#define NONE_LOOK -1
#define NONE_ITS -1
#define NONE_SETS -1
#define NONE_TIMES -1
#define NONE_LINK -1
#define NONE_MAKE -1
#define NONE_LIST -1
#define NONE_TEMP -1
#define NONE_TEMPDIR NULL
#define NONE_NAME NULL
#define NAMES_BEFORE(as) ((as) == MAKE || (as) == TEMP || (as) == TEMPDIR)
#define STAND_IN(name, number, at, path, as, type, parameters, arguments) \
    extern type name parameters; \
    ENTRY(name, LITTLE) \
    type name parameters { \
        REAL(name, (type)NONE_##as); \
        if (NAMES_BEFORE(as)) names_before(AT_##at, PATH_##path, 0, FROM); \
        if ((as) == TIMES) note_own_at('b', AT_##at, PATH_##path, 0); \
        type answer = real_ arguments; \
        heard(as, (long)answer, AT_##at, PATH_##path, FROM); \
        return answer; \
    }
ROWS(STAND_IN)

// The rows by the number of the kernel's call, for syscall().
#define INDEX_N -1
#define INDEX_0 0
#define INDEX_1 1
static const struct numbered {
    long number;
    signed char at, path;
    enum heard_as as;
} numbered[] = {
#define NUMBERED(name, number, at, path, as, ...) {number, INDEX_##at, INDEX_##path, as},
    ROWS(NUMBERED) NUMBERS(NUMBERED)
};

static const struct numbered *numbered_as(long number) {
    for (size_t i = 0; number >= 0 && i < sizeof numbered / sizeof *numbered; i++)
        if (numbered[i].number == number) return &numbered[i];
    return NULL;
}

// After truncate: as an open that cuts the file to nothing (w), or that keeps some of it (b).
static long cut(long answer, const char *path, long long length, const void *from) {
    int error = errno;
    if (answer == 0) note_own_at('m', AT_FDCWD, path, 0);
    if (answer == 0) note_at(length ? 'b' : 'w', CUTS, AT_FDCWD, path, from);
    else refused_to_write(error, CUTS, AT_FDCWD, path, from), failed_at(error, 0, CUTS, AT_FDCWD, path, from);
    errno = error;
    return answer;
}
ENTRY(truncate, LITTLE)
ENTRY(truncate64, LITTLE)
int truncate(const char *p, off_t n) {
    REAL(truncate, -1);
    return (int)cut(real_(p, n), p, n, FROM);
}
int truncate64(const char *p, off64_t n) {
    REAL(truncate64, -1);
    return (int)cut(real_(p, n), p, n, FROM);
}

static const char *hex(const char *at, uintptr_t *number) {
    for (*number = 0; (*at >= '0' && *at <= '9') || (*at >= 'a' && *at <= 'f'); at++)
        *number = *number << 4 | (uintptr_t)(*at <= '9' ? *at - '0' : *at - 'a' + 10);
    return at;
}

// The file whose code lies at this address, or NULL for none. The kernel knows it too, and the loader would let this wait
// until another thread has loaded its library (dladdr). `room` is the name's place.
static const char *file_of_code(const void *code, char *room) {
    int file = (int)K4(SYS_openat, AT_FDCWD, "/proc/self/maps", O_RDONLY | O_CLOEXEC, 0);
    const char *found = NULL;
    size_t held = 0;
    int is_over = file < 0;
    if (file < 0) lose();
    for (long got; !is_over && (got = K3(SYS_read, file, room + held, ROOM - held)) > 0;) {
        char *line = room, *end;
        held += (size_t)got;
        while (!is_over && (end = memchr(line, '\n', held - (size_t)(line - room)))) {
            uintptr_t from, to;
            hex(hex(line, &from) + 1, &to);
            *end = 0;
            is_over = (uintptr_t)code < to;  // they are in the order of their addresses
            if (is_over && (uintptr_t)code >= from) found = strchr(line, '/');
            line = end + 1;
        }
        held -= (size_t)(line - room);
        if (!is_over) memmove(room, line, held);
    }
    if (file >= 0) K1(SYS_close, file);
    return found;
}

// Beside the v of a variable: which file has the code that asked for it, where that is not installed. Not of a started Python
// itself, which asks for some thirty at its start.
static void note_asker(const char *name, const void *from) {
    if (!listening() || !name || !*name || (!in_stage && from_interpreter(from))) return;
    int before = errno;
    size_t size = strnlen(name, PATH_MAX);
    char *room = NULL;
    if (!seen_before(hash_of(1469598103934665603u ^ 'V' ^ (uint64_t)(uintptr_t)from << 8, name, size)) && (room = take_room())) {
        const char *file = file_of_code(from, room);
        if (file && !installed(file)) say_whole('V', (struct part){name, size + 1}, AT_FDCWD, file, NULL);
    }
    give_room(room);
    errno = before;
}
ENTRY(getenv, LITTLE)
ENTRY(secure_getenv, LITTLE)
char *getenv(const char *n) {
    REAL(getenv, NULL);
    note_at('v', 0, AT_FDCWD, n, FROM);
    note_asker(n, FROM);
    return real_(n);
}
char *secure_getenv(const char *n) {
    REAL(secure_getenv, NULL);
    note_at('v', 0, AT_FDCWD, n, FROM);
    note_asker(n, FROM);
    return real_(n);
}
// Only a program built against a C library older than 2.17 asks for __secure_getenv.
extern char *__secure_getenv(const char *);
ENTRY_OF(old_secure_getenv, __secure_getenv, "GLIBC_2.2.5", LITTLE)
char *old_secure_getenv(const char *n) {
    REAL_IN(real_of_old_secure_getenv, __secure_getenv, NULL);
    note_at('v', 0, AT_FDCWD, n, FROM);
    note_asker(n, FROM);
    return real_(n);
}
__asm__(".symver old_secure_getenv, __secure_getenv@GLIBC_2.2.5, remove");

// What the C library opens inside itself goes past the tables of all others. A file of which it has the path from somebody
// is noted; of a directory in which it looks for one itself it is said. What is installed is nobody's concern.
static void opened_inside(const char *path, const char *why) {
    struct stat s;
    if (!listening() || !path || !*path || installed(path)) return;
    int before = errno;
    if (!why) note_at(K4(SYS_newfstatat, AT_FDCWD, path, &s, 0) ? 's' : 'r', 0, AT_FDCWD, path, NULL);
    else if (!seen_before(hash_of(1469598103934665603u ^ 'U', path, strlen(path))))
        say_whole('U', (struct part){"", 0}, AT_FDCWD, path, why);
    errno = before;
}

// The file of the time zone, where a variable names it.
static void zone_is_read(void) {
    if (!listening()) return;
    const char *zone = value_in(environ, "TZ=", 3), *folder = value_in(environ, "TZDIR=", 6);
    if (zone && *zone == ':') zone++;
    if (!zone || !*zone) return;
    if (*zone == '/') return opened_inside(zone, NULL);
    size_t size = folder ? strlen(folder) : 0, more = strlen(zone);
    char *room = size && size + more + 2 < ROOM ? take_room() : NULL;
    if (!room) return;
    memcpy(room, folder, size), room[size] = '/', memcpy(room + size + 1, zone, more + 1);
    opened_inside(room, NULL);
    give_room(room);
}
ENTRY(tzset, MUCH)
ENTRY(localtime, MUCH)
ENTRY(localtime_r, MUCH)
ENTRY(mktime, MUCH)
ENTRY(setlocale, MUCH)
ENTRY(bindtextdomain, MUCH)
ENTRY(setmntent, MUCH)
void tzset(void) {
    REAL(tzset, (void)0);
    zone_is_read();
    real_();
}
struct tm *localtime(const time_t *at) {
    REAL(localtime, NULL);
    zone_is_read();
    return real_(at);
}
struct tm *localtime_r(const time_t *at, struct tm *into) {
    REAL(localtime_r, NULL);
    zone_is_read();
    return real_(at, into);
}
time_t mktime(struct tm *at) {
    REAL(mktime, -1);
    zone_is_read();
    return real_(at);
}
char *setlocale(int what, const char *name) {
    REAL(setlocale, NULL);
    if (name) opened_inside(value_in(environ, "LOCPATH=", 8), "the C library reads the language there, and nobody hears which files");
    return real_(what, name);
}
char *bindtextdomain(const char *domain, const char *folder) {
    REAL(bindtextdomain, NULL);
    opened_inside(folder, "the C library reads its messages there, and nobody hears which files");
    return real_(domain, folder);
}
FILE *setmntent(const char *file, const char *how) {
    REAL(setmntent, NULL);
    if (file && how && *how == 'r') opened_inside(file, NULL);
    return real_(file, how);
}

// Where a thread's own stack for its handlers is (`own_stack`). Not known is one that the thread gets by the kernel's call
// itself after its first function here, or whose first function here is called in a handler on it with SS_AUTODISARM, as the
// thread has none for that time, and that a handler set for itself alone: the kernel gives back the one before. To ask
// changes nothing.
ENTRY(sigaltstack, LITTLE)
BEFORE_ALL int sigaltstack(const stack_t *restrict now, stack_t *restrict before) {
    __typeof__(&sigaltstack) real_ = (__typeof__(&sigaltstack))real_of_sigaltstack.found;  // NULL until `start`
    int answer = real_ ? real_(now, before) : (int)kernel_answer(K2(SYS_sigaltstack, now, before));
    if (now && !answer) look_at_own_stack();
    return answer;
}

// syscall() with the numbers of the calls above. A vfork or a clone goes past without a frame of its own, since the child
// may return on the parent's stack or on another.
BEFORE_ALL static long kernel_answer(long answer) {
    if (answer < 0 && answer > -4096) return errno = (int)-answer, -1;
    return answer;
}

// Where errno is from the start of a thread's own part, which is the same in each thread: so the call below sets it without a
// call of its own, which a small stack may have no room for. 0 until `start`.
static IN_ENTRY long errno_at;
static void find_errno(void) {
    long thread;
    __asm__("mov %%fs:0, %0" : "=r"(thread));
    errno_at = (long)&errno - thread;
}
__attribute__((used)) long syscall_failed(long answer) { return kernel_answer(answer); }
__attribute__((used)) long watched_syscall(long number, ...);
__asm__(".text\n"
        ".p2align 4\n"
        ".globl syscall\n"
        ".type syscall, @function\n"
        "syscall:\n"
        "    endbr64\n"
        "    cmpq $56, %rdi\n"
        "    je 1f\n"
        "    cmpq $58, %rdi\n"
        "    je 1f\n"
        "    cmpq $435, %rdi\n"
        "    je 1f\n"
        IF_NO_ROOM(STARTS)
        "    jmp watched_syscall\n"
        "9:  lea 1f(%rip), %r10\n"
        "    jmp pass_by\n"
        "1:  mov %rdi, %rax\n"
        "    mov %rsi, %rdi\n"
        "    mov %rdx, %rsi\n"
        "    mov %rcx, %rdx\n"
        "    mov %r8, %r10\n"
        "    mov %r9, %r8\n"
        "    mov 8(%rsp), %r9\n"
        "    syscall\n"
        "    cmpq $-4095, %rax\n"
        "    jae 2f\n"
        "    ret\n"
        "2:  mov errno_at(%rip), %r11\n"
        "    test %r11, %r11\n"
        "    jz 3f\n"
        "    neg %eax\n"
        "    mov %eax, %fs:(%r11)\n"
        "    mov $-1, %rax\n"
        "    ret\n"
        "3:  mov %rax, %rdi\n"
        "    jmp syscall_failed\n"
        ".size syscall, .-syscall\n");

long watched_syscall(long number, ...) {
    long a[6];
    va_list all;
    va_start(all, number);
    for (int i = 0; i < 6; i++) a[i] = va_arg(all, long);
    va_end(all);
    const void *from = FROM;
    const char *first = (const char *)a[0], *second = (const char *)a[1];
    int dir = (int)a[0];
    switch (number) {
    case SYS_execve: return run_execve(first, (char *const *)a[1], (char *const *)a[2]);
    case SYS_execveat: return run_execveat(dir, second, (char *const *)a[2], (char *const *)a[3], (int)a[4]);
    case SYS_chdir: {
        char *left = chdir_leaves();
        return went_into(kernel_answer(K1(SYS_chdir, a[0])), left, first, from);
    }
    case SYS_open: if (a[1] & O_CREAT) names_before(AT_FDCWD, first, 0, from); break;
    case SYS_openat: if (a[2] & O_CREAT) names_before(dir, second, 0, from); break;
    case SYS_openat2: names_before(dir, second, 0, from); break;  // its flags are in memory that may not be there
    case SYS_creat: case SYS_mkdir: names_before(AT_FDCWD, first, 0, from); break;
    case SYS_mkdirat: names_before(dir, second, 0, from); break;
    case SYS_rename: names_before(AT_FDCWD, first, 1, from), names_before(AT_FDCWD, second, 1, from); break;
    case SYS_unlink: case SYS_rmdir: names_before(AT_FDCWD, first, 1, from); break;
    case SYS_unlinkat: names_before(dir, second, 1, from); break;
    case SYS_link: case SYS_symlink: names_before(AT_FDCWD, second, 0, from); break;
    case SYS_renameat: case SYS_renameat2: names_before(dir, second, 1, from), names_before((int)a[2], (const char *)a[3], 1, from); break;
    case SYS_linkat: names_before((int)a[2], (const char *)a[3], 0, from); break;
    case SYS_symlinkat: names_before((int)a[1], (const char *)a[2], 0, from); break;
    }
    const struct numbered *row = numbered_as(number);
    int at = row && row->at >= 0 ? (int)a[row->at] : AT_FDCWD;
    const char *path = !row ? NULL : row->path >= 0 ? (const char *)a[row->path] : ".";
    if (row && NAMES_BEFORE(row->as)) names_before(at, path, 0, from);
    long answer = kernel_answer(K6(number, a[0], a[1], a[2], a[3], a[4], a[5]));
    int error = errno;
    if (row) heard(row->as, answer, at, path, from);
    switch (number) {
    case SYS_open: opened(answer, (int)a[1], AT_FDCWD, first, from); break;
    case SYS_creat: opened(answer, O_WRONLY | O_CREAT | O_TRUNC, AT_FDCWD, first, from); break;
    case SYS_openat: opened(answer, (int)a[2], dir, second, from); break;
    case SYS_openat2: opened_how(answer, (const struct open_how *)a[2], dir, second, from); break;
    case SYS_stat: looked(answer, 0, AT_FDCWD, first, from); break;
    case SYS_lstat: looked(answer, AT_SYMLINK_NOFOLLOW, AT_FDCWD, first, from); break;
    case SYS_newfstatat: looked(answer, (int)a[3], dir, second, from); break;
    case SYS_statx: looked(answer, (int)a[2], dir, second, from); break;
    case SYS_access: asked_rights(answer, (int)a[1], 0, AT_FDCWD, first, from); break;
    case SYS_faccessat: asked_rights(answer, (int)a[2], 0, dir, second, from); break;
    case SYS_faccessat2: asked_rights(answer, (int)a[2], (int)a[3], dir, second, from); break;
    case SYS_readlink: answered(answer >= 0 || errno == EINVAL, LOOKS | ITSELF, AT_FDCWD, first, from); break;
    case SYS_readlinkat: answered(answer >= 0 || errno == EINVAL, LOOKS | ITSELF, dir, second, from); break;
    case SYS_mkdir: made(answer, 'm', MAKES, AT_FDCWD, first, from); break;
    case SYS_mkdirat: made(answer, 'm', MAKES, dir, second, from); break;
    case SYS_rename: moved(answer, AT_FDCWD, first, AT_FDCWD, second, 0, from); break;
    case SYS_link: linked(answer, AT_FDCWD, first, AT_FDCWD, second, from); break;
    case SYS_symlink: made(answer, 'w', LINKS, AT_FDCWD, second, from); break;
    case SYS_renameat: moved(answer, dir, second, (int)a[2], (const char *)a[3], 0, from); break;
    case SYS_renameat2: moved(answer, dir, second, (int)a[2], (const char *)a[3], (unsigned)a[4], from); break;
    case SYS_linkat: linked(answer, dir, second, (int)a[2], (const char *)a[3], from); break;
    case SYS_symlinkat: made(answer, 'w', LINKS, (int)a[1], (const char *)a[2], from); break;
    case SYS_getdents64: took(answer, 'd', LISTS, dir, ".", from); break;
    case SYS_unlink: case SYS_rmdir: made(answer, 'g', REMOVES, AT_FDCWD, first, from); break;
    case SYS_unlinkat: made(answer, 'g', REMOVES, dir, second, from); break;
    case SYS_truncate: cut(answer, first, (long long)a[1], from); break;
    case SYS_sigaltstack: if (a[0]) look_at_own_stack(); break;
    }
    errno = error;
    return answer;
}

// The start of each process that has this library.

static struct place *attach(const char *path, struct place *into, size_t room) {
    size_t size = strlen(path);
    if (sizeof WATCH + size > room) return NULL;
    int fd = (int)K3(SYS_openat, AT_FDCWD, path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return NULL;
    void *map = MAP_FAILED;
    uint64_t length = 1ull << 30;
    for (; length >= 1ull << 22; length >>= 4) {
        map = (void *)K6(SYS_mmap, 0, length, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0);
        if ((unsigned long)map <= -4096ul) break;
    }
    K1(SYS_close, fd);
    if ((unsigned long)map > -4096ul) return NULL;
    into->notes = map, into->length = length;
    memcpy(into->variable, WATCH, sizeof WATCH - 1);
    memcpy(PATH_OF(into), path, size + 1);
    return into;
}

static struct {
    struct place place;
    char room[sizeof WATCH + PATH_MAX];
} handed;

OUT void watch_note(char kind, const char *text);
static void (*others_note)(char, const char *);  // of a library like this one that the process had before, or its own

// Takes from the environment what tells of this library, and connects the notes of the stage that the program belongs to.
static void connect_notes(void) {
    char **env = environ, **watch = NULL, **preload = NULL;
    for (size_t i = 0; env && env[i]; i++)
        if (!strncmp(env[i], WATCH, sizeof WATCH - 1)) watch = &env[i];
        else if (!strncmp(env[i], PRELOAD, sizeof PRELOAD - 1)) preload = &env[i];
    if (!watch) return;
    const char *notes = *watch + sizeof WATCH - 1;
    char *value = preload ? *preload + sizeof PRELOAD - 1 : NULL;
    int ours = value && self_size && !strncmp(value, self, self_size) && (value[self_size] == ':' || !value[self_size]);
    char **gone[2] = {watch, ours && !value[self_size] ? preload : NULL};
    if (ours && value[self_size]) memmove(value, value + self_size + 1, strlen(value + self_size + 1) + 1);
    size_t to = 0;
    for (size_t i = 0; env[i]; i++)
        if (&env[i] != gone[0] && &env[i] != gone[1]) env[to++] = env[i];
    env[to] = NULL;
    if (!*notes || !attach(notes, &handed.place, sizeof handed.room)) return;
    if (memcmp(handed.place.notes->magic, MAGIC, 8)) return (void)K2(SYS_munmap, handed.place.notes, handed.place.length);
    atomic_store(&here, &handed.place);
    char line[48];
    size_t n = decimal(line, K0(SYS_getpid));
    line[n++] = ' ';
    n += decimal(line + n, K0(SYS_getppid));
    put('P', &(struct part){line, n}, 1);
    const char *program = (const char *)getauxval(AT_EXECFN);
    if (program) note_at('r', 0, AT_FDCWD, program, NULL);
}

__attribute__((constructor)) static void start(void) {
    int before = errno;
    Dl_info info;
    if (dladdr((void *)start, &info) && info.dli_fname && strlen(info.dli_fname) < sizeof self)
        self_size = strlen(info.dli_fname), memcpy(self, info.dli_fname, self_size + 1);
    find_errno();
    connect_notes();  // first: a dlsym of another library can read a file as it is asked
    find_python();
    others_note = (__typeof__(others_note))dlsym(RTLD_DEFAULT, "watch_note");
    if (others_note == watch_note && dl_iterate_phdr(comes_first, NULL) == 2) came_late = 1;
    for (struct real *real = __start_reals; real < __stop_reals; real++) next_of(real);
    has_asked = 1;
    if (atomic_load(&here)) look_at_libraries(IF_NEW), hook_python(0);
    for (int fd = 0; fd < 3; fd++) mark_written(fd);
    errno = before;
}

__attribute__((destructor)) static void stop(void) {
    if (!in_stage && is_written(1)) fflush(stdout);  // which the C library does only after this
    for (int fd = 0; fd < 3 && !in_stage; fd++) lets_go(fd);
    if (!in_stage) look_at_libraries(IF_NEW);
}

// What Python calls.

static uint64_t kept[KNOWN];
static int kept_count;
static uint64_t kept_stamp;  // of the file, as `kept` has it
static char keep_at[PATH_MAX];

static void fill_known(_Atomic uint64_t *known) {
    for (int i = 0; i < kept_count; i++) keep_verdict(known, kept[i], (int)(kept[i] & 7));
}

// Takes the answers that the file has now, where another process wrote it since this one read it. Whether it did.
static int read_kept(struct place *p) {
    if (!*keep_at) return 0;
    char path[PATH_MAX + 16];
    snprintf(path, sizeof path, "%s/known", keep_at);
    int fd = (int)K3(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    struct stat s;
    uint64_t stamp = K2(SYS_fstat, fd, &s) == 0 ? stamp_key(&s) : 0;
    long n = stamp && stamp != kept_stamp ? K3(SYS_read, fd, kept, sizeof kept / 2) : -1;
    K1(SYS_close, fd);
    if (n < 0) return 0;
    kept_stamp = stamp;
    kept_count = (int)(n / 8);
    for (int i = 0; i < kept_count; i++)
        if (!kept[i]) kept[i--] = kept[--kept_count];
    if (p) fill_known(p->notes->known);
    return 1;
}

static int in_order(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// The answers of this stage go to the file, new ones first, so that the oldest fall out once there are KNOWN / 2.
static void write_kept(struct place *p) {
    if (!*keep_at) return;
    uint64_t now[KNOWN], old[KNOWN];
    memcpy(old, kept, kept_count * sizeof *kept);
    qsort(old, kept_count, sizeof *old, in_order);
    int count = 0;
    for (int i = 0; i < KNOWN; i++) {
        uint64_t one = atomic_load(&p->notes->known[i]);
        if (one && !bsearch(&one, old, kept_count, sizeof *old, in_order)) now[count++] = one;
    }
    if (!count) return;
    for (int j = 0; j < kept_count && count < KNOWN / 2; j++) now[count++] = kept[j];
    memcpy(kept, now, count * sizeof *now), kept_count = count;
    char path[PATH_MAX + 64], final[PATH_MAX + 16];
    snprintf(path, sizeof path, "%s/known.%ld", keep_at, K0(SYS_getpid));
    snprintf(final, sizeof final, "%s/known", keep_at);
    int fd = (int)K4(SYS_openat, AT_FDCWD, path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    long wrote = K3(SYS_write, fd, kept, count * sizeof *kept);
    K1(SYS_close, fd);
    if (wrote == (long)(count * sizeof *kept)) K2(SYS_rename, path, final);
    else K1(SYS_unlink, path);
}

static void end(void) {
    struct place *p = atomic_load(&here);
    if (!p) return;
    if (in_stage) wait_for_loads();
    look_at_libraries(LAST);
    write_kept(p);
    atomic_store(&here, NULL);
    in_stage = 0;
    if (atomic_load(&writing) == 0)
        K2(SYS_munmap, p->notes, p->length);
    else
        K6(SYS_mmap, p->notes, p->length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
}

// This process is itself a program whose notes somebody reads, and now makes notes of its own, with this library or with
// another one. From here on they get none of it, and are told so.
static void leave_others(void) {
    static const char why[] = "it begins to watch programs of its own, and from then on nobody else hears it";
    int is_other = others_note && others_note != watch_note;
    if (!is_other && atomic_load(&here) != &handed.place) return;
    char text[PATH_MAX + sizeof why + 2];
    long size = K4(SYS_readlinkat, AT_FDCWD, "/proc/self/exe", text, PATH_MAX);
    if (size <= 0) size = 1, text[0] = '?';
    memcpy(text + size, ": ", 2), memcpy(text + size + 2, why, sizeof why);
    is_other ? others_note('U', text) : watch_note('U', text);
}

/// Makes the notes at `notes` (anew, where a file was there), maps them, and notes from now on in this process and in each
/// program that it starts. A stage that was noted before ends. The first call puts an audit hook into Python, where this
/// process has Python, and this library's functions into the tables of each library that is there: the interpreter (main
/// program and libpython) gets all but the looks, the C library, the loader and this library none. A call of `dlsym` for one
/// of these names from such a library finds ours. 0, or errno.
OUT int watch_begin(const char *notes) {
    int before = errno;
    if (!notes || !*notes) return EINVAL;
    leave_others();
    end();
    char path[PATH_MAX];
    size_t size = strlen(notes), at = 0;
    if (*notes != '/') {
        long got = K2(SYS_getcwd, path, sizeof path);
        if (got <= 0) return (int)-got;
        at = (size_t)got - 1;
        path[at++] = '/';
    }
    if (at + size >= sizeof path) return ENAMETOOLONG;
    memcpy(path + at, notes, size + 1);
    K1(SYS_unlink, path);
    int fd = (int)K4(SYS_openat, AT_FDCWD, path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) return -fd;
    uint64_t first = sizeof(struct notes), ready = (first + CHUNK + CHUNK - 1) & ~(CHUNK - 1);
    long got = fsize_allows(ready) ? K4(SYS_fallocate, fd, 0, 0, ready) : -EFBIG;
    K1(SYS_close, fd);
    struct place *p = got < 0 ? NULL : malloc(sizeof *p + sizeof WATCH + strlen(path));
    if (!p || !attach(path, p, sizeof WATCH + strlen(path))) {
        free(p);
        K1(SYS_unlink, path);
        errno = before;
        return got < 0 ? (int)-got : ENOMEM;
    }
    struct notes *n = p->notes;
    atomic_store(&n->used, first);
    atomic_store(&n->ready, ready);
    atomic_store(&n->first, first);
    fill_known(n->known);
    struct timespec now;
    n->began = clock_gettime(CLOCK_REALTIME, &now) ? 0 : nanoseconds(now);
    atomic_thread_fence(memory_order_release);
    memcpy(n->magic, MAGIC, 8);
    _Atomic uint64_t *table = atomic_load(&noted);
    if (table) K6(SYS_mmap, table, NOTED * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
    hook_python(1);
    static int once;
    if (!once++) __register_atfork(NULL, after_a_fork, in_a_fork, NULL);
    in_stage = 1;
    look_at_own_stack();
    atomic_store(&here, p);
    look_at_libraries(BEGIN);
    errno = before;
    return 0;
}

/// Stops noting in this process. The file stays for the reader. Threads, forked processes and programs of the stage may
/// still write into it, never into the notes of the next stage that they can be told apart from. A program that one of them
/// starts finds the file by its name, and so does one that needs more room.
OUT void watch_end(void) {
    int before = errno;
    end();
    errno = before;
}

/// A note of any kind, as it is given: for Python's hooks in a forked child. Each kind and text is noted once in a process,
/// but a path that was taken away (g) and is made again (w, b, m), or the other way round, is noted again. These tell a new
/// name before it is made. K, which is no note, comes before Python forks: what other code of Python does in the child
/// before those hooks say that they hear it (k) is then not taken for that of a process that C code forked.
OUT void watch_note(char kind, const char *text) {
    if (kind == 'K') {
        python_forks = 1;
        return;
    }
    if (!listening() || !text) return;
    int before = errno;
    if (kind == 'w' || kind == 'b' || kind == 'm' || kind == 'g') names_before(AT_FDCWD, text, kind == 'w' || kind == 'g', NULL);
    size_t size = strlen(text);
    uint64_t seed = 1469598103934665603u ^ 0x5a00;
    if (!seen_before(hash_of(seed ^ (unsigned char)kind, text, size))) put(kind, &(struct part){text, size}, 1);
    forget_the_other_side(seed, kind, text, size);
    errno = before;
}

/// How many looks came here in the process of a stage: whether those of Python itself do.
OUT uint64_t watch_looks(void) { return atomic_load(&looks); }

static int is_plain(void *value, const void *entry) {
    const void *kind = ((void *const *)value)[1], *const *plain = of_python.kinds;
    return value == python.none || kind == entry || kind == plain[0] || kind == plain[1] || kind == plain[2] || kind == plain[3];
}

/// A function of Python, for `PyMethodDef` (`METH_FASTCALL | METH_KEYWORDS`), made with the type of `os.scandir`'s entries: it
/// calls its first value, a function in C, with the others. Whoever calls it tells of the looks that the interpreter makes
/// for that, or they are the watch's own. No code of Python runs meanwhile that could look for something else: where a value
/// is of a kind that can have some, nobody tells.
OUT void *watch_told_look(void *entry, void *const *given, ssize_t count, void *names) {
    unsigned before = announced;
    ssize_t all = count + (names ? of_python.size_of(names) : 0), plain = 1;
    while (plain < all && is_plain(given[plain], entry)) plain++;
    if (plain == all) announced = before | TOLD;
    void *answer = of_python.call(given[0], given + 1, (size_t)count - 1, names);
    announced = before;
    return answer;
}

/// Between watch_own_listing(1) and watch_own_listing(0), the calls of this thread are the watch's own, made inside one of
/// Python's audit hooks: what Python had announced before is kept aside for the call that it announced.
OUT void watch_own_listing(int on) {
    static __thread struct {
        uint64_t named[2];
        unsigned announced;
    } before __attribute__((tls_model("initial-exec")));
    if (on) before.announced = announced, before.named[0] = named[0], before.named[1] = named[1];
    else announced = before.announced, named[0] = before.named[0], named[1] = before.named[1];
}

/// What is installed for this process, from the next watch_begin on: the root of the project, and then each place where
/// something is installed, each with a slash and a null at its end. Below the root only a place below it counts. 0, or
/// errno.
OUT int watch_places(const char *all, uint64_t size) {
    if (!all || !size || all[size - 1] || size >= sizeof places) return EINVAL;
    memcpy(places, all, size), places[size] = 0;
    places_changed = 1;
    return 0;
}

/// Where the answers about programs and libraries are kept from one run to the next. 0, or errno.
OUT int watch_keep(const char *directory) {
    int before = errno;
    struct stat s;
    long got = directory ? K4(SYS_newfstatat, AT_FDCWD, directory, &s, 0) : -EINVAL;
    if (got < 0) return (int)-got;
    if (!S_ISDIR(s.st_mode)) return ENOTDIR;
    size_t size = strlen(directory);
    if (size + 32 >= sizeof keep_at) return ENAMETOOLONG;
    memcpy(keep_at, directory, size + 1);
    kept_count = 0, kept_stamp = 0;
    struct place *p = enter();
    read_kept(p);
    if (p) leave();
    errno = before;
    return 0;
}

// In the process of a stage our functions go into the tables of each library.

struct stand_in {
    const char *name;
    void *ours;
};

void *watch_dlsym(void *, const char *);
__asm__(".text\n"
        ".p2align 4\n"
        ".hidden watch_dlsym\n"
        ".type watch_dlsym, @function\n"
        "watch_dlsym:\n"
        "    endbr64\n"
        IF_NO_ROOM(STARTS)
        "    cmpq $-1, %rdi\n"
        "    je 1f\n"
        "    push %rdi\n"
        "    push %rsi\n"
        "    sub $8, %rsp\n"
        "    mov %rsi, %rdi\n"
        "    call stand_in_for\n"
        "    add $8, %rsp\n"
        "    pop %rsi\n"
        "    pop %rdi\n"
        "    test %rax, %rax\n"
        "    jz 1f\n"
        "    ret\n"
        "1:  jmp *dlsym@GOTPCREL(%rip)\n"
        "9:  mov dlsym@GOTPCREL(%rip), %r10\n"
        "    jmp pass_by\n"
        ".size watch_dlsym, .-watch_dlsym\n");

extern const char entry_dlopen[] __asm__("dlopen"), entry_dlmopen[] __asm__("dlmopen"), entry_syscall[] __asm__("syscall");
#define STAND(name) {#name, (void *)entry_##name}
static const struct stand_in stand_ins[] = {
    STAND(__fxstatat), STAND(__fxstatat64), STAND(__lxstat), STAND(__lxstat64), STAND(__open), STAND(__open64),
    STAND(__open64_2), STAND(__open_2), STAND(__openat64_2), STAND(__openat_2), STAND(__readlink_chk),
    STAND(__readlinkat_chk), STAND(__realpath_chk), STAND(__xstat), STAND(__xstat64), STAND(access),
    STAND(bindtextdomain), STAND(canonicalize_file_name), STAND(chdir), STAND(chmod), STAND(chown), STAND(close),
    STAND(creat), STAND(creat64), STAND(dlmopen), STAND(dlopen), {"dlsym", (void *)watch_dlsym}, STAND(dup2),
    STAND(eaccess), STAND(euidaccess),
    STAND(execl), STAND(execle), STAND(execlp), STAND(execv), STAND(execve), STAND(execveat), STAND(execvp),
    STAND(execvpe), STAND(faccessat), STAND(fchmodat), STAND(fchownat), STAND(fclose), STAND(fdopendir), STAND(fexecve),
    STAND(fopen), STAND(fopen64), STAND(freopen), STAND(freopen64), STAND(fstatat), STAND(fstatat64),
    STAND(ftok), STAND(fts64_read), STAND(fts_read), STAND(ftw), STAND(ftw64), STAND(futimesat), STAND(getdents64),
    STAND(getdirentries), STAND(getdirentries64), STAND(getenv), STAND(getxattr), STAND(glob), STAND(glob64),
    STAND(inotify_add_watch), STAND(lchown), STAND(lgetxattr), STAND(link), STAND(linkat), STAND(listxattr),
    STAND(llistxattr), STAND(localtime), STAND(localtime_r), STAND(lremovexattr), STAND(lsetxattr), STAND(lstat),
    STAND(lstat64), STAND(lutimes), STAND(mkdir), STAND(mkdirat), STAND(mkdtemp), STAND(mkfifo), STAND(mkfifoat),
    STAND(mknod), STAND(mknodat), STAND(mkostemp), STAND(mkostemp64), STAND(mkostemps), STAND(mkostemps64),
    STAND(mkstemp), STAND(mkstemp64), STAND(mkstemps), STAND(mkstemps64), STAND(mktemp), STAND(mktime),
    STAND(name_to_handle_at), STAND(nftw), STAND(nftw64), STAND(open), STAND(open64), STAND(openat), STAND(openat2),
    STAND(openat64), STAND(opendir), STAND(pathconf), STAND(pidfd_spawn), STAND(pidfd_spawnp), STAND(popen),
    STAND(posix_spawn), STAND(posix_spawn_file_actions_addopen), STAND(posix_spawnp), STAND(readlink),
    STAND(readlinkat), STAND(realpath), STAND(remove), STAND(removexattr),
    STAND(rename), STAND(renameat), STAND(renameat2), STAND(rmdir), STAND(scandir), STAND(scandir64),
    STAND(scandirat), STAND(scandirat64), STAND(secure_getenv), STAND(setlocale), STAND(setmntent), STAND(setxattr),
    STAND(sigaltstack),
    STAND(stat), STAND(stat64), STAND(statfs), STAND(statfs64), STAND(statvfs), STAND(statvfs64), STAND(statx),
    STAND(symlink), STAND(symlinkat), STAND(syscall), STAND(system), STAND(truncate), STAND(truncate64), STAND(tzset),
    STAND(unlink), STAND(unlinkat), STAND(utime), STAND(utimensat), STAND(utimes),
};
#define STAND_INS ((int)(sizeof stand_ins / sizeof *stand_ins))

static const struct stand_in *stand_in_named(const char *name) {
    if (name[0] == '_' ? name[1] != '_' : name[0] < 'a') return NULL;  // as most of Python's and of C++
    int low = 0, high = STAND_INS - 1;
    while (low <= high) {
        int middle = (low + high) / 2, order = strcmp(name, stand_ins[middle].name);
        if (!order) return &stand_ins[middle];
        if (order < 0) high = middle - 1;
        else low = middle + 1;
    }
    return NULL;
}

/// Whether this is a function of this library: else nobody hears who asked for it by its name.
OUT int watch_is_ours(const void *function) {
    for (int i = 0; i < STAND_INS; i++)
        if (stand_ins[i].ours == function) return 1;
    return 0;
}

// Whoever loaded a library by its name alone asks for its functions next.
__attribute__((used)) void *stand_in_for(const char *name) {
    if (atomic_load_explicit(&is_due, memory_order_relaxed)) look_at_libraries(IF_NEW);
    const struct stand_in *one = name ? stand_in_named(name) : NULL;
    return one && one->ours != (void *)watch_dlsym ? one->ours : NULL;
}

// Ours of the first version, for a library that asks for name@GLIBC_2.2.5.
static const struct {
    const char *name;
    void *ours;
} firsts[] = {
    {"glob", (void *)entry_old_glob}, {"glob64", (void *)entry_old_glob64}, {"nftw", (void *)entry_old_nftw}, {"nftw64", (void *)entry_old_nftw64},
    {"posix_spawn", (void *)entry_old_posix_spawn}, {"posix_spawnp", (void *)entry_old_posix_spawnp}, {"realpath", (void *)entry_old_realpath},
};

// The version that a library asks for of its symbol `index` (DT_VERSYM, DT_VERNEED), or NULL.
static const char *version_needed(uintptr_t strtab, uintptr_t versym, uintptr_t verneed, unsigned index) {
    unsigned wanted = versym ? ((const uint16_t *)versym)[index] & 0x7fff : 0;
    for (const ElfW(Verneed) *n = (const void *)verneed; wanted > 1 && n; n = n->vn_next ? (const void *)((const char *)n + n->vn_next) : NULL)
        for (const ElfW(Vernaux) *a = (const void *)((const char *)n + n->vn_aux); a;
             a = a->vna_next ? (const void *)((const char *)a + a->vna_next) : NULL)
            if (a->vna_other == wanted) return (const char *)strtab + a->vna_name;
    return NULL;
}

static void *ours_for(const struct stand_in *one, const char *version) {
    for (size_t i = 0; version && !strcmp(version, "GLIBC_2.2.5") && i < sizeof firsts / sizeof *firsts; i++)
        if (!strcmp(firsts[i].name, one->name)) return firsts[i].ours;
    return one->ours;
}

// A slot in a part that the loader made read-only after it filled it, or in one that may be written.
static int writable(const struct dl_phdr_info *info, uintptr_t offset, uintptr_t relro, uintptr_t relro_end) {
    uintptr_t slot = info->dlpi_addr + offset;
    if (slot >= relro && slot + sizeof(void *) <= relro_end) return 1;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type == PT_LOAD && offset >= h->p_vaddr && offset + sizeof(void *) <= h->p_vaddr + h->p_memsz)
            return (h->p_flags & PF_W) != 0;
    }
    return 0;
}

// Another thread can have the loader fill these tables now. What it has not come to is as in the file, where a slot holds
// nothing or an offset, and to that it adds the library's place later. Few hold that once they are filled: a function that
// no library gives, or one of a program at a fixed place, for a library larger than what is below that.
static int is_filled(const struct dl_phdr_info *info, uintptr_t slot) {
    uintptr_t held = *(uintptr_t *)slot, end = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type == PT_LOAD && h->p_vaddr + h->p_memsz > end) end = h->p_vaddr + h->p_memsz;
    }
    return !info->dlpi_addr || held >= end;
}

// The kernel writes there, unless the loader has closed the page (-EFAULT), which it does once all tables of a library are
// filled: whoever does that before it, or after it opened such a page, takes it from the loader.
static long put_if_open(uintptr_t slot, void *ours) {
    struct iovec local = {&ours, sizeof ours}, there = {(void *)slot, sizeof ours};
    return K6(SYS_process_vm_writev, K0(SYS_getpid), &local, 1, &there, 1, 0);
}

// The same without a write, from the kernel's list of what is mapped, asked once for a library.
static int is_closed(uintptr_t from, uintptr_t end, int *known) {
    if (*known >= 0) return *known;
    *known = 0;
    int fd = from < end ? (int)K4(SYS_openat, AT_FDCWD, "/proc/self/maps", O_RDONLY | O_CLOEXEC, 0) : -1;
    if (fd < 0) return 0;
    char text[4096];
    uintptr_t edge[2] = {0, 0};
    int part = 0;  // of a line: "from-end rw-p ..."
    for (long n; part < 9 && (n = K3(SYS_read, fd, text, sizeof text)) > 0;)
        for (long i = 0; i < n && part < 9; i++) {
            char c = text[i];
            if (c == '\n') part = 0, edge[0] = edge[1] = 0;
            else if (part < 2 && (c == '-' || c == ' ')) part++;
            else if (part < 2) edge[part] = edge[part] * 16 + (uintptr_t)(c <= '9' ? c - '0' : c - 'a' + 10);
            else if (part == 3 && from >= edge[0] && from < edge[1]) *known = c != 'w', part = 9;
            else if (part < 4) part++;
        }
    K1(SYS_close, fd);
    return *known;
}

// Whether a part of it could not be changed, or UNFILLED.
static int put_in_tables(const struct dl_phdr_info *info, struct library *library) {
    const ElfW(Dyn) *dynamic = NULL;
    uintptr_t relro = 0, relro_end = 0;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *h = &info->dlpi_phdr[i];
        if (h->p_type == PT_DYNAMIC) dynamic = (const void *)(info->dlpi_addr + h->p_vaddr);
        if (h->p_type == PT_GNU_RELRO) relro = info->dlpi_addr + h->p_vaddr, relro_end = relro + h->p_memsz;
    }
    if (!dynamic) return 0;
    uintptr_t strtab = 0, symtab = 0, jmprel = 0, rela = 0, versym = 0, verneed = 0;
    size_t pltrelsz = 0, relasz = 0, relative = 0;
    for (const ElfW(Dyn) *d = dynamic; d->d_tag != DT_NULL; d++) switch (d->d_tag) {
        case DT_STRTAB: strtab = table_address(info, d->d_un.d_ptr); break;
        case DT_SYMTAB: symtab = table_address(info, d->d_un.d_ptr); break;
        case DT_JMPREL: jmprel = table_address(info, d->d_un.d_ptr); break;
        case DT_PLTRELSZ: pltrelsz = d->d_un.d_val; break;
        case DT_RELA: rela = table_address(info, d->d_un.d_ptr); break;
        case DT_RELASZ: relasz = d->d_un.d_val; break;
        case DT_RELACOUNT: relative = d->d_un.d_val; break;  // so many at its start name no symbol
        case DT_VERSYM: versym = table_address(info, d->d_un.d_ptr); break;
        case DT_VERNEED: verneed = table_address(info, d->d_un.d_ptr); break;
        }
    if (!strtab || !symtab) return 0;
    long page = 4096;
    uintptr_t opened = 0, closes = relro & -page, closes_end = relro_end & -page;
    int is_deaf = 0, is_unfilled = 0, closed = -1;
    const struct {
        uintptr_t table;
        size_t size, skip;
    } parts[2] = {{jmprel, pltrelsz, 0}, {rela, relasz, relative}};
    for (int part = 0; part < 2; part++) {
        if (!parts[part].table) continue;
        const ElfW(Rela) *r = (const void *)parts[part].table, *end = (const void *)(parts[part].table + parts[part].size);
        for (r += parts[part].skip; r < end; r++) {
            unsigned type = ELF64_R_TYPE(r->r_info), symbol = ELF64_R_SYM(r->r_info);
            if (!symbol) continue;
            const ElfW(Sym) *s = (const ElfW(Sym) *)symtab + symbol;
            if (s->st_shndx != SHN_UNDEF) continue;
            const struct stand_in *one = stand_in_named((const char *)strtab + s->st_name);
            if (!one) continue;
            if ((type != R_X86_64_JUMP_SLOT && type != R_X86_64_GLOB_DAT && type != R_X86_64_64) || r->r_addend) {
                is_deaf = 1;  // it gets there in another way than by the address in one place
                continue;
            }
            uintptr_t slot = info->dlpi_addr + r->r_offset;
            void *ours = ours_for(one, version_needed(strtab, versym, verneed, symbol));
            if (*(void **)slot != ours && !writable(info, r->r_offset, relro, relro_end)) {
                is_deaf = 1;
                continue;
            }
            library->slot = slot, library->ours = ours;
            if (*(void **)slot == ours) continue;
            if (!is_filled(info, slot) && !is_closed(closes, closes_end, &closed)) {
                is_unfilled = 1;
                continue;
            }
            if (slot >= closes && slot < closes_end && (slot & -page) != opened) {
                long put = closed > 0 ? -EFAULT : put_if_open(slot, ours);
                if (put == sizeof ours) continue;
                if (put != -EFAULT && !is_closed(closes, closes_end, &closed)) {  // the kernel lets nobody ask this way
                    is_unfilled = 1;
                    continue;
                }
                if (opened) K3(SYS_mprotect, opened, page, PROT_READ);
                long got = K3(SYS_mprotect, slot & -page, page, PROT_READ | PROT_WRITE);
                if (got < 0) {
                    opened = 0, library->slot = 0, is_deaf = 1;
                    continue;
                }
                opened = slot & -page;
            }
            *(void **)slot = ours;
        }
    }
    if (opened) K3(SYS_mprotect, opened, page, PROT_READ);
    return is_unfilled ? UNFILLED : is_deaf;
}
