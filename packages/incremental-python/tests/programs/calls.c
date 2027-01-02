// calls <function> <path> [<second path>]: calls that one function of the C library with the path, as a C program would.
// With `new` as the second path, a function that opens makes the file.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fts.h>
#include <ftw.h>
#include <glob.h>
#include <linux/openat2.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

extern int __open_2(const char *, int), __open64_2(const char *, int), __openat_2(int, const char *, int),
    __openat64_2(int, const char *, int), __open(const char *, int, ...), __open64(const char *, int, ...);
extern char *__realpath_chk(const char *, char *, size_t);
extern char **environ;
// The names that stat had before glibc 2.33, as a program that was built then asks for them.
__asm__(".symver old_xstat, __xstat@GLIBC_2.2.5");
__asm__(".symver old_xstat64, __xstat64@GLIBC_2.2.5");
__asm__(".symver old_lxstat, __lxstat@GLIBC_2.2.5");
__asm__(".symver old_lxstat64, __lxstat64@GLIBC_2.2.5");
__asm__(".symver old_fxstatat, __fxstatat@GLIBC_2.4");
__asm__(".symver old_fxstatat64, __fxstatat64@GLIBC_2.4");
extern int old_xstat(int, const char *, struct stat *), old_xstat64(int, const char *, struct stat64 *),
    old_lxstat(int, const char *, struct stat *), old_lxstat64(int, const char *, struct stat64 *),
    old_fxstatat(int, int, const char *, struct stat *, int), old_fxstatat64(int, int, const char *, struct stat64 *, int);
// Functions that have two versions in the C library, as a program that was built before the second asks for the first.
__asm__(".symver old_realpath, realpath@GLIBC_2.2.5");
__asm__(".symver old_posix_spawn, posix_spawn@GLIBC_2.2.5");
__asm__(".symver old_posix_spawnp, posix_spawnp@GLIBC_2.2.5");
__asm__(".symver old_glob, glob@GLIBC_2.2.5");
__asm__(".symver old_glob64, glob64@GLIBC_2.2.5");
__asm__(".symver old_nftw, nftw@GLIBC_2.2.5");
__asm__(".symver old_nftw64, nftw64@GLIBC_2.2.5");
extern char *old_realpath(const char *, char *);
// The C library has it since 2.43. Before that a program asks the kernel.
extern int openat2(int, const char *, const struct open_how *, size_t) __attribute__((weak));
extern int old_posix_spawn(pid_t *, const char *, const posix_spawn_file_actions_t *, const posix_spawnattr_t *,
                           char *const[], char *const[]),
    old_posix_spawnp(pid_t *, const char *, const posix_spawn_file_actions_t *, const posix_spawnattr_t *, char *const[],
                     char *const[]);
extern int old_glob(const char *, int, int (*)(const char *, int), glob_t *),
    old_glob64(const char *, int, int (*)(const char *, int), glob64_t *);
extern int old_nftw(const char *, int (*)(const char *, const struct stat *, int, struct FTW *), int, int),
    old_nftw64(const char *, int (*)(const char *, const struct stat64 *, int, struct FTW *), int, int);

static int all(const struct dirent *d) { return d != NULL; }
static int all64(const struct dirent64 *d) { return d != NULL; }
static int each(const char *p, const struct stat *s, int flag) { return (void)p, (void)s, (void)flag, 0; }
static int each_n(const char *p, const struct stat *s, int flag, struct FTW *f) { return (void)p, (void)s, (void)flag, (void)f, 0; }
static int each64(const char *p, const struct stat64 *s, int flag) { return (void)p, (void)s, (void)flag, 0; }
static int each_n64(const char *p, const struct stat64 *s, int flag, struct FTW *f) {
    return (void)p, (void)s, (void)flag, (void)f, 0;
}

// Starts the program by posix_spawn or posix_spawnp (`search`), or by its first version, with `actions`: what it answers,
// as errno.
static long spawned(int first, int search, const char *path, posix_spawn_file_actions_t *actions) {
    char *argv[] = {(char *)path, NULL};
    pid_t child;
    __typeof__(&posix_spawn) way = search ? (first ? old_posix_spawnp : posix_spawnp) : first ? old_posix_spawn : posix_spawn;
    int status, answer = way(&child, path, actions, NULL, argv, environ);
    if (!answer) waitpid(child, &status, 0);
    return answer ? (errno = answer, -1) : 0;
}

static long opened2(int dir, const char *p, int flags, int mode) {
    struct open_how how = {.flags = flags, .mode = mode};
    return openat2 ? openat2(dir, p, &how, sizeof how) : syscall(SYS_openat2, dir, p, &how, sizeof how);
}

// Opens the directory and reads its entries by getdents64, by the function or by syscall().
static long entries(const char *p, int by_syscall) {
    char b[4096];
    int fd = open(p, O_RDONLY | O_DIRECTORY);
    return by_syscall ? syscall(SYS_getdents64, fd, b, sizeof b) : getdents64(fd, b, sizeof b);
}

static long walked(const char *p) {
    char *paths[] = {(char *)p, NULL};
    FTS *f = fts_open(paths, FTS_PHYSICAL, NULL);
    while (f && fts_read(f)) {}
    return f ? fts_close(f) : -1;
}

static long walked64(const char *p) {
    char *paths[] = {(char *)p, NULL};
    FTS64 *f = fts64_open(paths, FTS_PHYSICAL, NULL);
    while (f && fts64_read(f)) {}
    return f ? fts64_close(f) : -1;
}

// Writes four letters into the file, and lets go of it by `how`.
static long written(const char *how, const char *p) {
    FILE *f = fopen(p, "w");
    if (!f || fputs("text", f) < 0) return -1;
    if (!strcmp(how, "fclose")) return fclose(f);
    fflush(f);
    return !strcmp(how, "close") ? close(fileno(f)) : dup2(0, fileno(f)) < 0 ? -1 : 0;
}

int main(int count, char **a) {
    if (count < 3) return 2;
    const char *how = a[1], *p = a[2], *q = count > 3 ? a[3] : "";
    struct stat s;
    struct stat64 s64;
    struct statx x;
    struct dirent **list;
    struct dirent64 **list64;
    char b[4096];
    int here = open(".", O_RDONLY | O_DIRECTORY);
    long r = 0;
    int is_new = !strcmp(q, "new"), flags = is_new ? O_WRONLY | O_CREAT : O_RDONLY;
    const char *mode = is_new ? "w" : "r";
#define IS(name) !strcmp(how, name)
    if (IS("open")) r = open(p, flags, 0644);
    else if (IS("open-write")) r = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    else if (IS("open-both")) r = open(p, O_RDWR | O_CREAT, 0644);
    else if (IS("open-append")) r = open(p, O_WRONLY | O_APPEND | O_CREAT, 0644);
    else if (IS("open-new")) r = open(p, O_WRONLY | O_CREAT | O_EXCL, 0644);
    else if (IS("open-directory")) r = open(p, O_RDONLY | O_DIRECTORY);
    else if (IS("fopen-append")) r = fopen(p, "a+") ? 0 : -1;
    else if (IS("fopen-a")) r = fopen(p, "a") ? 0 : -1;
    else if (IS("close") || IS("dup2") || IS("fclose")) r = written(how, p);
    else if (IS("open64")) r = open64(p, flags, 0644);
    else if (IS("openat")) r = openat(here, p, flags, 0644);
    else if (IS("openat64")) r = openat64(here, p, flags, 0644);
    else if (IS("openat2")) r = opened2(here, p, flags, is_new ? 0644 : 0);
    else if (IS("creat")) r = creat(p, 0644);
    else if (IS("creat64")) r = creat64(p, 0644);
    else if (IS("__open_2")) r = __open_2(p, O_RDONLY);
    else if (IS("__open64_2")) r = __open64_2(p, O_RDONLY);
    else if (IS("__openat_2")) r = __openat_2(here, p, O_RDONLY);
    else if (IS("__openat64_2")) r = __openat64_2(here, p, O_RDONLY);
    else if (IS("__open")) r = __open(p, flags, 0644);
    else if (IS("__open64")) r = __open64(p, flags, 0644);
    else if (IS("fopen")) r = fopen(p, mode) ? 0 : -1;
    else if (IS("fopen64")) r = fopen64(p, mode) ? 0 : -1;
    else if (IS("freopen")) r = freopen(p, mode, stdin) ? 0 : -1;
    else if (IS("freopen64")) r = freopen64(p, mode, stdin) ? 0 : -1;
    else if (IS("opendir")) r = opendir(p) ? 0 : -1;
    else if (IS("fdopendir")) r = fdopendir(open(p, O_RDONLY | O_DIRECTORY)) ? 0 : -1;
    else if (IS("scandir")) r = scandir(p, &list, all, alphasort);
    else if (IS("scandir64")) r = scandir64(p, &list64, all64, alphasort64);
    else if (IS("scandirat")) r = scandirat(here, p, &list, all, alphasort);
    else if (IS("glob") || IS("old_glob")) {
        glob_t g = {0};
        snprintf(b, sizeof b, "%s/*", p);
        r = (IS("glob") ? glob : old_glob)(b, 0, NULL, &g) ? -1 : 0;
    } else if (IS("glob64") || IS("old_glob64")) {
        glob64_t g = {0};
        snprintf(b, sizeof b, "%s/*", p);
        r = (IS("glob64") ? glob64 : old_glob64)(b, 0, NULL, &g) ? -1 : 0;
    } else if (IS("ftw")) r = ftw(p, each, 4);
    else if (IS("ftw64")) r = ftw64(p, each64, 4);
    else if (IS("nftw")) r = nftw(p, each_n, 4, FTW_CHDIR);
    else if (IS("nftw64")) r = nftw64(p, each_n64, 4, FTW_CHDIR);
    else if (IS("old_nftw")) r = old_nftw(p, each_n, 4, FTW_CHDIR);
    else if (IS("old_nftw64")) r = old_nftw64(p, each_n64, 4, FTW_CHDIR);
    else if (IS("fts_read")) r = walked(p);
    else if (IS("fts64_read")) r = walked64(p);
    else if (IS("getdents64")) r = entries(p, 0);
    else if (IS("stat")) r = stat(p, &s);
    else if (IS("stat64")) r = stat64(p, &s64);
    else if (IS("lstat")) r = lstat(p, &s);
    else if (IS("lstat64")) r = lstat64(p, &s64);
    else if (IS("fstatat")) r = fstatat(here, p, &s, 0);
    else if (IS("fstatat64")) r = fstatat64(here, p, &s64, 0);
    else if (IS("statx")) r = statx(here, p, 0, STATX_BASIC_STATS, &x);
    else if (IS("__xstat")) r = old_xstat(1, p, &s);
    else if (IS("__xstat64")) r = old_xstat64(1, p, &s64);
    else if (IS("__lxstat")) r = old_lxstat(1, p, &s);
    else if (IS("__lxstat64")) r = old_lxstat64(1, p, &s64);
    else if (IS("__fxstatat")) r = old_fxstatat(1, here, p, &s, 0);
    else if (IS("__fxstatat64")) r = old_fxstatat64(1, here, p, &s64, 0);
    else if (IS("access")) r = access(p, R_OK);
    else if (IS("faccessat")) r = faccessat(here, p, R_OK, 0);
    else if (IS("euidaccess")) r = euidaccess(p, R_OK);
    else if (IS("eaccess")) r = eaccess(p, R_OK);
    else if (IS("readlink")) r = readlink(p, b, sizeof b);
    else if (IS("readlinkat")) r = readlinkat(here, p, b, sizeof b);
    else if (IS("realpath")) r = realpath(p, b) ? 0 : -1;
    else if (IS("__realpath_chk")) r = __realpath_chk(p, b, sizeof b) ? 0 : -1;
    else if (IS("old_realpath")) r = old_realpath(p, NULL) ? 0 : -1;
    else if (IS("old_realpath-buffer")) r = old_realpath(p, b) ? 0 : -1;
    else if (IS("canonicalize_file_name")) r = canonicalize_file_name(p) ? 0 : -1;
    else if (IS("mkdir")) r = mkdir(p, 0755);
    else if (IS("mkdirat")) r = mkdirat(here, p, 0755);
    else if (IS("rename")) r = rename(p, q);
    else if (IS("renameat")) r = renameat(here, p, here, q);
    else if (IS("renameat2")) r = renameat2(here, p, here, q, 0);
    else if (IS("renameat2-exchange")) r = renameat2(here, p, here, q, RENAME_EXCHANGE);
    else if (IS("unlink")) r = unlink(p);
    else if (IS("unlinkat")) r = unlinkat(here, p, 0);
    else if (IS("rmdir")) r = rmdir(p);
    else if (IS("remove")) r = remove(p);
    else if (IS("made-again")) {
        r = close(open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644)) || unlink(p) || close(open(p, O_WRONLY | O_CREAT, 0644))
            || unlink(p) || mkdir(p, 0755) || rmdir(p) || mkdir(p, 0755) ? -1 : 0;
    }
    else if (IS("link")) r = link(p, q);
    else if (IS("linkat")) r = linkat(here, p, here, q, 0);
    else if (IS("symlink")) r = symlink(p, q);
    else if (IS("symlinkat")) r = symlinkat(p, here, q);
    else if (IS("getenv")) r = getenv(p) ? 0 : -1;
    else if (IS("secure_getenv")) r = secure_getenv(p) ? 0 : -1;
    else if (IS("chdir")) r = open(q, O_RDONLY) < 0 || chdir(p) || open(q, O_RDONLY) < 0 ? -1 : 0;
    else if (IS("fchdir")) r = open(q, O_RDONLY) < 0 || fchdir(open(p, O_RDONLY | O_DIRECTORY)) || open(q, O_RDONLY) < 0 ? -1 : 0;
    else if (IS("cwd-renamed")) r = chdir(p) || close(open("file.txt", O_RDONLY)) || rename(p, q) ? -1 : open("file.txt", O_RDONLY);
    else if (IS("cwd-removed")) r = chdir(p) || rmdir(p) ? -2 : open("file.txt", O_RDONLY);
    else if (IS("posix_spawn") || IS("old_posix_spawn")) r = spawned(IS("old_posix_spawn"), 0, p, NULL);
    else if (IS("posix_spawnp") || IS("old_posix_spawnp")) r = spawned(IS("old_posix_spawnp"), 1, p, NULL);
    else if (IS("posix_spawn_file_actions_addopen")) {
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addopen(&actions, 0, p, flags, 0644);
        r = spawned(0, 0, "/bin/true", &actions);
    }
    else if (IS("syscall-open")) r = syscall(SYS_open, p, flags, 0644);
    else if (IS("syscall-openat")) r = syscall(SYS_openat, here, p, flags, 0644);
    else if (IS("syscall-openat2")) r = syscall(SYS_openat2, here, p, &(struct open_how){.flags = flags, .mode = is_new ? 0644 : 0}, sizeof(struct open_how));
    else if (IS("syscall-creat")) r = syscall(SYS_creat, p, 0644);
    else if (IS("syscall-stat")) r = syscall(SYS_stat, p, &s);
    else if (IS("syscall-newfstatat")) r = syscall(SYS_newfstatat, here, p, &s, 0);
    else if (IS("syscall-readlink")) r = syscall(SYS_readlink, p, b, sizeof b);
    else if (IS("syscall-mkdir")) r = syscall(SYS_mkdir, p, 0755);
    else if (IS("syscall-rename")) r = syscall(SYS_rename, p, q);
    else if (IS("syscall-renameat")) r = syscall(SYS_renameat, here, p, here, q);
    else if (IS("syscall-renameat2")) r = syscall(SYS_renameat2, here, p, here, q, 0);
    else if (IS("syscall-unlink")) r = syscall(SYS_unlink, p);
    else if (IS("syscall-unlinkat")) r = syscall(SYS_unlinkat, here, p, 0);
    else if (IS("syscall-rmdir")) r = syscall(SYS_rmdir, p);
    else if (IS("syscall-link")) r = syscall(SYS_link, p, q);
    else if (IS("syscall-linkat")) r = syscall(SYS_linkat, here, p, here, q, 0);
    else if (IS("syscall-symlinkat")) r = syscall(SYS_symlinkat, p, here, q);
    else if (IS("syscall-getdents64")) r = entries(p, 1);
    else if (IS("syscall-getpid")) r = syscall(SYS_getpid) == getpid() ? 0 : -1;
    else return 2;
    printf("%ld %d\n", r < 0 ? -1L : 0L, r < 0 ? errno : 0);
    return 0;
}
