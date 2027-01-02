// errors FUNCTION [NUMBER]: calls that function for asked1 to asked133 in the directory where it is, or for the one of that
// number, and says each error that it got.
// With -DLIBRARY the library that gives each of these calls the error of its number: asked24 has too many open files.
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef LIBRARY
static int error_of(const char *path) {
    const char *name = path && strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
    return name && !strncmp(name, "asked", 5) ? atoi(name + 5) : 0;
}
#define FAILS(type, name, failed, parameters, arguments, path) \
    type gives_##name parameters __asm__(#name); \
    type gives_##name parameters { \
        int error = error_of(path); \
        if (error) return errno = error, failed; \
        type (*real) parameters = (type (*) parameters)dlsym(RTLD_NEXT, #name); \
        return real arguments; \
    }
FAILS(int, open, -1, (const char *p, int flags, mode_t mode), (p, flags, mode), p)
FAILS(int, openat, -1, (int at, const char *p, int flags, mode_t mode), (at, p, flags, mode), p)
FAILS(FILE *, fopen, NULL, (const char *p, const char *mode), (p, mode), p)
FAILS(DIR *, opendir, NULL, (const char *p), (p), p)
FAILS(int, stat, -1, (const char *p, struct stat *s), (p, s), p)
FAILS(int, lstat, -1, (const char *p, struct stat *s), (p, s), p)
FAILS(int, access, -1, (const char *p, int mode), (p, mode), p)
FAILS(ssize_t, readlink, -1, (const char *p, char *to, size_t size), (p, to, size), p)
FAILS(int, mkdir, -1, (const char *p, mode_t mode), (p, mode), p)
FAILS(int, unlink, -1, (const char *p), (p), p)
FAILS(int, rename, -1, (const char *p, const char *to), (p, to), p)
FAILS(int, truncate, -1, (const char *p, off_t size), (p, size), p)
#else
static int fails(const char *function, const char *path) {
    struct stat s;
    char b[8];
#define CALL(name, failed, ...) if (!strcmp(function, name)) return (__VA_ARGS__) == failed
    CALL("open to read", -1, open(path, O_RDONLY));
    CALL("open to write", -1, open(path, O_WRONLY | O_CREAT, 0600));
    CALL("open to change", -1, open(path, O_RDWR));
    CALL("openat", -1, openat(AT_FDCWD, path, O_RDONLY));
    CALL("fopen", NULL, fopen(path, "r"));
    CALL("opendir", NULL, opendir(path));
    CALL("stat", -1, stat(path, &s));
    CALL("lstat", -1, lstat(path, &s));
    CALL("access", -1, access(path, F_OK));
    CALL("readlink", -1, readlink(path, b, sizeof b));
    CALL("mkdir", -1, mkdir(path, 0700));
    CALL("unlink", -1, unlink(path));
    CALL("rename", -1, rename(path, "new"));
    CALL("truncate", -1, truncate(path, 0));
    exit(2);
}

int main(int count, char **a) {
    int only = count > 2 ? atoi(a[2]) : 0;
    for (int n = only ? only : 1; count > 1 && n <= (only ? only : 133); n++) {
        char path[16];
        snprintf(path, sizeof path, "asked%d", n);
        errno = 0;
        if (!fails(a[1], path)) return 1;
        printf("%d ", errno);
    }
    return 0;
}
#endif
