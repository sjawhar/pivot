// A library of a user's LD_PRELOAD whose dlsym opens a file before it asks the C library's.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

void *dlsym(void *handle, const char *name) {
    int fd = open("resolver-input", O_RDONLY);
    if (fd >= 0) close(fd);
    void *(*theirs)(void *, const char *) = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    return theirs(handle, name);
}
