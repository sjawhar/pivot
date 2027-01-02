// room <call> <path>: how much room a handler has to leave on a signal stack of its own for that call. Each try is a process:
// it leaves so many bytes, makes the call and ends. From much room down to none, the last room at which each try was well.
// The tries lie 64 bytes apart, and 8 where the watch library changes what it does (`edges`).
//
// room given-up <path>: opens the path with little room left on a stack that was the handlers' own and is so no longer.
// room untold <path>: a handler does so in a thread that got its stack by the kernel's call itself.
// room asks <path>: and in one whose handler asks for its stack, where it has none for that time (SS_AUTODISARM).
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <ftw.h>
#include <glob.h>
#include <mntent.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

extern char **environ;
static const char *path;
static char *argv_of[3], copy[4096];
static struct stat s;
static struct statvfs v;
static struct dirent **entries;
static glob_t found;
static time_t when;
static int held[2], any;
static int walk(const char *p, const struct stat *t, int kind, struct FTW *f) { return (void)p, (void)t, (void)kind, (void)f, 0; }

#define CALLS(CALL) \
    CALL(nothing, (void)0) \
    CALL(open, any = open(path, O_RDONLY)) \
    CALL(open_to_make, any = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600)) \
    CALL(openat, any = openat(AT_FDCWD, path, O_RDONLY | O_NOFOLLOW)) \
    CALL(creat, any = creat(path, 0600)) \
    CALL(syscall, any = (int)syscall(SYS_openat, AT_FDCWD, path, O_RDONLY)) \
    CALL(close, any = close(held[0])) \
    CALL(dup2, any = dup2(held[0], held[1])) \
    CALL(stat, any = stat(path, &s)) \
    CALL(lstat, any = lstat(path, &s)) \
    CALL(access, any = access(path, R_OK)) \
    CALL(readlink, any = (int)readlink(path, copy, sizeof copy)) \
    CALL(mkdir, any = mkdir(path, 0700)) \
    CALL(rename, any = rename(path, copy)) \
    CALL(link, any = link(path, copy)) \
    CALL(symlink, any = symlink("x", path)) \
    CALL(unlink, any = unlink(path)) \
    CALL(rmdir, any = rmdir(path)) \
    CALL(truncate, any = truncate(path, 0)) \
    CALL(chdir, any = chdir(path)) \
    CALL(chmod, any = chmod(path, 0700)) \
    CALL(mknod, any = mknod(path, S_IFIFO | 0600, 0)) \
    CALL(utimensat, any = utimensat(AT_FDCWD, path, NULL, 0)) \
    CALL(statvfs, any = statvfs(path, &v)) \
    CALL(mkstemp, any = mkstemp(copy)) \
    CALL(getenv, any = !getenv("HOME")) \
    CALL(sigaltstack, any = sigaltstack(NULL, NULL)) \
    CALL(execve, any = execve(path, argv_of, environ)) \
    CALL(execl, any = execl(path, path, (char *)NULL)) \
    CALL(execvp, any = execvp(path, argv_of)) \
    CALL(posix_spawn, any = posix_spawn(&any, path, NULL, NULL, argv_of, environ)) \
    CALL(fopen, any = !fopen(path, "r")) \
    CALL(opendir, any = !opendir(path)) \
    CALL(scandir, any = scandir(path, &entries, NULL, alphasort)) \
    CALL(realpath, any = !realpath(path, copy)) \
    CALL(glob, any = glob(path, 0, NULL, &found)) \
    CALL(nftw, any = nftw(path, walk, 4, 0)) \
    CALL(system, any = system("exit 0")) \
    CALL(popen, any = !popen("exit 0", "r")) \
    CALL(localtime, any = !localtime(&when)) \
    CALL(setmntent, any = !setmntent(path, "r")) \
    CALL(dlsym, any = !dlsym(RTLD_DEFAULT, "open")) \
    CALL(dlopen, any = !dlopen(path, RTLD_NOW))

enum { MOST = 20480, UNUSABLE = 4096, SIZE = 1 << 17 };
static const long edges[] = {2048, 4096, 16384};
static char *stack;
static long left;
static int asks;
static void (*call)(void);

#define HANDLES(name, does) static void name##_(void) { does; }
CALLS(HANDLES)
static const struct {
    const char *name;
    void (*does)(void);
} calls[] = {
#define NAMED(name, does) {#name, name##_},
    CALLS(NAMED)
};

static void handler(int number) {
    (void)number;
    stack_t now;
    if (asks && sigaltstack(NULL, &now)) _exit(9);
    long used = (char *)__builtin_frame_address(0) - stack - left;
    if (used < 0) _exit(9);
    volatile char *room = __builtin_alloca((size_t)used);
    *room = 1;
    call();
    _exit(0);
}

static void *opens_it(void *nothing) {
    (void)nothing;
    left = 1900;
    volatile char *room = __builtin_alloca((size_t)((char *)__builtin_frame_address(0) - stack - left));
    *room = 1;
    any = open(path, O_RDONLY);
    return NULL;
}

// The main thread's handlers had that stack; then it goes on there itself, as a coroutine does.
static int gave_up(void) {
    const stack_t own = {.ss_sp = stack, .ss_size = SIZE}, none = {.ss_flags = SS_DISABLE};
    ucontext_t here, there;
    if (sigaltstack(&own, NULL) || sigaltstack(&none, NULL) || getcontext(&there)) return 3;
    there.uc_stack.ss_sp = stack, there.uc_stack.ss_size = SIZE, there.uc_link = &here;
    makecontext(&there, (void (*)(void))opens_it, 0);
    if (swapcontext(&here, &there)) return 3;
    puts("well");
    return 0;
}

static void *has_its_own(void *nothing) {
    const stack_t own = {.ss_sp = stack, .ss_size = SIZE, .ss_flags = asks ? (int)(1U << 31) : 0};
    long failed = SYS_sigaltstack;
    if (asks) failed = sigaltstack(&own, NULL);
    else __asm__ volatile("syscall" : "+a"(failed) : "D"(&own), "S"(0) : "rcx", "r11", "memory");
    if (!failed) raise(SIGUSR1);
    return nothing;
}

int main(int n, char **a) {
    if (n < 3) return 2;
    path = argv_of[0] = a[2];
    for (size_t i = 0; i < sizeof calls / sizeof *calls; i++)
        if (!strcmp(calls[i].name, a[1])) call = calls[i].does;
    asks = !strcmp(a[1], "asks");
    const int is_in_thread = asks || !strcmp(a[1], "untold");
    if (is_in_thread) call = open_, left = 900;
    if (!call && strcmp(a[1], "given-up")) return 2;
    snprintf(copy, sizeof copy, "%s.XXXXXX", path);
    if (pipe(held)) return 3;
    stack = mmap(NULL, SIZE + UNUSABLE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack == MAP_FAILED || mprotect(stack + UNUSABLE, SIZE, PROT_READ | PROT_WRITE)) return 3;
    stack += UNUSABLE;
    if (!call) return gave_up();
    const stack_t own = {.ss_sp = stack, .ss_size = SIZE};
    const struct sigaction act = {.sa_handler = handler, .sa_flags = SA_ONSTACK};
    if (is_in_thread) {
        pthread_t thread;
        return sigaction(SIGUSR1, &act, NULL) || pthread_create(&thread, NULL, has_its_own, NULL) || pthread_join(thread, NULL) || 3;
    }
    if (sigaltstack(&own, NULL) || sigaction(SIGUSR1, &act, NULL)) return 3;
    long well = -1;
    for (left = MOST; left >= 0;) {
        pid_t child = fork();
        if (!child) raise(SIGUSR1), _exit(8);
        int status = 1;
        if (child < 0 || waitpid(child, &status, 0) != child) return 3;
        if (status) break;
        well = left;
        int step = 64;
        for (size_t i = 0; i < sizeof edges / sizeof *edges; i++)
            if (left - edges[i] < 128 && left - edges[i] > -128) step = 8;
        left -= step;
    }
    printf("%ld\n", well);
    return 0;
}
