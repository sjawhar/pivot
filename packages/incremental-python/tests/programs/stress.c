// stress <case> <directory> [<count>]: what a program may do to a library that it does not know of.
//   threads      <count> threads open <count> files each, at once
//   fork         four threads open files while the main thread forks <count> times; each child opens one file
//   close-all    closes every descriptor, then opens <count> files, and writes <count> into <directory>/close-all.out
//   errno        prints errno after calls that leave it as it was or set it
//   signal       opens files while a handler of a signal that comes often opens one too
//   bad-pointers prints errno after calls with a pointer that can't be read, each of which fails with EFAULT
//   fifo         starts a named pipe in <directory>, which fails with EACCES
//   small-stack  starts <directory>/absent with 5000 variables from a thread of 16 KiB of stack
//   signal-stack opens a file in a handler that runs on a signal stack of 12 KiB and uses 8 KiB of it
//   preload      sets LD_PRELOAD to <directory>/a.so, then to <directory>/b.so, and has system() print it each time
//   locks        for <directory>/locked.sh and <directory>/locked-elf: holds a write lock on it, starts it, and prints
//                whether a child is then refused the lock
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/openat2.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
static const char *dir;
static int count;
static atomic_int go, stop;

static void open_one(const char *what, long a, long b) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s-%ld-%ld", dir, what, a, b);
    int fd = open(path, O_RDONLY);
    if (fd >= 0) close(fd);
}

static void *many(void *number) {
    while (!atomic_load(&go)) {}
    for (int j = 0; j < count; j++) open_one("thread", (long)number, j);
    return NULL;
}

static void *busy(void *number) {
    for (long j = 0; !atomic_load(&stop); j++) open_one("busy", (long)number, j);
    return NULL;
}

static atomic_int signals;
static void handler(int number) {
    (void)number;
    int before = errno;
    open_one("signal", atomic_fetch_add(&signals, 1), 0);
    errno = before;
}

static char **many_variables;
static void *start_absent(void *unused) {
    (void)unused;
    char path[256], *argv[] = {"absent", NULL};
    snprintf(path, sizeof path, "%s/absent", dir);
    execve(path, argv, many_variables);
    printf("%d\n", errno);
    return NULL;
}

static volatile int used = 8192;
static char deep_path[4096];
static void deep_handler(int number) {
    (void)number;
    volatile char room[8192];
    for (int i = 0; i < used; i++) room[i] = (char)i;
    int fd = open(deep_path, O_RDONLY);
    if (fd >= 0) close(fd);
    if (room[used - 1] == 1) write(1, "", 0);
}

int main(int n, char **a) {
    if (n < 3) return 2;
    const char *what = a[1];
    dir = a[2];
    count = n > 3 ? atoi(a[3]) : 100;
    if (!strcmp(what, "threads")) {
        pthread_t t[count];
        for (long i = 0; i < count; i++) pthread_create(&t[i], NULL, many, (void *)i);
        atomic_store(&go, 1);
        for (int i = 0; i < count; i++) pthread_join(t[i], NULL);
    } else if (!strcmp(what, "fork")) {
        pthread_t t[4];
        for (long i = 0; i < 4; i++) pthread_create(&t[i], NULL, busy, (void *)i);
        for (int i = 0; i < count; i++) {
            pid_t child = fork();
            if (child == 0) {
                open_one("child", i, 0);
                _exit(0);
            }
            int status;
            if (child < 0 || waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status)) return 1;
        }
        atomic_store(&stop, 1);
        for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    } else if (!strcmp(what, "close-all")) {
        syscall(SYS_close_range, 0, ~0u, 0);
        for (int i = 0; i < count; i++) open_one("after-close", i, 0);
        char path[4096];
        snprintf(path, sizeof path, "%s/close-all.out", dir);
        int out = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out < 0) return 3;
        dprintf(out, "%d\n", count);
        return 0;
    } else if (!strcmp(what, "errno")) {
        char path[4096];
        struct stat s;
        errno = 1234;
        getenv("WATCH_TEST_VARIABLE");
        printf("getenv %d\n", errno);
        snprintf(path, sizeof path, "%s/there", dir);
        close(open(path, O_RDONLY));
        printf("open %d\n", errno);
        snprintf(path, sizeof path, "%s/absent", dir);
        stat(path, &s);
        printf("stat %d\n", errno);
        snprintf(path, sizeof path, "%s/there", dir);
        errno = 1234;
        readlink(path, path, sizeof path);
        printf("readlink %d\n", errno);
        errno = 1234;
        stat(dir, &s);
        printf("stat-found %d\n", errno);
        errno = 1234;
        snprintf(path, sizeof path, "%s/made", dir);
        mkdir(path, 0755);
        printf("mkdir %d\n", errno);
        mkdir(path, 0755);
        printf("mkdir-again %d\n", errno);
    } else if (!strcmp(what, "signal")) {
        struct sigaction act = {.sa_handler = handler};
        sigaction(SIGALRM, &act, NULL);
        struct itimerval every = {{0, 200}, {0, 200}};
        setitimer(ITIMER_REAL, &every, NULL);
        for (int i = 0; i < count; i++) open_one("main", i, 0);
        struct itimerval none = {{0, 0}, {0, 0}};
        setitimer(ITIMER_REAL, &none, NULL);
        printf("%d\n", atomic_load(&signals));
    } else if (!strcmp(what, "bad-pointers")) {
        volatile uintptr_t one = 1;
        char *bad = (char *)one, *argv[] = {"true", NULL}, *bad_string[] = {bad, NULL};
        pid_t child;
        errno = 0, open(bad, O_RDONLY), printf("open %d\n", errno);
        errno = 0, fopen(bad, "r"), printf("fopen %d\n", errno);
        errno = 0, syscall(SYS_openat2, AT_FDCWD, dir, bad, sizeof(struct open_how)), printf("openat2 %d\n", errno);
        errno = 0, execve(bad, argv, environ), printf("execve-path %d\n", errno);
        errno = 0, execveat(AT_FDCWD, bad, argv, environ, 0), printf("execveat-path %d\n", errno);
        errno = 0, execve("/bin/true", argv, (char **)bad), printf("execve-variables %d\n", errno);
        errno = 0, execve("/bin/true", argv, bad_string), printf("execve-variable %d\n", errno);
        printf("posix_spawn-variables %d\n", posix_spawn(&child, "/bin/true", NULL, NULL, argv, (char **)bad));
    } else if (!strcmp(what, "fifo")) {
        char path[4096], *argv[] = {"fifo", NULL};
        snprintf(path, sizeof path, "%s/fifo", dir);
        if (mkfifo(path, 0755)) return 3;
        execve(path, argv, environ);
        printf("%d\n", errno);
    } else if (!strcmp(what, "small-stack")) {
        many_variables = calloc(5001, sizeof *many_variables);
        for (int i = 0; i < 5000; i++) many_variables[i] = "X=x";
        pthread_attr_t small;
        pthread_attr_init(&small);
        pthread_attr_setstacksize(&small, 16384);
        pthread_t t;
        if (pthread_create(&t, &small, start_absent, NULL)) return 3;
        pthread_join(t, NULL);
    } else if (!strcmp(what, "signal-stack")) {
        size_t size = 12288;
        snprintf(deep_path, sizeof deep_path, "%s/on-signal-stack", dir);
        close(open(deep_path, O_RDONLY));
        char *at = mmap(NULL, size + 8192, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (at == MAP_FAILED || mprotect(at + 4096, size, PROT_READ | PROT_WRITE)) return 3;
        stack_t own = {.ss_sp = at + 4096, .ss_size = size};
        struct sigaction act = {.sa_handler = deep_handler, .sa_flags = SA_ONSTACK};
        if (sigaltstack(&own, NULL) || sigaction(SIGUSR1, &act, NULL)) return 3;
        raise(SIGUSR1);
        puts("handled");
    } else if (!strcmp(what, "preload")) {
        char value[4096];
        for (const char *name = "a"; *name; name = *name == 'a' ? "b" : "") {
            snprintf(value, sizeof value, "%s/%s.so", dir, name);
            setenv("LD_PRELOAD", value, 1);
            fflush(stdout);
            if (system("printenv LD_PRELOAD")) return 3;
        }
    } else if (!strcmp(what, "locks")) {
        static const char *const names[] = {"locked.sh", "locked-elf"};
        for (int i = 0; i < 2; i++) {
            const char *name = names[i];
            char path[4096], *argv[] = {"locked", NULL};
            snprintf(path, sizeof path, "%s/%s", dir, name);
            int fd = open(path, O_RDWR);
            struct flock lock = {.l_type = F_WRLCK, .l_whence = SEEK_SET};
            if (fd < 0 || fcntl(fd, F_SETLK, &lock)) return 3;
            pid_t child;
            int answer = posix_spawn(&child, path, NULL, NULL, argv, environ), status;
            if (!answer) waitpid(child, &status, 0);
            if (!(child = fork())) _exit(fcntl(fd, F_SETLK, &lock) == 0);
            if (waitpid(child, &status, 0) != child || !WIFEXITED(status)) return 3;
            printf("%s %d %s\n", name, answer, WEXITSTATUS(status) ? "got" : "refused");
            close(fd);
        }
    } else return 2;
    return 0;
}
