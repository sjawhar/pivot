// start [-e] [-p <LD_PRELOAD>] <function> <program> [<word>...]: starts the program by that function of the C library, as a
// C program would. -e hands it no variables at all, -p sets LD_PRELOAD in those that it hands. Waits for the program.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
// The C library has them since 2.39.
extern int pidfd_spawn(int *restrict, const char *restrict, const posix_spawn_file_actions_t *, const posix_spawnattr_t *restrict,
                       char *const[restrict], char *const[restrict]) __attribute__((weak));
extern int pidfd_spawnp(int *restrict, const char *restrict, const posix_spawn_file_actions_t *, const posix_spawnattr_t *restrict,
                        char *const[restrict], char *const[restrict]) __attribute__((weak));

int main(int count, char **a) {
    char **env = environ, *none[] = {NULL}, *preload[] = {NULL, NULL};
    int at = 1;
    for (; at < count && a[at][0] == '-'; at++)
        if (!strcmp(a[at], "-e")) env = none;
        else if (!strcmp(a[at], "-p") && at + 1 < count) {
            static char line[4096];
            snprintf(line, sizeof line, "LD_PRELOAD=%s", a[++at]);
            preload[0] = line;
            env = preload;
        }
    if (count - at < 2) return 2;
    const char *how = a[at], *program = a[at + 1];
    char **argv = a + at + 1;
    pid_t child = 0;
    int answer = 0;
#define IS(name) !strcmp(how, name)
    if (IS("execve")) execve(program, argv, env);
    else if (IS("execv")) execv(program, argv);
    else if (IS("execvp")) execvp(program, argv);
    else if (IS("execvpe")) execvpe(program, argv, env);
    else if (IS("execl")) execl(program, program, argv[1], argv[1] ? argv[2] : NULL, (char *)NULL);
    else if (IS("execlp")) execlp(program, program, argv[1], argv[1] ? argv[2] : NULL, (char *)NULL);
    else if (IS("execle")) execle(program, program, argv[1], argv[1] ? argv[2] : NULL, (char *)NULL, env);
    else if (IS("fexecve")) fexecve(open(program, O_RDONLY | O_CLOEXEC), argv, env);
    else if (IS("execveat")) execveat(open("bin", O_RDONLY | O_DIRECTORY), program, argv, env, 0);
    else if (IS("syscall-execve")) syscall(SYS_execve, program, argv, env);
    else if (IS("syscall-execveat")) syscall(SYS_execveat, AT_FDCWD, program, argv, env, 0);
    else if (IS("posix_spawn")) answer = posix_spawn(&child, program, NULL, NULL, argv, env);
    else if (IS("posix_spawnp")) answer = posix_spawnp(&child, program, NULL, NULL, argv, env);
    else if (IS("pidfd_spawn") || IS("pidfd_spawnp")) {
        int fd;  // below, 3 is P_PIDFD, which older headers do not name
        siginfo_t end = {0};
        answer = (IS("pidfd_spawn") ? pidfd_spawn : pidfd_spawnp)(&fd, program, NULL, NULL, argv, env);
        if (!answer) return waitid((idtype_t)3, fd, &end, WEXITED) ? 1 : end.si_status;
    } else if (IS("vfork")) {
        child = vfork();
        if (child == 0) {
            execve(program, argv, env);
            _exit(127);
        }
    } else if (IS("system")) {
        int status = system(program);
        return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    } else if (IS("popen")) {
        FILE *out = popen(program, "r");
        char b[4096];
        size_t n;
        while (out && (n = fread(b, 1, sizeof b, out)) > 0) fwrite(b, 1, n, stdout);
        int status = out ? pclose(out) : -1;
        return status >= 0 && WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    } else return 2;
    if (answer || child <= 0) {
        fprintf(stderr, "start: %s: %s\n", how, strerror(answer ? answer : errno));
        return 127;
    }
    int status;
    waitpid(child, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
