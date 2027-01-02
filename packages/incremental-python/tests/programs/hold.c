// hold NAME OTHER... -- PROGRAM...: runs PROGRAM, and stops it at the end of its first call that opens NAME or gives
// something that name, where that worked: the kernel is through with the call, and the program does not know it yet. Then
// runs OTHER to its end, and lets PROGRAM go on. 99 where there was no such call.
#define _GNU_SOURCE
#include <signal.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

static int is_text(pid_t of, unsigned long at, const char *text) {
    char there[256] = "";
    size_t size = strlen(text) + 1;
    struct iovec here = {there, size}, its = {(void *)at, size};
    return process_vm_readv(of, &here, 1, &its, 1, 0) == (ssize_t)size && !strcmp(there, text);
}

static unsigned long name_of(const struct user_regs_struct *r) {
    switch (r->orig_rax) {
    case SYS_open: return r->rdi;
    case SYS_openat: case SYS_rename: return r->rsi;
    case SYS_renameat: case SYS_renameat2: return r->r10;
    default: return 0;
    }
}

int main(int argc, char **argv) {
    char **other = argv + 2, **program = other;
    if (argc < 5) return 64;
    while (strcmp(*program, "--")) program++;
    *program++ = NULL;
    pid_t child = fork();
    if (!child) {
        ptrace(PTRACE_TRACEME, 0, 0, 0);
        execvp(*program, program);
        _exit(127);
    }
    int said, is_inside = 0, is_held = 0, sign = 0;
    waitpid(child, &said, 0);
    ptrace(PTRACE_SETOPTIONS, child, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_EXITKILL);
    for (;; sign = 0) {
        ptrace(PTRACE_SYSCALL, child, 0, sign);
        if (waitpid(child, &said, 0) < 0 || WIFEXITED(said) || WIFSIGNALED(said)) break;
        if (WSTOPSIG(said) != (SIGTRAP | 0x80)) {
            sign = WSTOPSIG(said) == SIGTRAP ? 0 : WSTOPSIG(said);
            continue;
        }
        is_inside = !is_inside;
        struct user_regs_struct r;
        if (is_inside || is_held || ptrace(PTRACE_GETREGS, child, 0, &r) || (long)r.rax < 0) continue;
        unsigned long name = name_of(&r);
        if (!name || !is_text(child, name, argv[1])) continue;
        is_held = 1;
        pid_t one = fork();
        if (!one) {
            execvp(*other, other);
            _exit(127);
        }
        waitpid(one, NULL, 0);
    }
    return is_held ? WEXITSTATUS(said) : 99;
}
