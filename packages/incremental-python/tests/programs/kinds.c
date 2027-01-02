// Programs of the kinds that the library can't hear, built from this one file:
//   -DOWN_CALL       kinds cat <path>: opens by an instruction syscall of its own, past the C library
//   -DOLD_CALL       the same by the old call open
//   -DTOLD_CALL      the same by a function that makes each call whose number it is given
//   -static          kinds cat <path> | kinds run <program> [<word>...]: without the C library beside it
//   -fsanitize=address  kinds cat <path>: a program whose sanitizer's library has to come before any other
//   -DLIBRARY        a library whose machine code opens by its own instruction (own_open)
//   -DPLAIN_LIBRARY  a library whose own_open opens by the C library
//   -DUSES_LIBRARY   kinds linked <path> | kinds loaded <library> <path>: calls own_open of that library
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

extern char **environ;

#if defined(OWN_CALL) || defined(LIBRARY)
long own_open(const char *path) {
    long answer;
    __asm__ volatile("syscall" : "=a"(answer) : "a"(257L), "D"((long)AT_FDCWD), "S"(path), "d"((long)O_RDONLY) : "rcx", "r11", "memory");
    return answer;
}
#endif

#ifdef OLD_CALL
long own_open(const char *path) {
    long answer;
    __asm__ volatile("syscall" : "=a"(answer) : "a"(2L), "D"(path), "S"((long)O_RDONLY), "d"(0L) : "rcx", "r11", "memory");
    return answer;
}
#endif

#ifdef TOLD_CALL
__attribute__((noinline)) static long call(long number, long a, long b, long c) {
    long answer;
    __asm__ volatile("syscall" : "=a"(answer) : "a"(number), "D"(a), "S"(b), "d"(c) : "rcx", "r11", "memory");
    return answer;
}
long own_open(const char *path) {
    volatile long number = 2;  // so that the compiler doesn't put it into the function
    return call(number, (long)path, O_RDONLY, 0);
}
#endif

#ifdef PLAIN_LIBRARY
long own_open(const char *path) { return open(path, O_RDONLY); }
#endif

#if !defined(LIBRARY) && !defined(PLAIN_LIBRARY)
#ifdef USES_LIBRARY
long own_open(const char *path);
#endif
static int show(long fd) {
    char b[4096];
    long n = fd < 0 ? -1 : read((int)fd, b, sizeof b);
    return n < 0 || write(1, b, n) != n;
}

int main(int count, char **a) {
    if (count < 3) return 2;
#if defined(OWN_CALL) || defined(OLD_CALL) || defined(TOLD_CALL)
    if (!strcmp(a[1], "cat")) return show(own_open(a[2]));
#elif defined(USES_LIBRARY)
    if (!strcmp(a[1], "linked")) return show(own_open(a[2]));
    if (!strcmp(a[1], "loaded") && count > 3) {
        void *library = dlopen(a[2], RTLD_NOW);
        long (*opener)(const char *) = library ? (long (*)(const char *))dlsym(library, "own_open") : NULL;
        return opener ? show(opener(a[3])) : 3;
    }
#else
    if (!strcmp(a[1], "cat")) return show(open(a[2], O_RDONLY));
    if (!strcmp(a[1], "run")) return execve(a[2], a + 2, environ), 127;
#endif
    return 2;
}
#endif
