// mark_places: whether the look at machine code (watch.c) finds each mark wherever it stands, and none that is cut off. The
// code ends where the memory of this process does, so a look behind its end is a crash. Prints how many places it tried.
#include "../../watch/watch.c"

static const struct code {
    const char *what;
    unsigned char bytes[24];
    size_t size;
    int is_mark, is_librarys;  // in a program, and in a library
} codes[] = {
    {"openat", {0xb8, SYS_openat & 0xff, SYS_openat >> 8, 0, 0, 0x0f, 0x05}, 7, 1, 1},
    {"the old open", {0xb8, SYS_open, 0, 0, 0, 0x0f, 0x05}, 7, 1, 1},
    {"mov %rdi,%rax", {0x48, 0x89, 0xf8, 0x0f, 0x05}, 5, 1, 0},
    {"mov %edi,%eax", {0x89, 0xf8, 0x0f, 0x05}, 4, 1, 0},
    {"from memory, then the arguments",
     {0x48, 0x8b, 0x45, 0xe8, 0x48, 0x8b, 0x7d, 0xe0, 0x4c, 0x8b, 0x44, 0x24, 0x08, 0x0f, 0x05}, 15, 1, 0},
    {"the old stat", {0xb8, SYS_stat, 0, 0, 0, 0x0f, 0x05}, 7, 0, 0},
    {"open, then another number", {0xb8, SYS_open, 0, 0, 0, 0xb8, SYS_close, 0, 0, 0, 0x0f, 0x05}, 12, 0, 0},
    {"mov %rdi,%rax, then a number", {0x48, 0x89, 0xf8, 0xb8, SYS_close, 0, 0, 0, 0x0f, 0x05}, 10, 0, 0},
    {"open, a jump between", {0xb8, SYS_open, 0, 0, 0, 0xeb, 0x00, 0x0f, 0x05}, 9, 0, 0},
    {"open by a long mov, then xor", {0x48, 0xc7, 0xc0, SYS_open, 0, 0, 0, 0x31, 0xf6, 0x0f, 0x05}, 11, 1, 1},
    {"stat, its path saved from rax", {0x49, 0x89, 0xc0, 0xb8, SYS_stat, 0, 0, 0, 0x4c, 0x89, 0xc7, 0x0f, 0x05}, 13, 0, 0},
    {"mov %rsi,%rdi", {0x48, 0x89, 0xf7, 0x0f, 0x05}, 5, 0, 0},
};

int main(void) {
    unsigned char *room = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (room == MAP_FAILED || mprotect(room + 4096, 4096, PROT_NONE)) return 2;
    int tried = 0;
    for (const struct code *one = codes; one < codes + sizeof codes / sizeof *codes; one++) {
        for (size_t size = one->size; size <= 80; size++)
            for (size_t at = 0; at + one->size <= size; at++, tried++) {
                unsigned char *code = room + 4096 - size;
                memset(code, 0x0f, size);  // half of the instruction at each place, and at the end
                memcpy(code + at, one->bytes, one->size);
                if (has_mark(code, size, 1) != one->is_mark || has_mark(code, size, 0) != one->is_librarys)
                    return printf("%s: %s at %zu of %zu\n", one->what, one->is_mark ? "not found" : "found", at, size), 1;
                code[at + one->size - 2] = 0x90;
                if (has_mark(code, size, 1)) return printf("%s: found without its instruction: at %zu of %zu\n", one->what, at, size), 1;
            }
        for (size_t size = 0; size < one->size; size++)
            if (has_mark(memcpy(room + 4096 - size, one->bytes, size), size, 1)) return printf("%s: found in %zu bytes\n", one->what, size), 1;
    }
    printf("%d\n", tried);
    return 0;
}
