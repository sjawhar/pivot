# A program of 32 bits that ends at once: as --32, ld -m elf_i386.
.globl _start
_start:
    mov $1, %eax
    xor %ebx, %ebx
    int $0x80
