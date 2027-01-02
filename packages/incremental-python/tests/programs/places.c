// One call of the C library that takes a path, by its name. What it says is all that its caller learns.
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <fts.h>
#include <ftw.h>
#include <glob.h>
#include <limits.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/inotify.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

static char out[1 << 16];
static size_t used;

static void say(const char *what) {
    size_t size = strlen(what);
    if (used + size + 2 < sizeof out) {
        memcpy(out + used, what, size);
        used += size;
        out[used++] = ' ';
        out[used] = 0;
    }
}

static const char *word(long done) {
    static char text[40];
    if (done >= 0) return "ok";
    snprintf(text, sizeof text, "error %d", errno);
    return text;
}

static const char *kind(const struct stat *at) {
    static char text[60];
    snprintf(text, sizeof text, "%o", at->st_mode & S_IFMT);
    return text;
}

static void read_all(int file) {
    char text[200];
    say(word(file));
    if (file < 0) return;
    ssize_t size = read(file, text, sizeof text - 1);
    if (size < 0) say(word(-1));
    else {
        text[size] = 0;
        say(text);
    }
    close(file);
}

static void read_stream(FILE *file) {
    char text[200];
    if (!file) {
        say(word(-1));
        return;
    }
    size_t size = fread(text, 1, sizeof text - 1, file);
    text[size] = 0;
    say(ferror(file) ? word(-1) : text);
    fclose(file);
}

static void write_stream(FILE *file) {
    if (!file) {
        say(word(-1));
        return;
    }
    fputs("new", file);
    say(word(fclose(file)));
}

static int compare(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static void list(DIR *at) {
    char *names[64];
    int count = 0;
    if (!at) {
        say(word(-1));
        return;
    }
    for (struct dirent *one; (one = readdir(at)) && count < 64;) names[count++] = strdup(one->d_name);
    closedir(at);
    qsort(names, count, sizeof *names, compare);
    for (int i = 0; i < count; i++) {
        say(names[i]);
        free(names[i]);
    }
}

static int walked(const char *path, const struct stat *at, int type, struct FTW *where) {
    (void)at;
    (void)where;
    char text[300];
    snprintf(text, sizeof text, "%s:%d", path, type);
    say(text);
    return 0;
}

static int by_name(const FTSENT **a, const FTSENT **b) { return strcmp((*a)->fts_name, (*b)->fts_name); }

static void start(const char *path, int how) {
    extern char **environ;
    char *words[] = {(char *)path, 0};
    pid_t child;
    int status = 0;
    fflush(0);
    if (how == 2) {
        int failed = posix_spawn(&child, path, 0, 0, words, environ);
        if (failed) {
            errno = failed;
            say(word(-1));
            return;
        }
    } else if (!(child = fork())) {
        if (how == 0) execv(path, words);
        else execvp(path, words);
        _exit(errno == ENOENT ? 101 : 100 + errno % 50);
    }
    waitpid(child, &status, 0);
    char text[40];
    snprintf(text, sizeof text, "status %x", status);
    say(text);
}

const char *answer(const char *name, const char *path) {
    used = 0;
    out[0] = 0;
    struct stat at;
    struct statx more;
    char text[PATH_MAX];
    char whole[PATH_MAX + 20];
    char here[PATH_MAX];
#define IS(what) if (!strcmp(name, what))
#define SAYS(what, call) IS(what) { say(word(call)); return out; }
#define LOOKS(what, call) IS(what) { int done = call; say(done ? word(-1) : kind(&at)); return out; }
#define READS(what, call) IS(what) { read_all(call); return out; }
#define OPENS(what, call) IS(what) { int file = call; say(word(file)); if (file >= 0) close(file); return out; }
    SAYS("access F_OK", access(path, F_OK))
    SAYS("access R_OK", access(path, R_OK))
    SAYS("access W_OK", access(path, W_OK))
    SAYS("access X_OK", access(path, X_OK))
    SAYS("faccessat F_OK", faccessat(AT_FDCWD, path, F_OK, 0))
    SAYS("faccessat X_OK, effective", faccessat(AT_FDCWD, path, X_OK, AT_EACCESS))
    SAYS("faccessat F_OK, not through", faccessat(AT_FDCWD, path, F_OK, AT_SYMLINK_NOFOLLOW))
    SAYS("euidaccess R_OK", euidaccess(path, R_OK))
    LOOKS("stat", stat(path, &at))
    LOOKS("lstat", lstat(path, &at))
    LOOKS("lstat, slash", (snprintf(whole, sizeof whole, "%s/", path), lstat(whole, &at)))
    LOOKS("fstatat", fstatat(AT_FDCWD, path, &at, 0))
    LOOKS("fstatat, not through", fstatat(AT_FDCWD, path, &at, AT_SYMLINK_NOFOLLOW))
    IS("statx") {
        int done = statx(AT_FDCWD, path, 0, STATX_BASIC_STATS, &more);
        at.st_mode = more.stx_mode, at.st_size = more.stx_size;
        say(done ? word(-1) : kind(&at));
        return out;
    }
    IS("statx, not through") {
        int done = statx(AT_FDCWD, path, AT_SYMLINK_NOFOLLOW, STATX_BASIC_STATS, &more);
        at.st_mode = more.stx_mode, at.st_size = more.stx_size;
        say(done ? word(-1) : kind(&at));
        return out;
    }
    IS("readlink") {
        ssize_t size = readlink(path, text, sizeof text - 1);
        if (size >= 0) text[size] = 0;
        say(size < 0 ? word(-1) : text);
        return out;
    }
    IS("readlink, slash") {
        snprintf(whole, sizeof whole, "%s/.", path);
        ssize_t size = readlink(whole, text, sizeof text - 1);
        if (size >= 0) text[size] = 0;
        say(size < 0 ? word(-1) : text);
        return out;
    }
    IS("readlinkat") {
        ssize_t size = readlinkat(AT_FDCWD, path, text, sizeof text - 1);
        if (size >= 0) text[size] = 0;
        say(size < 0 ? word(-1) : text);
        return out;
    }
    IS("realpath") { say(realpath(path, text) ? text : word(-1)); return out; }
    IS("realpath_chk") {
        extern char *__realpath_chk(const char *, char *, size_t);
        say(__realpath_chk(path, text, sizeof text) ? text : word(-1));
        return out;
    }
    IS("canonicalize") {
        char *made = canonicalize_file_name(path);
        say(made ? made : word(-1));
        free(made);
        return out;
    }
    IS("opendir") { list(opendir(path)); return out; }
    IS("scandir") {
        struct dirent **names;
        int count = scandir(path, &names, 0, alphasort);
        if (count < 0) say(word(-1));
        for (int i = 0; i < count; i++) say(names[i]->d_name);
        return out;
    }
    IS("fts") {
        char *paths[] = {(char *)path, 0};
        FTS *walk = fts_open(paths, FTS_LOGICAL | FTS_NOCHDIR, by_name);
        for (FTSENT *one; walk && (one = fts_read(walk));) {
            snprintf(whole, sizeof whole, "%s:%d", one->fts_path, one->fts_info);
            say(whole);
        }
        if (walk) fts_close(walk);
        return out;
    }
    IS("nftw") { say(word(nftw(path, walked, 8, 0))); return out; }
    IS("glob") {
        glob_t found;
        snprintf(whole, sizeof whole, "%s/*", path);
        int done = glob(whole, 0, 0, &found);
        snprintf(text, sizeof text, "glob %d", done);
        say(text);
        if (!done)
            for (size_t i = 0; i < found.gl_pathc; i++) say(found.gl_pathv[i]);
        return out;
    }
    READS("open O_RDONLY", open(path, O_RDONLY))
    READS("open64 O_RDONLY", open64(path, O_RDONLY))
    READS("openat O_RDONLY", openat(AT_FDCWD, path, O_RDONLY))
    READS("open O_NOFOLLOW", open(path, O_RDONLY | O_NOFOLLOW))
    READS("open O_NOFOLLOW, slash", (snprintf(whole, sizeof whole, "%s/", path), open(whole, O_RDONLY | O_NOFOLLOW)))
    OPENS("open O_DIRECTORY", open(path, O_RDONLY | O_DIRECTORY))
    OPENS("open O_PATH", open(path, O_PATH))
    OPENS("open O_PATH, not through", open(path, O_PATH | O_NOFOLLOW))
    READS("syscall openat", syscall(SYS_openat, AT_FDCWD, path, O_RDONLY))
    IS("fopen r") { read_stream(fopen(path, "r")); return out; }
    IS("fopen64 r") { read_stream(fopen64(path, "r")); return out; }
    IS("freopen r") { read_stream(freopen(path, "r", fopen("/dev/null", "r"))); return out; }
    IS("chdir") {
        if (!getcwd(here, sizeof here)) return "no place";
        say(word(chdir(path)));
        if (chdir(here)) say("lost");
        return out;
    }
    IS("execv") { start(path, 0); return out; }
    IS("execvp") { start(path, 1); return out; }
    IS("posix_spawn") { start(path, 2); return out; }
    IS("system") {
        snprintf(whole, sizeof whole, "./%s 2>/dev/null", path);
        snprintf(text, sizeof text, "status %x", system(whole));
        say(text);
        return out;
    }
    IS("popen") {
        snprintf(whole, sizeof whole, "cat %s 2>&1", path);
        FILE *from = popen(whole, "r");
        size_t size = fread(text, 1, sizeof text - 1, from);
        text[size] = 0;
        say(text);
        snprintf(text, sizeof text, "status %x", pclose(from));
        say(text);
        return out;
    }
    IS("mmap") {
        int file = open(path, O_RDONLY);
        say(word(file));
        if (file < 0) return out;
        char *there = mmap(0, 10, PROT_READ, MAP_PRIVATE, file, 0);
        struct stat size;
        if (there != MAP_FAILED && !fstat(file, &size) && size.st_size >= 10) {
            memcpy(text, there, 10);
            text[10] = 0;
            say(text);
        }
        close(file);
        return out;
    }
    IS("inotify_add_watch") {
        int hears = inotify_init();
        say(word(inotify_add_watch(hears, path, IN_ATTRIB)));
        close(hears);
        return out;
    }
    IS("ftok") { say(ftok(path, 1) == -1 ? word(-1) : "ok"); return out; }
    IS("dlopen") {
        snprintf(whole, sizeof whole, "./%s", path);
        void *one = dlopen(whole, RTLD_NOW);
        say(one ? "ok" : dlerror());
        return out;
    }
    IS("pathconf") { errno = 0; long most = pathconf(path, _PC_NAME_MAX); say(most < 0 ? word(-1) : "ok"); return out; }
    IS("getxattr") { ssize_t size = getxattr(path, "user.note", text, sizeof text); say(word(size)); return out; }
    OPENS("open O_WRONLY", open(path, O_WRONLY))
    READS("open O_RDWR", open(path, O_RDWR))
    OPENS("open O_CREAT", open(path, O_WRONLY | O_CREAT, 0644))
    READS("open O_RDONLY O_CREAT", open(path, O_RDONLY | O_CREAT, 0644))
    OPENS("open O_TRUNC", open(path, O_WRONLY | O_TRUNC))
    OPENS("open O_CREAT O_EXCL", open(path, O_WRONLY | O_CREAT | O_EXCL, 0644))
    OPENS("creat", creat(path, 0644))
    IS("fopen w") { write_stream(fopen(path, "w")); return out; }
    IS("fopen a") { write_stream(fopen(path, "a")); return out; }
    IS("fopen r+") { write_stream(fopen(path, "r+")); return out; }
    IS("fopen w+") { write_stream(fopen(path, "w+")); return out; }
    IS("fopen a+") { read_stream(fopen(path, "a+")); return out; }
    SAYS("mkdir", mkdir(path, 0755))
    SAYS("rmdir", rmdir(path))
    SAYS("unlink", unlink(path))
    SAYS("remove", remove(path))
    SAYS("rename of it", rename(path, "r/new"))
    SAYS("rename there", rename("r/o", path))
    SAYS("link of it", link(path, "r/new"))
    SAYS("link there", link("r/o", path))
    SAYS("symlink there", symlink("o", path))
    SAYS("truncate", truncate(path, 1))
    SAYS("chmod", chmod(path, 0700))
    SAYS("utimensat", utimensat(AT_FDCWD, path, 0, 0))
    SAYS("chown", chown(path, getuid(), getgid()))
    SAYS("mknod", mknod(path, S_IFREG | 0644, 0))
    SAYS("mkfifo", mkfifo(path, 0644))
    return "no such call";
}

int main(int count, char **words) {
    if (count != 3) return 2;
    fputs(answer(words[1], words[2]), stdout);
    return 0;
}
