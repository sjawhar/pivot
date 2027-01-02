// cancels <fifo>: a thread waits in `open` of a fifo that nobody writes and is cancelled there; what it put up for its end runs.
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

static int is_clean;
static void cleans(void *nothing) { (void)nothing, is_clean = 1; }

static void *waits(void *path) {
    pthread_cleanup_push(cleans, NULL);
    open(path, O_RDONLY);
    pthread_cleanup_pop(0);
    return NULL;
}

int main(int n, char **a) {
    pthread_t thread;
    void *gave;
    if (n != 2 || pthread_create(&thread, NULL, waits, a[1])) return 2;
    usleep(200000);
    if (pthread_cancel(thread) || pthread_join(thread, &gave)) return 3;
    puts(is_clean && gave == PTHREAD_CANCELED ? "clean" : "not clean");
    return 0;
}
