#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Fixed-size byte shuffle. Decoding reproduces the input, including odd tails. */
int main(int argc, char **argv) {
    const size_t block_size = 16 * 1024 * 1024;
    if (argc != 2 || (strcmp(argv[1], "encode") && strcmp(argv[1], "decode"))) {
        fprintf(stderr, "Usage: %s encode|decode\n", argv[0]);
        return 2;
    }
    int encode = strcmp(argv[1], "encode") == 0;
    unsigned char *source = malloc(block_size), *target = malloc(block_size);
    if (!source || !target) return 1;
    size_t size;
    while ((size = fread(source, 1, block_size, stdin)) != 0) {
        size_t words = size / 2;
        if (encode) {
            for (size_t i = 0; i < words; ++i) {
                target[i] = source[2 * i];
                target[words + i] = source[2 * i + 1];
            }
        } else {
            for (size_t i = 0; i < words; ++i) {
                target[2 * i] = source[i];
                target[2 * i + 1] = source[words + i];
            }
        }
        if (size % 2) target[size - 1] = source[size - 1];
        if (fwrite(target, 1, size, stdout) != size) return 1;
    }
    free(source);
    free(target);
    return ferror(stdin) || fflush(stdout) ? 1 : 0;
}
