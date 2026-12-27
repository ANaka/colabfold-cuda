#include <stdio.h>
#include "fixture.h"

static int original, replacement;

int dispatch(Entry key, int x) {
    if (key == old_registration) { ++original; return x + 100; }
    if (key == new_registration) { ++replacement; return x + 200; }
    return -1;
}

int main(void) {
    if (old_registration != old_entry || new_registration != new_entry ||
        old_registration == new_registration) return 10;
    if (old_registration(1) != 101 || original != 1 || replacement != 0) return 11;
    if (new_registration(2) != 202 || original != 1 || replacement != 1) return 12;

    int y = launch(3);
    printf("launch(3)=%d original=%d replacement=%d\n", y, original, replacement);
    if (y == 103 && original == 2 && replacement == 1) return 13;
    if (y != 203 || original != 1 || replacement != 2) return 14;
    return 0;
}
