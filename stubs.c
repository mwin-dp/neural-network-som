/* Minimal stubs to allow building on systems without BGI graphics or other utilities.
 * Replace these with real implementations when available.
 */

#include <stdlib.h>
#include <time.h>

#include "utils.h"

/* BGI-like graphics stubs used by graphnet.c */
void initgraph(int *driver, int *mode, char *path)
{
    (void)driver; (void)mode; (void)path; /* no-op */
}

int graphresult(void)
{
    return 0; /* success */
}

void closegraph(void)
{
    /* no-op */
}

void clearviewport(void)
{
    /* no-op */
}

/* Utility stubs used by kohonen.c */
int kbreq(void)
{
    return 0; /* no key pressed */
}

void displaynet(void)
{
    /* minimal placeholder: no-op or simple progress indicator */
}

void randomize(void)
{
    srand((unsigned)time(NULL));
}
