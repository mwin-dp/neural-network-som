/* som_bridge.c
 * Simple bridge to provide symbols expected by `netshow` when linking
 * against the Kohonen implementation in `kohonen.c`.
 *
 * Build note: `kohonen.c` contains a `main()`; to link it together with
 * the visualizer (which also has `main`) compile `kohonen.c` with a
 * preprocessor rename so its `main` becomes `kohonen_main`:
 *
 *   clang -O2 -Wall -Dmain=kohonen_main kohonen.c som_bridge.c netshow_sdl.c \
 *       -o netshow_sdl `sdl2-config --cflags --libs` -lSDL2_ttf
 *
 * This avoids duplicate `main` symbols and allows the visualizer to
 * reference the Kohonen variables (out0/out2/Weights/etc) directly.
 */

#include "som_bridge.h"

/* Internal bridge state — does not depend on kohonen symbols. */
static int bridge_nlterations = 0;

/* som_bridge_sync: placeholder for when an in-process kohonen implementation
 * is linked. For the shared-memory consumer, we do not access trainer
 * globals; the visualizer sets iterations from the shm header via
 * som_bridge_set_nlterations().
 */
void som_bridge_sync(void)
{
    /* no-op when kohonen isn't linked in */
}

int som_bridge_get_nlterations(void)
{
    return bridge_nlterations;
}

void som_bridge_set_nlterations(int v)
{
    bridge_nlterations = v;
}
