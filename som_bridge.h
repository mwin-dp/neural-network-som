/* som_bridge.h
 * Bridge to expose kohonen symbols expected by the SDL visualizer
 * This file pairs with som_bridge.c and is intended to be linked
 * alongside a compiled `kohonen.c` (see build notes).
 */

#ifndef SOM_BRIDGE_H
#define SOM_BRIDGE_H



/* Bridge API
 * - call `som_bridge_sync()` each frame to copy runtime values from the
 *   Kohonen implementation into the bridge's internal state (cheap, optional).
 * - call `som_bridge_get_nlterations()` to obtain the current iterations
 *   count for display. This avoids exporting a global symbol that might
 *   collide with demo-mode locals in the visualizer.
 */
void som_bridge_sync(void);
int som_bridge_get_nlterations(void);


/* When using shared-memory producer, netshow will set the iterations value
 * from the shm header using this setter so the bridge accessor reports it.
 */
void som_bridge_set_nlterations(int v);




#endif /* SOM_BRIDGE_H */
