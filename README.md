Kohonen SOM Visualizer (netshow_sdl) — Shared-memory demo
=====================================================

This repository contains an SDL2-based visualizer (`netshow_sdl`) and a small
POSIX shared-memory demo trainer (`som_shm_trainer`) so you can run the trainer
and visualizer as separate processes on the same machine.

Quick build (macOS / clang) — C (preferred)
------------------------------------------
Below are explicit, simple commands to build the C-only trainer and visualizer
that ship with this demo. These commands assume SDL2 and SDL2_ttf are installed
and `sdl2-config` is on your `PATH` (homebrew on macOS: `brew install sdl2 sdl2_ttf`).

Run these commands from the repository root:

```bash
# Build demo trainer (C-only)
clang -std=c11 -O2 -Wall som_shm_trainer.c som_shm_producer.c -o som_shm_trainer

# Build C-only visualizer (netshow.c + shared-memory consumer & bridge)
clang -std=c11 -O2 -Wall netshow.c som_shm_consumer.c som_bridge.c -o netshow_sdl `sdl2-config --cflags --libs` -lSDL2_ttf
```

Notes:
  `-shm <name>`. If you omit `-shm` it falls back to synthetic demo data.
- If you prefer to build the larger, in-process visualizer that links trainer
  objects into the binary (not required for the demo), you can follow the
  object/link sequence below (this is useful for in-editor development):

```bash

clang -O2 -Wall -Dmain=kohonen_main -c kohonen.c -o kohonen.o
clang -O2 -Wall -Dmain=batchnet_main -c batchnet.c -o batchnet.o
clang -O2 -Wall -c graphnet.c -o graphnet.o
clang -O2 -Wall -c som_shm_consumer.c -o som_shm_consumer.o
clang -O2 -Wall `sdl2-config --cflags` -c netshow.c -o netshow.o


## Bug Fixes (Dec 2025)

**Bug #1: Backwards consumer read logic (line 745)**
- **Issue**: Condition was `if (som_shm_consumer_try_read(...) == 0)` but the function returns 1 on success.
- **Effect**: Visualizer never copied shared-memory data into rendering buffers.
- **Fix**: Changed to `if (som_shm_consumer_try_read(...) != 0)`.

**Bug #2: Double-free of allocation pointers (lines 792–820)**
- **Issue**: When `use_shm == 1`, the code freed `out0`, `out2`, `Weights` twice:
  - Once in the `#ifndef USE_REAL_DATA` block (unconditionally)
  - Again in the `if (use_shm && shm_hdr)` cleanup block
- **Effect**: Segmentation fault on exit with ASAN reporting "heap-use-after-free".
- **Fix**: Wrapped the first free block with `if (!use_shm)` so it only frees demo allocations when not using shared memory.

clang -O2 -Wall kohonen.o batchnet.o graphnet.o stubs.o som_shm_consumer.o som_bridge.o netshow.o -o netshow_sdl `sdl2-config --libs` -lSDL2_ttf
```
Or use the `Makefile`:

```bash

make
```

Building with AddressSanitizer (ASAN)
-------------------------------------
AddressSanitizer helps find memory errors (useful when you see crashes or
segfaults). It is optional but strongly recommended when debugging the
segfault you reported.

```bash
# Build ASAN trainer (C)
clang -std=c11 -fsanitize=address -fno-omit-frame-pointer -g som_shm_trainer.c som_shm_producer.c -o som_shm_trainer_asan


# Build ASAN C visualizer
clang -std=c11 -fsanitize=address -fno-omit-frame-pointer -g netshow.c som_shm_consumer.c som_bridge.c -o netshow_sdl_asan `sdl2-config --cflags --libs` -lSDL2_ttf
```


When you run an ASAN-instrumented binary it will print a diagnostic and stack
trace if it detects an invalid memory access. Save that output (or redirect
stderr) and share it if you want me to interpret it.

### Building the C++ visualizer (netshow.cpp)

A C++ version (`netshow.cpp`) is also available, which uses the shared-memory consumer API directly:

```bash
# Build C++ visualizer with shared-memory consumer and bridge support
clang++ -std=c++11 netshow.cpp som_shm_consumer.c som_bridge.c -o netshow_sdl `sdl2-config --cflags --libs` -lSDL2_ttf

# Or build ASAN-instrumented version
clang++ -std=c++11 -fsanitize=address -fno-omit-frame-pointer -g netshow.cpp som_shm_consumer.c som_bridge.c -o netshow_sdl_asan `sdl2-config --cflags --libs` -lSDL2_ttf
```

The C++ visualizer requires a shared-memory producer (trainer) to be running and uses `-shm <name>` to connect to it.

Run (trainer + visualizer)
--------------------------

### Using run-demo.sh (recommended)

```bash
# Build (if needed) and run demo with default shared-memory name
./run-demo.sh -b

# Run with explicit shared-memory name (binaries must already exist)
./run-demo.sh /som_demo_shm

# Use ASAN-instrumented binaries (must build with `make asan` first)
./run-demo.sh -a /som_demo_shm

# Specify a custom logs directory
./run-demo.sh -l mylogs /som_demo_shm
```

The script will:
- Start the trainer and visualizer as background processes.
- Write logs to `logs/trainer.log` and `logs/visualizer.log`.
- Capture process IDs in `logs/trainer.pid` and `logs/visualizer.pid`.
- Tail both logs so you can watch output.
- Clean up processes and pid files on `Ctrl-C`.

### Manual run (two terminals)

Terminal A (trainer):
```bash
./som_shm_trainer /som_demo_shm
```

Terminal B (visualizer):
```bash
./netshow_sdl -shm /som_demo_shm
```

Notes & troubleshooting
-----------------------
- If the visualizer cannot open the shared memory (or you get stale-name errors), remove the name and retry:

```bash
shm_unlink /som_demo_shm
```

- On macOS you may see dyld/OpenGL loader warnings like:

  "symbol '_CGLSetCurrentContext' missing from root..."

  These are loader warnings from the system OpenGL/driver libraries and are
  harmless for this demo — they do not indicate an SDL2 failure.

- The producer uses a simple lock-free sequence protocol. If you want stronger
  guarantees or cross-machine operation, replace with a proper IPC service.

- The visualizer falls back to synthetic demo data when no shared memory is
  specified (`-shm`). Use `-shm <name>` to enable live updates from the trainer.

- If you run into crashes, check `/tmp/som_trainer.log` and `/tmp/netshow.log` (used
  during automated smoke tests in this workspace) or run the binaries in the
  foreground to see stderr output.

## Bug Fix (Dec 2025)

If you experienced a segmentation fault when running the visualizer with `-shm`:
- **Root cause**: The logic in `netshow.c` (around line 745) was backwards. The condition
  checked `if (som_shm_consumer_try_read(...) == 0)` when it should have been `!= 0`.
  Since the consumer returns 1 on success, the visualizer was never copying the shared-memory
  data into its rendering buffers.
- **Fix**: Changed `== 0` to `!= 0` in the conditional so that successful reads actually
  copy data from shared memory.
- **Result**: The visualizer now correctly receives and displays live SOM state from the trainer.

What I changed while adding the demo
------------------------------------
- Added `som_shm.h`, `som_shm_producer.c`, `som_shm_consumer.c` for a compact POSIX
  shared-memory snapshot protocol.
- Added `som_shm_trainer.c` — demo producer publishing synthetic SOM state.
- Integrated consumer logic into `netshow.c` (open on `-shm`, read each frame,
  copy to renderer buffers) and added cleanup on exit.
- Added `som_bridge.c` providing a small accessor bridge for iteration count.
- Updated `compilecommands.md` with a shared-memory demo snippet.

If you want, I can:
- Add a small systemd/launchd unit or a Makefile for convenience.
- Run an AddressSanitizer build to check for leaks/UB.
- Reduce compiler warnings (I can tidy unused-variable warnings).

— tell me which next step you'd like.