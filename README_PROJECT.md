# Kohonen SOM Visualizer — Neural Network Visualization & Training

**Real-time Self-Organizing Map (Kohonen SOM) trainer and SDL2-based visualizer with inter-process communication via POSIX shared memory.**

This project implements a **Kohonen Self-Organizing Map** network with live visualization, allowing you to train neural networks and see the topology evolve in real-time on your screen.

---

## 🎯 Features

- 🧠 **Kohonen SOM Implementation** — Self-organizing neural network with topology preservation
- 🎨 **SDL2 Visualizer** — Real-time 2D/3D network visualization with color-coded nodes
- 🔄 **Inter-Process Communication** — Trainer and visualizer run as separate processes via shared memory
- ⚡ **High Performance** — Optimized C code with optional SIMD support
- 🔒 **Memory Safe** — ASAN (AddressSanitizer) builds available for debugging
- 📊 **Data Support** — Train on arbitrary data formats with flexible input pipelines
- 🎯 **Multiple Architectures** — Batch training, incremental learning, graph networks

---

## 📋 Project Structure

```
Kohonen SOM Visualizer/
├── Core Components
│   ├── kohonen.c/h           — Kohonen SOM trainer (main algorithm)
│   ├── batchnet.c            — Batch training implementation
│   ├── graphnet.c/h          — Graph-based network structures
│   ├── netshow.c             — SDL2 visualizer (main UI)
│   └── nn_core.c/h           — Core neural network utilities
│
├── IPC & Data Flow
│   ├── som_shm.h             — Shared memory protocol definitions
│   ├── som_shm_producer.c    — Data producer for shared memory
│   ├── som_shm_consumer.c    — Data consumer for shared memory
│   ├── som_shm_trainer.c     — Trainer producer process
│   └── som_bridge.c/h        — Accessor bridge for iteration count
│
├── Utilities & Support
│   ├── mathc.c/h             — Math primitives (vector ops, activations)
│   ├── stubs.c               — Stub functions
│   ├── utils.h               — Common utilities
│   ├── vector.h              — Vector operations
│   └── stb_image.h           — Image loading library (stb)
│
├── OCR & Advanced Features
│   ├── ocrfull.c             — Full OCR pipeline
│   ├── som_ocr.c             — OCR using SOM
│   └── mlp_simd.c            — SIMD-optimized MLP training
│
├── Build & Configuration
│   ├── Makefile              — Build system
│   ├── run-demo.sh           — Demo runner script
│   └── .gitignore            — Git ignore patterns
│
└── Documentation
    └── README.md             — This file
```

---

## 🔧 Build Instructions

### Prerequisites

- **macOS/Linux** with C compiler (clang or gcc)
- **SDL2** and **SDL2_ttf** libraries
  - macOS: `brew install sdl2 sdl2_ttf`
  - Ubuntu/Debian: `apt-get install libsdl2-dev libsdl2-ttf-dev`

### Quick Build (Recommended)

```bash
# Build both trainer and visualizer
make

# Or individual targets
make som_shm_trainer    # Trainer only
make netshow_sdl        # Visualizer only
```

### Manual Build

```bash
# Trainer (lightweight, no SDL2 required)
clang -std=c11 -O2 -Wall som_shm_trainer.c som_shm_producer.c -o som_shm_trainer

# Visualizer (requires SDL2)
clang -std=c11 -O2 -Wall netshow.c som_shm_consumer.c som_bridge.c -o netshow_sdl \
  $(sdl2-config --cflags --libs) -lSDL2_ttf
```

### Build with AddressSanitizer (Memory Safety)

```bash
# For debugging memory errors (segfaults, use-after-free, etc.)
make asan

# Or manually:
clang -std=c11 -fsanitize=address -fno-omit-frame-pointer -g \
  som_shm_trainer.c som_shm_producer.c -o som_shm_trainer_asan
```

---

## 🚀 Running the Demo

### Method 1: Automated Script (Recommended)

```bash
# Build and run everything
./run-demo.sh -b

# Or run with explicit shared memory name
./run-demo.sh /som_demo_shm

# Use ASAN-instrumented builds
./run-demo.sh -a /som_demo_shm

# Specify custom log directory
./run-demo.sh -l mylogs /som_demo_shm
```

The script will:
- Start trainer and visualizer as background processes
- Stream logs from both processes
- Clean up on `Ctrl-C`

### Method 2: Manual (Two Terminals)

**Terminal 1 (Trainer):**
```bash
./som_shm_trainer /som_demo_shm
```

**Terminal 2 (Visualizer):**
```bash
./netshow_sdl -shm /som_demo_shm
```

### Method 3: Visualizer Standalone (No Training)

```bash
# Run visualizer with synthetic demo data (no shared memory needed)
./netshow_sdl
```

---

## 📖 How It Works

### Architecture

```
Trainer Process                Shared Memory              Visualizer Process
┌─────────────────┐           ┌──────────────┐          ┌──────────────────┐
│                 │           │              │          │                  │
│ som_shm_trainer │──────────>│ /som_demo_shm│─────────>│ netshow_sdl      │
│                 │           │              │          │  (SDL2 UI)       │
│ • Kohonen algo  │ (Write)   │ • Weights    │ (Read)   │ • Render nodes   │
│ • Learning      │           │ • Iteration  │          │ • Show topology  │
│ • Adaptation    │           │ • Error      │          │ • Interactive    │
│                 │           │              │          │                  │
└─────────────────┘           └──────────────┘          └──────────────────┘
```

### Key Components

**Kohonen SOM (Self-Organizing Map)**
- Maps high-dimensional input data to 2D grid
- Uses competitive learning and neighborhood adaptation
- Preserves topology: nearby inputs → nearby nodes

**Training Flow**
1. Initialize weights randomly
2. For each input sample:
   - Find Best Matching Unit (BMU)
   - Adapt BMU and neighbors
   - Decrease learning rate over time
3. Network converges to input distribution

**Visualization**
- Nodes colored by weight similarity
- Connections show topology structure
- Real-time updates from trainer via shared memory
- Interactive controls (zoom, pan)

---

## 🎮 Visualizer Controls

| Key | Action |
|-----|--------|
| `+` | Zoom in |
| `-` | Zoom out |
| `Arrow Keys` | Pan view |
| `R` | Reset view |
| `P` | Print stats |
| `Q` / `ESC` | Quit |

---

## ⚙️ Configuration & Tuning

Key parameters (in source files):

| Parameter | File | Purpose |
|-----------|------|---------|
| Grid size | `kohonen.c` | Network topology dimension (e.g., 20x20) |
| Learning rate | `kohonen.c` | Initial weight adjustment rate |
| Neighborhood | `kohonen.c` | Radius around BMU to adapt |
| Decay rate | `kohonen.c` | How fast learning decreases |
| Update frequency | `som_shm_trainer.c` | How often to write to shared memory |

To tune: Edit constants, recompile with `make`.

---

## 🐛 Troubleshooting

### "Cannot find shared memory" / "Name not found"
```bash
# Remove stale shared memory segment
shm_unlink /som_demo_shm
# Then retry
./run-demo.sh /som_demo_shm
```

### SDL2 linking errors
```bash
# Check if SDL2 is installed
sdl2-config --libs
# Install if missing:
# macOS: brew install sdl2 sdl2_ttf
# Linux: apt-get install libsdl2-dev libsdl2-ttf-dev
```

### Segmentation fault / Memory errors
```bash
# Build with AddressSanitizer for detailed diagnostics
make asan
./run-demo.sh -a /som_demo_shm

# Check sanitizer output in logs/trainer.log and logs/visualizer.log
```

### Visualizer not updating
- Ensure trainer is running: `ps aux | grep som_shm_trainer`
- Check logs: `tail -f logs/trainer.log logs/visualizer.log`
- Try explicit shared memory name: `./run-demo.sh /som_my_custom_shm`

### "dyld" warnings on macOS
- Harmless loader warnings from system libraries
- Ignore unless the visualizer window doesn't open

---

## 📚 Learning Resources

### SOM Theory
- **Kohonen, T.** — Self-Organizing Maps (Springer-Verlag)
- Input space preservation via competitive learning
- Neighborhood adaptation maintains topology

### Implementations in this Project
- **Incremental SOM** (kohonen.c) — Online learning, one sample at a time
- **Batch SOM** (batchnet.c) — Vectorized learning over batches
- **Graph networks** (graphnet.c) — Alternative topologies

---

## 🔬 Research & Experimentation

### Extending the Project

1. **Custom Input Data**
   - Modify producer (som_shm_producer.c) to load your data
   - Adjust input normalization
   - Train on images, time series, text embeddings, etc.

2. **Different Architectures**
   - Try hexagonal vs. rectangular grids
   - Add 3D networks
   - Experiment with different activation functions

3. **Performance Optimization**
   - Use SIMD (mlp_simd.c as reference)
   - Parallelize with OpenMP
   - GPU acceleration with CUDA/Metal

4. **Visualization Enhancements**
   - Add 3D rendering
   - Export to video
   - Interactive weight inspection

---

## 📝 Recent Fixes (December 2025)

### Bug Fix #1: Consumer Read Logic
- **Issue**: Visualizer never copied shared-memory data
- **Fix**: Changed condition from `== 0` to `!= 0` (line 745)

### Bug Fix #2: Double-Free Memory Error
- **Issue**: Segfault on exit due to freeing allocated pointers twice
- **Fix**: Wrapped first free block with `if (!use_shm)` guard

See `README.md` for detailed bug analysis.

---

## 📄 License & Attribution

This project is part of the Neural Network PC Tools tutorial series.

---

## 🤝 Contributing

To improve this project:
1. Test on different systems (macOS, Linux, Windows with WSL)
2. Report bugs with ASAN output and reproduction steps
3. Submit PRs for:
   - Performance improvements
   - New features
   - Documentation enhancements
   - Code cleanup

---

## 💡 Tips for Learning

1. **Start Simple** — Run demo with synthetic data first
2. **Read the Code** — Start with `som_shm_trainer.c` and `kohonen.c`
3. **Experiment** — Modify learning rate, grid size, see effects
4. **Visualize** — Watch the network organize in real-time
5. **Extend** — Add your own data, visualizations, algorithms

---

## 📞 Support & Questions

For issues, questions, or suggestions:
- Check the troubleshooting section above
- Review recent bug fixes in the code
- Examine ASAN output for detailed error diagnostics
- Run with verbose logging: `./run-demo.sh -v`

---

<div align="center">

**Happy learning! 🧠📊✨**

*Building neural networks from scratch, one neuron at a time.*

</div>
