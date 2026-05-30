#!/usr/bin/env bash
set -euo pipefail

# run-demo.sh
# Launch som_shm_trainer and netshow visualizer, capture logs and PIDs, and clean up on exit.
# Usage:
#   ./run-demo.sh [options] [SHM_NAME]
# Options:
#   -a        Use ASAN instrumented binaries (`*_asan`).
#   -b        Build binaries with `make` if missing.
#   -l DIR    Log directory (default: logs)
#   -h        Show this help
# Example:
#   ./run-demo.sh -b /som_demo_shm



PROGNAME=$(basename "$0")
USE_ASAN=0
BUILD_IF_MISSING=0
LOGDIR="logs"



show_help(){
  sed -n '1,120p' "$0"
}



while getopts ":abl:h" opt; do
  case $opt in
    a) USE_ASAN=1 ;;
    b) BUILD_IF_MISSING=1 ;;
    l) LOGDIR="$OPTARG" ;;
    h) show_help; exit 0 ;;
    \?) echo "Unknown option -$OPTARG" >&2; show_help; exit 2 ;;
  esac
done
shift $((OPTIND-1))


SHM_NAME=${1:-/som_demo_shm}


mkdir -p "$LOGDIR"


TRAINER_BIN="som_shm_trainer"
VIS_BIN="netshow_sdl"
if [ "$USE_ASAN" -eq 1 ]; then
  TRAINER_BIN="som_shm_trainer_asan"
  VIS_BIN="netshow_sdl_asan"
fi

# Build if requested (or missing)
if [ "$BUILD_IF_MISSING" -eq 1 ] || [ ! -x "$TRAINER_BIN" ] || [ ! -x "$VIS_BIN" ]; then
  echo "Building binaries with 'make'..."
  make
fi



if [ ! -x "$TRAINER_BIN" ]; then
  echo "Trainer binary '$TRAINER_BIN' not found or not executable." >&2
  exit 1
fi
if [ ! -x "$VIS_BIN" ]; then
  echo "Visualizer binary '$VIS_BIN' not found or not executable." >&2
  exit 1
fi


echo "Logs -> $LOGDIR/"


# Start trainer
"./$TRAINER_BIN" "$SHM_NAME" > "$LOGDIR/trainer.log" 2>&1 &
TRAINER_PID=$!
echo "$TRAINER_PID" > "$LOGDIR/trainer.pid"



# small delay so trainer can create shm before visualizer opens
sleep 0.25




# Start visualizer
"./$VIS_BIN" -shm "$SHM_NAME" > "$LOGDIR/visualizer.log" 2>&1 &
VIS_PID=$!
echo "$VIS_PID" > "$LOGDIR/visualizer.pid"


echo "Started trainer (PID=$TRAINER_PID) and visualizer (PID=$VIS_PID)."


echo "Press Ctrl-C to stop and cleanup. Tailing logs..."


cleanup() 
{
  echo "\nStopping processes..."
  if kill -0 "$VIS_PID" 2>/dev/null; then
    kill "$VIS_PID" || true
  fi
  if kill -0 "$TRAINER_PID" 2>/dev/null; then
    kill "$TRAINER_PID" || true
  fi
  sleep 0.2
  rm -f "$LOGDIR/visualizer.pid" "$LOGDIR/trainer.pid"
  echo "Stopped. Logs are in $LOGDIR/."
  exit 0
}

trap cleanup INT TERM EXIT

# Tail both logs (works until user Ctrl-C)
# Use -n +1 to show existing content
tail -n +1 -F "$LOGDIR/trainer.log" "$LOGDIR/visualizer.log" &
TAIL_PID=$!
wait $TAIL_PID
