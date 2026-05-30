CC=clang
# Evaluate sdl2-config at make parse time so flags are available for all targets
CFLAGS=-O2 -Wall $(shell sdl2-config --cflags)
LDFLAGS=$(shell sdl2-config --libs) -lSDL2_ttf

OBJS= kohonen.o batchnet.o graphnet.o stubs.o som_shm_consumer.o som_bridge.o netshow.o

all: netshow_sdl som_shm_trainer

som_shm_trainer: som_shm_trainer.c som_shm_producer.c som_shm.h
	$(CC) $(CFLAGS) -o $@ som_shm_trainer.c som_shm_producer.c


CC := clang
# Evaluate sdl2-config at make parse time so flags are available for all targets
CFLAGS := -O2 -Wall $(shell sdl2-config --cflags)
LDFLAGS := $(shell sdl2-config --libs) -lSDL2_ttf

ASAN_FLAGS := -fsanitize=address -fno-omit-frame-pointer -g

OBJS := kohonen.o batchnet.o graphnet.o stubs.o som_shm_consumer.o som_bridge.o netshow.o

.PHONY: all asan clean run-demo

all: netshow_sdl som_shm_trainer

som_shm_trainer: som_shm_trainer.c som_shm_producer.c som_shm.h
	$(CC) $(CFLAGS) -o $@ som_shm_trainer.c som_shm_producer.c

netshow_sdl: $(OBJS)
	$(CC) -O2 -Wall $(OBJS) -o $@ $(LDFLAGS)

kohonen.o: kohonen.c
	$(CC) -O2 -Wall -Dmain=kohonen_main -c kohonen.c -o kohonen.o

batchnet.o: batchnet.c
	$(CC) -O2 -Wall -Dmain=batchnet_main -c batchnet.c -o batchnet.o

graphnet.o: graphnet.c
	$(CC) -O2 -Wall -c graphnet.c -o graphnet.o

stubs.o: stubs.c
	$(CC) -O2 -Wall -c stubs.c -o stubs.o

som_shm_consumer.o: som_shm_consumer.c som_shm.h
	$(CC) -O2 -Wall -c som_shm_consumer.c -o som_shm_consumer.o

som_bridge.o: som_bridge.c som_bridge.h
	$(CC) -O2 -Wall -c som_bridge.c -o som_bridge.o

netshow.o: netshow.c
	$(CC) -O2 -Wall $(CFLAGS) -c netshow.c -o netshow.o

# ASAN target: build ASAN-instrumented trainer and visualizer for runtime checks
asan: netshow_sdl_asan som_shm_trainer_asan

netshow_sdl_asan: $(OBJS)
	$(CC) $(ASAN_FLAGS) $(OBJS) -o $@ $(LDFLAGS)

som_shm_trainer_asan: som_shm_trainer.c som_shm_producer.c som_shm.h
	$(CC) $(ASAN_FLAGS) $(CFLAGS) -o $@ som_shm_trainer.c som_shm_producer.c $(LDFLAGS)

run-demo:
	@echo "Start trainer then visualizer in separate terminals:"
	@echo "  ./som_shm_trainer /som_demo_shm"
	@echo "  ./netshow_sdl -shm /som_demo_shm"

clean:
	rm -f *.o netshow_sdl som_shm_trainer netshow_sdl_asan som_shm_trainer_asan
