# make [CUDA_HOME=/path/to/cuda] builds makoxc/libmakoxc.so in place; pip does the same through setup.py
NVCC ?= $(if $(CUDA_HOME),$(CUDA_HOME)/bin/nvcc,$(or $(shell command -v nvcc),/usr/local/cuda/bin/nvcc))
ARCH ?= sm_80
BUILD ?= build/obj
OUT ?= makoxc/libmakoxc.so
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -Iinclude -Isrc -Xcompiler "-fPIC -fopenmp -O3" $(EXTRA)
OBJ = $(addprefix $(BUILD)/,mac.o sga.o kfp.o engine.o)
HDR = $(wildcard src/*.hpp src/*.cuh src/*.inc include/makoxc/*.h)
$(OUT): $(OBJ)
	@mkdir -p $(dir $@)
	$(NVCC) -shared -arch=$(ARCH) -o $@ $^ -lgomp
$(BUILD)/%.o: src/%.cu $(HDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(FLAGS) -c -o $@ $<
clean:
	rm -rf $(BUILD) $(OUT)
.PHONY: clean
