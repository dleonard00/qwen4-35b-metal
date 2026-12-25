SDK := macosx
METAL := xcrun -sdk $(SDK) metal -std=metal4.1 -O3 -ffast-math -I metal
METALLIB := xcrun -sdk $(SDK) metallib
CXX := xcrun -sdk $(SDK) clang++ -O3 -std=c++20 -arch arm64 -mmacosx-version-min=27.2

INCLUDES := -I native -I src -I include
LDFLAGS := -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/qwen4.metallib build/qwen4-test build/qwen4-prof build/libqwen4_metal.dylib build/qwen4-http
binaries: build/qwen4-test build/qwen4-prof build/libqwen4_metal.dylib build/qwen4-http

build:
	mkdir -p build

build/kernels_qwen4.air: metal/kernels_qwen4.metal metal/common.metal | build
	$(METAL) -c metal/kernels_qwen4.metal -o $@

build/kernels_prefill.air: metal/kernels_prefill.metal metal/common.metal | build
	$(METAL) -c metal/kernels_prefill.metal -o $@

build/qwen4.metallib: build/kernels_qwen4.air build/kernels_prefill.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(CXX) -fobjc-arc -fPIC -I native -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(INCLUDES) -c src/test_main.cpp -o $@

build/qwen4-test: build/test_main.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

build/prof_main.o: src/prof_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(INCLUDES) -c src/prof_main.cpp -o $@

build/qwen4-prof: build/prof_main.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) -fPIC $(INCLUDES) -c src/c_api.cpp -o $@

build/libqwen4_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) -shared $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/tiktoken_detok.hpp native/metal_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(INCLUDES) -c src/http_server.cpp -o $@

build/qwen4-http: build/http_server.o build/c_api.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build

.PHONY: all clean
