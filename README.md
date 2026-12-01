# ggml-flagos

Out-of-tree FlagOS ggml backend (`libggml-flagos.so`) and SpacemiT K3 provider plugin (`libflagos-provider-spacemit.{so,dylib}`), built against unmodified `llama.cpp` (pinned to release tag `b12828`) and loaded at runtime through `GGML_BACKEND_PATH`.

## Clone

```bash
git clone --recurse-submodules https://github.com/badle0/ggml-flagos.git
cd ggml-flagos
```

## Build on SpacemiT K3 (riscv64)

Requirements: GCC >= 15 (with SpacemiT IME2 instructions) and `spine-runtime` (`libspert`, tested against 0.6.3).

```bash
cmake -S . -B build-flagos -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFLAGOS_SPACEMIT_SPERT_DIR="$HOME/spine-runtime"
cmake --build build-flagos --target \
  ggml-flagos flagos-provider-spacemit \
  flagos-check-provider flagos-check-target flagos-check-graph-plan flagos-check-registry \
  flagos-check-spacemit test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

To build against an existing local `llama.cpp` checkout at `b12828` instead of the `llama.cpp/` submodule, pass `-DFLAGOS_LLAMA_CPP_DIR=/path/to/llama.cpp`.

## Build on non-riscv64 hosts (simulated test device)

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release \
  -DFLAGOS_SPACEMIT_HOST_TEST_DEVICE=ON
cmake --build build-host -j --target \
  ggml-flagos flagos-provider-spacemit \
  flagos-check-provider flagos-check-target flagos-check-graph-plan flagos-check-registry \
  flagos-check-spacemit test-backend-ops llama-bench llama-completion llama-perplexity llama-server
```

On macOS, pass `-DGGML_METAL=OFF -DGGML_BLAS=OFF` when testing the simulated device in isolation.

## Run

Load `libggml-flagos.so` into stock `llama.cpp` tools via `GGML_BACKEND_PATH` (`libggml-flagos.so` locates `libflagos-provider-spacemit.{so,dylib}` beside itself):

```bash
GGML_BACKEND_PATH="$PWD/build-flagos/bin/libggml-flagos.so" \
  ./build-flagos/bin/llama-bench --list-devices

GGML_BACKEND_PATH="$PWD/build-flagos/bin/libggml-flagos.so" \
  ./build-flagos/bin/test-backend-ops test -b FlagOS:SpacemiT:0
```

Run the FlagOS and SpacemiT unit checks:

```bash
for t in provider target graph-plan registry; do
  ./build-flagos/bin/flagos-check-$t
done
./build-flagos/bin/flagos-check-spacemit --expect-device
```

## Install

To install only the FlagOS backend, SpacemiT plugin (installed side by side), and headers:

```bash
cmake --install build-flagos/ggml-flagos --prefix /path/to/prefix
```

To install `llama.cpp` and `ggml-flagos` together, build all targets first (or configure with `-DLLAMA_TESTS_INSTALL=OFF`) and run `cmake --install build-flagos --prefix /path/to/prefix`.
