# FlashRT

Experimental runtime for sparse temporal workloads on heterogeneous processors.

The workload is a synthetic 1,024-channel neural stream. The research question is how memory layout, scheduling, and state publication affect execution-time variability under sparsity, contention, and distribution drift.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/flash-bench 100000
./build/flash-dsp-bench 2000
```

Optional CUDA reference (SM90 by default):

```sh
cmake -S . -B build-cuda -DFLASH_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --parallel
./build-cuda/flash-cuda
./build-cuda/flash-dsp-cuda
```

## Components

- Fixed-capacity temporal ring with constant-time indexing.
- Sparse FP32 projection and seeded spike generator with amplitude outliers and abrupt drift.
- Versioned, double-buffered adaptive state; serialized CPU reference.
- Non-preemptive EDF and FIFO discrete-event scheduler.
- Nearest-rank latency statistics and deadline-miss accounting.
- CUDA sparse projection reference and fused streaming DSP with CUDA Graphs.
- Stateful 300 Hz high-pass / 3 kHz low-pass cascade at 30 kHz, clipped EWMA noise-power estimate, negative threshold detection and refractory gating.

The benchmark separates measured host execution from simulated scheduling time. Adaptation uses synthetic labels. See [architecture notes](docs/design.md) and [DSP notes](docs/dsp.md).

## Status

Research prototype, v0.2. CPU tests passed locally; GPU execution is unverified. No hard real-time guarantee, clinical validation, distributed deployment, mixed-precision attention or hardware performance claim. Not for medical use.
