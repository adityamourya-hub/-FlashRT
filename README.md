# FlashRT

Experimental C++20 runtime for latency-sensitive streaming neural computation and digital signal processing.

**Research track — Compute.** Fixed-capacity state, deadline-aware dispatch and sparse computation for physical intelligence. [Research index](https://github.com/adityamourya-hub).

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The build includes `flash-bench` and `flash-dsp-bench`. Optional CUDA experiments can be enabled with `-DFLASH_CUDA=ON` and an appropriate `-DFLASH_CUDA_ARCH` for the target GPU.

## Research scope

- Fixed-capacity streaming history and scheduling.
- Sparse projection and DSP reference experiments.
- Versioned parameter publication.
- CPU and optional CUDA test targets.

See [architecture notes](docs/design.md) for hypotheses, baselines, measurement methodology and proposed extensions.

## Status

Research prototype. GPU performance, distributed execution, end-to-end deadlines and deployment safety are not established by the current code. No clinical or hard real-time guarantee is claimed.
