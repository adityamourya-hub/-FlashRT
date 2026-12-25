# FlashRT

Header-only C++20 reference components for streaming signal processing and small sparse decoders, with CPU benchmarks and optional CUDA experiments. The components are independent. There is no integrated runtime, and the name describes the intended direction rather than the current code.

Status: CPU code is tested. The CUDA code is included but has not been compiled or run. No real-time or clinical claim is made.

## Components

`include/dsp.hpp`, a per-channel front end for 30 kHz multichannel data:

    high-pass 300 Hz --> low-pass 3 kHz --> noise power estimate --> threshold --> refractory gate

- Second-order Butterworth sections in transposed direct form II. State persists between calls, so output does not depend on how the stream is divided into chunks.
- Noise power is an exponential average with a 50 ms time constant. Each input is clipped at nine times the current estimate to limit the effect of large events.
- A sample is flagged when it is negative and exceeds five standard deviations of the previous estimate. The next 30 samples (1 ms) are then suppressed. Peaks are not localized and artifacts are not rejected.

`include/runtime.hpp`:

| Component | Behaviour |
|---|---|
| `Ring<T>` | Fixed-capacity history, allocated once. The caller provides synchronization |
| `project` | Dot product of sparse events with 1,024 weights |
| `Shadow` | Two weight buffers with normalized LMS updates and a version counter. Reads and updates take the same mutex, so this defines semantics and is not lock-free |
| `schedule` | Discrete-event simulation of one non-preemptive server under FIFO or earliest-deadline-first order. It does not dispatch real work |

`src/dsp.cu` runs the same scalar step as the CPU, one thread per channel, through a CUDA graph and compares the results. `src/projection.cu` is a sparse reduction with one block per frame.

## Build and test

CMake 3.20 and a C++20 compiler.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

Tests cover ring indexing, projection, versioned updates, scheduling order, filter response, chunk invariance, the refractory period and parameter validation.

    ./build/flash-bench 100000       # sparse projection, adaptation, scheduling
    ./build/flash-dsp-bench 2000     # DSP front end

`-DFLASH_CUDA=ON -DFLASH_CUDA_ARCH=<arch>` adds the CUDA targets. The default architecture is 90.

## Reference measurements

One container run on an AMD EPYC 9V74 with g++ 14.2, recorded in [results/](results/README.md). The machine was shared, and the runs were not repeated.

| | p50 | p99 |
|---|---|---|
| DSP, 1,024 channels x 32 samples (1.067 ms of signal) | 223 us | 535 us |
| Sparse projection, about 51 events | 0.18 us | 0.26 us |

On the synthetic workload in `src/main.cpp`, simulated earliest-deadline-first scheduling misses 5.3% of deadlines and FIFO 18.8%. That result is specific to the generated job mix.

Timings cover the function call only and exclude acquisition, transport and inference. They are not worst-case bounds.

## Limitations

- The DSP front end processes channels in a scalar loop, without explicit vectorization or threading.
- `Shadow::adapt` copies the full weight array on every update.
- No packaging, versioned interface or integration between the DSP and projection stages.

Design notes and proposed experiments are in [docs/design.md](docs/design.md), and the DSP derivation in [docs/dsp.md](docs/dsp.md).

No license file is included.
