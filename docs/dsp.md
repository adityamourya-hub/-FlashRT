# Streaming signal front end

ADC frames [time][channel] -> second-order high-pass (300 Hz) -> second-order low-pass (3 kHz) -> clipped exponential noise-power estimate -> negative threshold detector / refractory gate.

Sampling is 30 kHz; a chunk contains 32 samples per channel (1.067 ms of signal). The two Butterworth sections use transposed direct-form II:

    y = b0*x + z1
    z1 = b1*x - a1*y + z2
    z2 = b2*x - a2*y

Noise power updates after detection using an exponential time constant of 50 ms and clipping at nine times prior noise power. The detector tests a negative sample against five standard deviations of the prior noise estimate. It suppresses the next 30 samples following an event. This is a threshold detector, not a peak-localization or artifact-rejection algorithm.

## CUDA execution model

- One thread owns one channel; the recursive filter cannot be parallelized naively across time. Register-local state is reused across samples and committed once per chunk.
- Time-major input yields contiguous warp loads. Output is an array of 12-byte sample records; separate signal/power/flag arrays may improve stores and allow optional output suppression.
- Only eight 128-thread blocks are launched for 1,024 channels. This underfills a large GPU; evaluate batching independent streams, persistent kernels and launch overhead before claiming a speedup.
- CUDA Graph replay uses pinned host buffers, fixed device addresses and explicit stream synchronization. No dynamic allocation occurs in the measured loop. No concurrent mutation of in-flight buffers is permitted.
- CPU and CUDA share the scalar state transition. FMA and rounding may cause small floating-point differences; threshold decisions near boundaries are inherently sensitive.

## Evaluation

CPU tests check passband/stopband discrimination, exact chunk-boundary invariance, refractory behavior, silence and invalid cutoff validation. GPU parity checks are provided but have not been executed. CPU benchmark timings exclude signal acquisition, chunk accumulation, generation, event packing and downstream inference. Repeated synthetic input is not clinical evidence. No GPU measurements are included.

Compile for the actual SM architecture (e.g. -DFLASH_CUDA_ARCH=90 for Hopper). Run compute-sanitizer --tool memcheck ./build-cuda/flash-dsp-cuda and nsys profile --trace=cuda ./build-cuda/flash-dsp-cuda. Use Nsight Compute to inspect memory throughput, achieved occupancy, register usage, instruction mix and warp stalls. Collect uninstrumented wall-clock distributions separately. Sweep channels, independent streams, chunk sizes, output layouts, and graph vs ordinary launches.

Future work: polyphase decimation, multi-channel artifact suppression, sparse event compaction, GPU-resident decoding, multi-stream buffering and fused mixed-precision projection. No TMA, WGMMA or distributed transport is implemented.
