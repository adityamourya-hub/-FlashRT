# Reference run

Single container run, 100,000 synthetic frames. Not a hardware qualification or clinical benchmark.

g++ (Debian 14.2.0-19) 14.2.0; Linux x86_64; AMD EPYC 9V74 80-Core Processor.

Build: CMake Release; seed: 42. CUDA was not built or tested because nvcc is unavailable. See cpu-reference.csv for raw summary metrics.

dsp-cpu-reference.csv: Release C++20 scalar front end, 1,024 channels x 32 samples, 2,000 iterations after 100 warmup chunks, fixed seeded noise with injected negative impulses. Timing covers the front-end call only; no GPU, acquisition, transport or downstream inference timing. Tail quantiles are descriptive, not deadline guarantees.
