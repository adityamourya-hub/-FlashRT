# Architecture notes

## Hypotheses

1. Fixed-capacity history reduces allocation variability compared with a dynamically growing history. Measure allocations, cache misses and execution-time distributions with matched histories.
2. Sparse projection reduces arithmetic work when input density is low; the crossover depends on indirection, memory coalescing and output dimension. Sweep density, outliers, batch size and precision against dense FP32/FP16.
3. Deadline-aware dispatch reduces urgent-job misses for heterogeneous deadlines. Non-preemptive EDF is not optimal in general; compare against FIFO, preemptive simulation and admission control.
4. Versioned parameter publication can separate adaptation from inference. The current mutex-protected reference establishes semantics only; a GPU implementation needs explicit stream events and buffer-lifetime protection before pointer reuse.

| Stage | Baseline | Measurements |
| --- | --- | --- |
| Host memory | Dynamic history | Allocations, cache misses, latency |
| GPU kernels | Dense cuBLAS, sparse reference | DRAM throughput, occupancy, stall counters, error |
| Runtime | Serialized updates | Update interference, version consistency |
| Scheduling | FIFO | Deadline miss ratio, response-time quantiles |
| Distributed | Monolithic execution | Network transfer latency, contention, recovery |

Proposed GPU architecture: sparse temporal tiling; mixed-precision quantization with explicit outlier handling; fixed-stride KV history; stream-ordered parameter publication; separate context and latency-critical execution pools. These are future experiments, not implemented features.

## Measurement discipline

Record GPU model, clocks, power limits, driver/toolkit, compiler flags, seed and workload distribution. Use warmup and repeated independent runs; report sample counts and uncertainty for extreme quantiles. The default 100,000 frames supplies only about ten observations in the upper 0.01 percent, so tail estimates remain noisy. Do not treat percentile compliance as a worst-case execution-time bound.

The 15 ms target is a proposed end-to-end deadline, not a validated clinical requirement. The current simulation excludes network, sensor and actuator delays. No measurements from this prototype establish deployment safety.
