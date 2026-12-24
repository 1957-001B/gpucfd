# GPU CFD — strict D3Q27

CUDA research solver for forced, isothermal lattice flow. Each performance commit is a source snapshot tested on the same three grids. See [the benchmark history](BENCHMARKS.md) and [the current evidence](results.json). The initial commit is the strict split reference, not a speedup claim.

![Active MLUPS for the three reference cases and a repeat](benchmark.png)

## Start here

**8,616–8,626 active MLUPS** on an RTX 5090 at a 450 W limit, about 34% faster than tile32768. The three full cases took 533.80 s combined instead of 714.61 s. The fourth run is a repeat, not a fourth geometry.

[Walk through the code, run the public example and compare with OpenFOAM](GUIDE.md). The small synthetic case is for learning and checking results; it is not the private throughput benchmark.

## Six-step wavefront

The solver advances neighbouring slabs at staggered time levels to reuse population data in cache. Set `DEPTH=6 SLAB=10 ADAPT=1 BLOCK=128 GRAPH=1` for the measured configuration. The compiled defaults are different. Graphs replay only after the drive ramp becomes constant. Sampling steps run separately.

## Tiled solver

The release optimises **active lattice updates per second**, not bytes moved. One population buffer alternates between local and neighbour passes. Each tile groups 32,768 active cells, with a contiguous row per direction. A warp whose 27 neighbour rows are each contiguous shares base addresses by shuffle; irregular and partial warps use the gather table. The final tile is padded, but padding is not counted in throughput.

The conservation correction computes moments of the FP32 rounding residual. Where all 54 operands fit the checked exponent window, a common binary scale allows exact integer sums before conversion to double. Other cells use the FP64 residual path. Neither path disables correction.

## Build

```sh
nvcc -arch=sm_120 -O3 --fmad=false -Xptxas=-v -DCORRECT -Xcompiler=-Werror=shadow pilot.cu -o duct
```

Keep the correction and contraction flags. The reference uses FP32 population storage and FP64 residual correction. The tiled release was tested with CUDA 13.5.37 and the flags above. This is a specialised solver, not a general mesh importer. The benchmark reads `mask.bin` (one unsigned byte per cell, X fastest, then Z, then Y; tags 0–18 with specific fan and resistance regions). The three benchmark masks are private; hashes identify them without distributing their geometry. No raw fields or machine-specific launch scripts are included.

Reference argument order: X, Z, Y, spacing (mm), lattice speed (m/s), viscosity (m²/s), duration (s), drive fraction, fin coefficient, lateral resistance, board resistance. The tested values are in `results.json`. Use only validated masks, a fresh output directory, and independent resource and thermal supervision. The binary is not a safety controller.

## What counts as faster

* Match the reference mask, input parameters and closure for each of the three cases. Use the same CUDA build flags and the RTX 5090 benchmark configuration (450 W limit).
* Complete 96,000 steps, including all 1,434 diagnostic samples. Compare the final field byte for byte with the matching strict split case. Match history values within 1e-7 absolute, drift within 1e-12; exclude elapsed time. Require finite data, peak Mach below 0.22, density deviation below 0.04 and absolute mean drift below 1e-6.
* Report active MLUPS = nonzero mask cells × steps / measured solver seconds / 1e6. This excludes compilation and setup; it is not padded-grid throughput. Each case must beat the previous accepted revision. Repeat marginal gains before promotion. These historical measurements are individual runs, not confidence intervals.
* Update the history and evidence together. Do not promote failed comparisons, untested variants, or a faster result on only one grid. Numerical reproducibility is not physical validation.
