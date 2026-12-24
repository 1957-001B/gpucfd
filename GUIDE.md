# From one lattice cell to 8.6 billion updates a second

Start with a question you can answer by running the code: **if you change how many steps are grouped together, should the pressure drop change?** No. The schedule changes where data is likely to be cached, not the order of operations within a cell. Here is how to check that claim.

## 1. Run a small case (10 minutes)

Use a Linux RTX 5090 system with a compatible NVIDIA driver, CUDA toolkit (tested with 13.5.37), Python 3 and independent thermal supervision. No elevated permissions or power changes are required. Run from the repository root. This writes into new directories and intentionally refuses to reuse them.

```bash
set -e
nvcc -arch=sm_120 -O3 --fmad=false -Xptxas=-v -DCORRECT -Xcompiler=-Werror=shadow pilot.cu -o duct
for d in 1 6; do
  mkdir "demo-$d"
  (
    cd "demo-$d"
    python3 ../example.py make
    DEPTH=$d SLAB=10 ADAPT=1 BLOCK=128 GRAPH=1 ../duct 36 32 128 0.5 60 0.0003 0.119999999999 0.35 16 5 8
    python3 ../example.py inspect
  )
done
cmp demo-1/last.bin demo-6/last.bin
```

The depth-six reference at 14,400 steps gives **0.215926 L/s** at the 60 mm section and a **4.72944 Pa** pressure drop between 20 and 60 mm. The slightly shortened duration argument avoids an extra step from rounding up. Reference `last.bin` SHA-256: `33586ab4b963c227566cfaf41cd8243e37971f11097037d98e68b7d9f2cb1b0f`. Exact hashes are build-specific. Check the two local fields against one another before comparing machines. A nonzero exit is not a benchmark; check the output directory, input, CUDA errors and last diagnostic row.

The channel is 16 mm square and 64 mm long. A floor block spans 24–32 mm and blocks the lower half. The first 16 mm is a distributed fan, not a rotating blade mesh. Streamwise boundaries are periodic: the flow returning from the outlet is driven through the duct again. Twelve isolated single cells behind solid walls satisfy the specialised tag checks. They have no links to the channel. They do enter global diagnostics; the example measures only the connected channel. This case is much too small to reproduce the private grid throughput.

## 2. Follow one update (20 minutes)

Read `example.py` first. Array order is **Y, Z, X**, with X contiguous. A zero byte is solid. `partition.h` packs nonzero cells in two groups, passive then driven, and builds an inverse map from grid index to packed index. Look up `gatherIndex`: when a neighbour is solid, the incoming population comes from the opposite direction of the current cell (bounce-back). Only Y wraps.

D3Q27 means three spatial dimensions and 27 directions: the Cartesian product of −1, 0 and 1 along each axis. Direction 13 stays put; direction `26-j` reverses `j`. Think of each population as a contribution to local mass travelling in one direction, not an individual simulated molecule.

In `pilot.cu`, read `fused` in this order:

1. Gather the 27 inputs. Their sum is the **density deviation** `dr` because the resting distribution has been subtracted. The signed sums give momentum. Divide by `1+dr` to obtain lattice velocity.
2. Compute forcing and the six independent stress components. The starting relaxation time is `0.5 + 3ν/(C h)` with `h` in metres. The local strain estimate raises it through a Smagorinsky model with coefficient 0.16.
3. Compute equilibrium `eq`, drive increment `delta` and reconstructed stress `rec`. The collision retains a blend of raw and reconstructed non-equilibrium. Changing this blend is a **new numerical model**, unlike changing slab width.
4. FP32 rounding can lose small mass and momentum increments. Compute the residual after rounding and distribute its four moment corrections over eight corners. `exactWindow` checks whether normal input and output values share a safe exponent range for integer sums. Otherwise the solver uses doubles. The correction remains enabled in both paths.

`pilot.cuh` handles the special first step from rest. The saved `float4` in `fused` contains pre-collision velocities **Y, X, Z**, then density deviation. Multiply velocities by `C`; convert density deviation to gauge pressure using `ρ₀ C² dr / 3`. Absolute pressure offsets are arbitrary. `example.py` averages the planes bracketing each measurement face, then computes volume flux and pressure difference.

## 3. Why the memory schedule matters (20 minutes)

A naive streaming pass reads 27 floats and writes 27 floats, or 216 bytes per active update. At 1,792 GB/s that suggests 8,296 million updates/s. That estimate assumes every byte travels to or from VRAM at every step. It is not a hard limit when data is reused in cache.

* **AA in-place streaming:** alternate a local reordering with a neighbour pass. A thread reads its inputs before replacing those same locations in reversed direction order. The precomputed mapping gives each slot a single owner for the pass. Do not reorder stores ahead of the loads.
* **Tiles and warps:** `cell` stores each direction in a contiguous row within a 32,768-cell tile. `describeWarp` detects runs where all 32 lanes can reconstruct neighbour addresses from a shared base. Partial or irregular warps use the full index table instead.
* **Time blocking:** a cell at the next step needs data from at most one Y plane away. If step one has completed planes up to 20, step two can reach 19, step three 18, and so on, assuming the other edge is ready. This staircase is a wavefront. `bands`, `yoff` and `section` implement it, including a wrapped start and a drain at the periodic seam. `ADAPT=1` sizes bands by active work, not just thickness.
* **Graphs:** after the 80 ms ramp, the forcing parameter stops changing. CUDA graphs replay the launch sequence, separately for each parity. Diagnostics run at exact step boundaries rather than reading a partially advanced field.

Try `GRAPH=0` and another slab width in fresh directories. Compare fields, then compare the `wall` column. A graph speedup on a small case does not predict a large-case speedup. Do not compare the whole history files byte for byte: they contain elapsed time.

## 4. Interpret the evidence (10 minutes)

The private performance cases have about 16 million active cells each. The solver timer includes ramp-up, diagnostics, graph creation and final field download, but not setup, compilation or final filesystem write. Divide active cells × steps by final wall seconds and by one million. The 8,626 MLUPS result corresponds to about 1,863 **logical** GB/s. It is not a DRAM counter reading, an arithmetic peak or a claim of 104% GPU utilisation.

For the public obstruction case we compared against OpenFOAM v2312 `pimpleFoam` at 0.12 s (periodic, no-slip, laminar, backward time, central convection, two corrections). With a 125 µs step, OpenFOAM gave 0.222675 L/s and 4.71933 Pa. Relative differences were 3.03% in flow, 0.21% in pressure drop and 3.41% in the full velocity vector L2 norm. Reverse flux differed by 3.78%. At 1 mm resolution with a 250 µs OpenFOAM step the flow difference was 11.62%. Resolution matters.

This is a cross-check, not a calibration: the GPU is weakly compressible with subgrid viscosity; the incompressible reference's scalar implicit source damps transverse motion in the fan as well. A small global norm does not bound local errors near sharp corners. Neither the example nor the speed benchmark validates temperatures, blade aerodynamics or an installed cooling system.
