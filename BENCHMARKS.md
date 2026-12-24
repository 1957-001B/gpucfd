# Verified active MLUPS

![Wavefront versus tile32768](benchmark.png)

| Revision / holdouts | Straight | Upper 18 | Upper 24 | Change |
|---|---:|---:|---:|---|
| 39 / 41 | 1614.38 | 1619.28 | 1619.15 | Establish strict split reference |
| 42 / 43 | 2538.68 | 2539.75 | 2539.57 | Fuse streaming and collision with an interior fast path |
| 47 / 48 | 3412.17 | 3411.59 | 3415.42 | Specialise passive cells and signed stencil terms |
| 53 / 54 | 3603.40 | 3606.70 | 3606.39 | Reuse partial moment sums and scale corner corrections |
| 59 / 60 | 3722.79 | 3730.77 | 3731.59 | Alternate local and neighbour updates in place |
| 63 / 64 | 3847.51 | 3855.17 | 3856.27 | Initialise one buffer and schedule local cells in groups of 16 |
| 65 / 68 | 3984.58 | 3979.85 | 3987.25 | Use groups of 16 on both alternating passes |
| 70 / 73 | 4026.43 | 4023.56 | 4033.81 | Tune launch bounds separately for local and boundary paths |
| 86 / 87 | 4472.96 | 4479.69 | 4493.09 | Pack active cells and precompute the streaming permutation |
| 92 / 95 | 4526.99 | 4544.84 | 4565.01 | Align packed population rows and let CUDA allocate registers |
| tile32768 | 6441.29 | 6438.45 | 6442.05 | Tiled alternating passes, warp address reuse and exact residual fast path |
| wave6 | 8616.09 | 8626.31 | 8624.38 | Advance cache-local wavefronts with graph replay after ramp-up |

Straight repeat: 8625.88 active MLUPS (previous 6439.20). All four runs passed the field and history checks described in the [README](README.md).
