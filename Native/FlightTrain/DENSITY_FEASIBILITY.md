# Density feasibility for Phase 575

The installed Flight viewer checks both the packed model and its planner against a 400,000-row maximum. It also limits screen-space rectangle area to 48 million pixels. The limit was active on the 350,000-row legacy 720p flight. Increasing the row cap would not remove that projected work constraint.

| Splats | 64-byte geometry per scene | P565 ray and support storage at 384 × 256 | P565 partial gradients at 384 × 256 |
|---:|---:|---:|---:|
| 350,000 | 22.4 MB | 688.13 GB | 1101.00 GB |
| 400,000 | 25.6 MB | 786.43 GB | 1258.29 GB |
| 500,000 | 32.0 MB | 983.04 GB | 1572.86 GB |
| 750,000 | 48.0 MB | 1474.56 GB | 2359.30 GB |
| 1,000,000 | 64.0 MB | 1966.08 GB | 3145.73 GB |

Geometry size excludes sorting, covariance projection, view-dependent colors and frame buffers. The P565 fixture stores sixteen bytes of ray data, four bytes of support and 32 bytes of partial gradients for each row-pixel pair. That representation is an exactness fixture. Scaling it to even the current viewer population would exceed the host memory envelope. Use sparse tile or footprint work lists with ordered accumulation for full-scene Metal training.

Proceed with the bounded reallocation experiment under matched training and rendering conditions. Larger scene candidates need evidence that smaller geometry changes improve quality and a design for sparse resident work under the same performance and memory envelope.
