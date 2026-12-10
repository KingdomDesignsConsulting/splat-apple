# Integrated directional gradient results on retained Kitchen and Room inputs

Two serialized M4 workers evaluated the actual v3 and v4 render and gradient paths on the same fixed checkpoint parameters and retained loss and signed cotangents. The directional calls used the archived native projection and ordered tile list exactly. All six selected row and cotangent combinations passed the fixed-native-input FP64 tolerance.

| Scene and selected row | Native tiles | Active pixels | v4 loss ratio | v4 signed ratio |
| --- | ---: | ---: | ---: | ---: |
| Kitchen camera 49, row 713 | 1 | 256 | 0.00289× | 0.40480× |
| Room camera 138, row 298 | 16 | 4,096 | 2.65e−6× | 1.37e−4× |
| Room camera 138, row 2209 | 16 | 1,539 | 1.11e−7× | 9.15e−5× |

The ratios express the maximum component error divided by its frozen tolerance. The v3 Kitchen row exceeded the same reference tolerance at 13.68× for loss and 9,331.82× for signed. Both v4 outputs preserved the exact original rendered frame, all four non-mean gradients, and every unselected mean gradient. Each selected row matched the byte representation of the integrated direct output. All fixed-input finite differences met the predeclared convergence gate.

The pure FP64 forward comparison remains separate. Its Kitchen signed ratio was 64.06×. The claim covers the integrated backward on two frozen camera states. The workers used retained native arrays and performed no image pixel reads or optimizer updates.

All four GPU admission readings were 0% under the shared 15% ceiling. The independent CPU audit reopened both native archives, authenticated 50 frozen source files, verified exact gradient and RGB parity, and recalculated every reported tolerance ratio. The native qualification source is the [frozen GitHub commit](https://github.com/KingdomDesignsConsulting/splat-apple/commit/91abcaaa04d6825d8347929dd4488edc96aab3b5).

[Contract](PHASE375_INTEGRATED_DIRECTIONAL_VJP_CONTRACT.md) · [Source-safe readback](phase375_integrated_directional_vjp_readback.json)
