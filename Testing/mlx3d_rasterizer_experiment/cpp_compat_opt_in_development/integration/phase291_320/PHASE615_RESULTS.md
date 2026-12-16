# Phase 615 · Visible contribution audit

Keep the 350,000-row parent assets fixed. Trace front-to-back continuous compositing weights alongside the exact byte-rounded RGB replay from the Phase 614 CPU compositor at 1024 × 576. The four query cameras are the Phase 611 and 612 training anchors. The historical moved rows came from Phase 614, whose eight scoring cameras are separate. No new outputs from the native renderer are used in this audit.

Rank residuals separately in each of ten target-gradient bins. Compare the highest and lowest fifths within each bin. Report shell share of visible mass, pixels with less than 95% accumulated alpha, and the historical moved rows' mean share of visible mass. Alpha weight reflects visibility and opacity. It cannot by itself assign image error to a primitive.

| View | Shell share, high / low | Pixels below 95% coverage, high / low | Historical move weights, all |
| --- | ---: | ---: | ---: |
| Room A | 22.22% / 3.68% | 6.88% / 0.28% | 0.074% |
| Room B | 13.91% / 2.10% | 13.31% / 0.67% | 0.120% |
| Kitchen A | 28.29% / 9.64% | 5.85% / 1.30% | 0.154% |
| Kitchen B | 14.93% / 5.22% | 14.30% / 2.35% | 0.171% |

The high-error group is less covered in all four images and takes only 0.129–0.201% of its visible weight from the historical moves. The integer box-boundary proxy is lower in three of four high-error groups. The proxy includes small untruncated splats and provides no causal test of clipping. The shell can appear where foreground coverage is weak. The evidence does not distinguish the contributions of color, geometry and coverage.

The replay was byte-exact on all four anchors. Independent review authenticated inputs, reconstructed residual strata and aggregate mass, and checked 112 individual rays. CPU wall time 8.32 s, peak RSS 699,285,504 B. Keep private maps and camera identifiers local. No raw, development, or final reads. Receipt bf5218d8045b6a07a5e7acd85c786732c0c682c082308f1aa71b5d4474f0d821. Reproduce with pinned [trace615.py](../../../../../Native/Flight/trace615.py) and [trace615.cpp](../../../../../Native/Flight/trace615.cpp).

## Decision

High-residual pixels draw markedly more weight from the synthetic background shell and have lower coverage at all four sampled anchors. Trace the shell’s visible color contribution first in a bounded, matched experiment.

## Native residual overlap

An additional spatial check matched signed Phase 612 1080p residuals to the Phase 615 CPU weight maps on the common grid. Control strata included target gradient decile, luminance and distance from the image border. The high-minus-low shell-weight differences were +2.68 and +10.23 percentage points in Room and +14.78 and +8.12 points in Kitchen. The high residual groups had more coverage gaps in all four cases. The weight maps still describe the CPU path and the localized Room alignment has a subpixel offset. This is spatial association, not native weight extraction or a causal test. Receipt c73596abba4b23b52ffc8cb960ff542ddca881210d87be1631cec6942324a20d.
