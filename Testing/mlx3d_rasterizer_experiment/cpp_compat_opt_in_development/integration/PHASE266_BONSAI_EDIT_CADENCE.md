# Phase 266 Bonsai edit cadence

Two independent Bonsai blocks compared the frozen Phase 230 objective under three population schedules. Every policy scheduled a total spend of 640 potential additions at 600 steps. Actual additions could be smaller because of eligibility and capacity. All cases started with 4,096 Gaussians at 256×192 and the same initial parameters, cameras and images within their block.

| Block | Cadence | Final held PSNR | Final held SSIM | Observed 12.938 dB, s | Population |
|---|---|---:|---:|---:|---:|
| 0 | phase260 | 12.855 | 0.36144 | 4.137 | 4227 |
| 0 | small-frequent | 13.254 | 0.36868 | 3.984 | 4198 |
| 0 | larger-spaced | 13.271 | 0.36109 | 4.157 | 4206 |
| 1 | small-frequent | 13.508 | 0.36246 | 5.159 | 4186 |
| 1 | larger-spaced | 12.806 | 0.35331 | 4.133 | 4237 |
| 1 | phase260 | 13.547 | 0.36347 | 4.035 | 4178 |

The 60-step small edits improved both endpoint metrics in block 0 and took longer to reach 12.938 dB in block 1. Larger spaced edits reached the lower 12.5 dB threshold earlier in both blocks but lost substantial endpoint quality in block 1. Retain the original cadence. The 30-step quality samples give observed upper bounds. These experiments use development evaluation views.

All six workers finished. Peak admitted utilization was 26% and minimum free memory was 74%.

[Worker audit](qualification_evidence/phase261_290/phase266-audit.json)
