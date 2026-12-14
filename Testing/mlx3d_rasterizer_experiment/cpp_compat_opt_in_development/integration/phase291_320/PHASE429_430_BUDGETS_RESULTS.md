# Phases 429–430 · Common budgets and threshold sensitivity

[Frozen diagnostics](PHASE426_430_KITCHEN_QUALITY_CONTRACT.md) at a4f642958cf9daa55fcf107c2d5bb81345462d9f. Independent CPU readback of the [20402](PHASE427_KITCHEN_CLOCK_RESULTS.md) and [20403](PHASE428_KITCHEN_CLOCK_RESULTS.md) chains. No images opened. Each cell spans three pairs. Use the last archived state reached by the indicated fraction of the shorter grid endpoint time. Differences are fixed minus compact. The comparison has 60-step resolution.

| Seed | Budget % | PSNR difference (dB) | SSIM difference |
| --- | ---: | ---: | ---: |
| 20402 | 25 | 0.000000 to 1.472011 | 0.000000 to 0.011248 |
| 20402 | 50 | 0.000000 to 0.327131 | -0.005646 to 0.000000 |
| 20402 | 75 | 0.357518 to 0.628224 | 0.004437 to 0.012945 |
| 20402 | 100 | 0.399216 to 0.538404 | 0.000199 to 0.004246 |
| 20403 | 25 | 0.000000 to 1.029018 | 0.000000 to 0.005501 |
| 20403 | 50 | 0.000000 to 0.379206 | -0.003023 to 0.000000 |
| 20403 | 75 | 0.332453 to 0.466004 | 0.006733 to 0.011652 |
| 20403 | 100 | 0.247613 to 0.327503 | 0.002013 to 0.006106 |

Across 24 comparisons PSNR rose 20 times and tied four times. At the common endpoints the fixed route was 120–180 steps ahead, with higher PSNR and SSIM in all six comparisons. Four half-budget comparisons lost SSIM. Equal-step checkpoints were identical.

Phase 430 used all 12 development scores and each single omission separately at three thresholds. At +2.5103 dB all 26 subsets crossed at 180. At +3.5103 all crossed at 300. At +3.0103, all 13 subsets on 20402 and eight on 20403 crossed at 240. Five 20403 omissions crossed at 300. Require the corresponding initial SSIM each time. These observations are correlated. Neither alternate thresholds nor omission results override timing spread.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase429-quality-20261214-094432.json | e95ea792aa71b663d2e5efd75f445fc0c553894279a04a98aa916d787b37cb5c | 143dbc1920d10cc3ab97a20228652d598f28bd703261ea74d270374affb337c6 | be47c77ee15ca0d8b25ced8035983ee93a7d9f32dd484475be363a1552e6985e |
| phase430-quality-20261214-094433.json | b4da7f6888cfb4dfdb2f530c25b4366eb5f7eb0f29a2e6060be9e35141001095 | ade7cbe3955d20bd2144ea284d86a0adcfa0d8d668452ba44561a053b46495bd | 1b61b6d9954eaa8e26798fbd28ea0cb9ff53c74a3584f0b5815431f42760517f |


## Decisions

- 429 · DIAGNOSTIC PASS. Retain all common-budget differences, including four lower halfway SSIM values.
- 430 · DIAGNOSTIC PASS. Keep the original threshold. Neither seed qualified a speed claim.
