# Phases 674–700 · Living Room engineering campaign

The campaign retained the exact Phase 673 localization and RC5 release checkpoints. All 27 numbered phases have discrete recorded outcomes. Geometry, appearance and independent qualification worked in parallel. CPU-only work did not require a GPU lease. The native tests used the existing shared admission and release protocol.

## Localization · Phases 674–682

The existing map was expanded for localization only with 20,215 geometrically supported landmarks from the verified full-world reconstruction, including 6,019 bridge-only points. The 70,582 original world points and original 250 camera transforms were preserved byte-for-byte. The original-world matcher qualified 10/12 training controls, with a recovered known pose supported by 53 inliers including four added-world points. Its held-out retest improved maximum valid inliers across the 20 unlocalized samples from 33 to 40, below the frozen 50-inlier requirement. Seven targets reached fifty candidate pairs in both comparisons; none reached the geometric gate. The subsequent point-level matcher retained ten known poses and fell short of its eleven-control gate, so it did not retest the flythrough. All four accepted evaluation poses remain fixed.

## Appearance · Phases 683–690

The archived 147,442-splat fit reproduced exactly. Of four incremental refinement arms, the frozen development selector chose full color/opacity/covariance refinement using 640 × 360 training renders. All 96 incremental refinement images were disjoint from the 16 development and eight confirmation images. These original images were used by the pre-existing fit; they are incremental-training controls. The selected 147,442-splat PLY preserved every position and camera pose and passed numerical safety and export roundtrip. Locked confirmation improved by 0.79103 dB and an independent eight-view training comparison improved by 0.48487 dB.

## Qualification and private release · Phases 691–700

Independent reviewers verified historical custody, geometry conclusions, candidate fields and fit confirmation. All eight previous Build versions and 102 non-Finder files were preserved. The separately staged RC6 package updates only the Living Room model, its embedded asset pin and bundle build number. The Room and Kitchen assets, Living Room cameras, renderer source, navigation and resolution controls were preserved. Staging recovered from a compiler default-cache permission failure using a private writable cache. Real host attestation was performed after the initial sandbox-blocked CPU probe. Signed package, relocated entry, navigation, and parser rejection tests passed.

The guarded Living Room 720p offscreen benchmark passed at 313.700 FPS (p95 4.567 ms), then released the GPU. The displayed tour first closed without a worker due to GPU utilization and passed its permitted retry following two 15% readings. The display counts and rates were independently reconstructed from native presentation timestamps.

| Native 720p display tour | Presented | Displayed FPS |
| --- | ---: | ---: |
| Room | 119/120 | 29.8058 |
| Kitchen | 120/120 | 29.5210 |
| Living Room | 120/120 | 29.7522 |

The frozen candidate was selected before the final paired comparison on the four already-localized flythrough samples. The old fit exactly reproduced its Phase 670 paired metrics and render bytes. The new fit passed the predeclared PSNR, SSIM and occupancy thresholds. No new training updates or video decoding entered this comparison. The other twenty samples lack qualified camera poses.

| Four fixed flythrough samples, CPU 640 × 360 | RC5 | RC6 |
| --- | ---: | ---: |
| Pooled PSNR | 14.73861 dB | 15.30128 dB |
| Mean SSIM | 0.533164 | 0.545042 |
| Half-alpha coverage | 90.9709% | 92.3644% |

The private `0.66-rc6-preview` was installed side-by-side in Build after exact staged, paired, signature, entry and native release checks. All eight previous builds were revalidated after installation. No public release or default changes were made. Source blur and incomplete coverage remain visible. Further localization work must address the unresolved reliable landmark support and anchor gap.

## Receipt fingerprints

| Phase | SHA-256 or source-only qualification |
| --- | --- |
| 674 | `b93ca2b8611f90628d00c71162c9bc6477f32ce491bdbd3cd42e6cfd2f522ae6` |
| 675 | `84cdd44af385916ffb134e8394d9088b5e0824c8fac5fbf256d4bdf31dea637a` |
| 676 | `84cdd44af385916ffb134e8394d9088b5e0824c8fac5fbf256d4bdf31dea637a` |
| 677 | `6041cec2c6623a2af923a3c1083dace43bc40c0d797e4dbb92e3b382ba97f1e4` |
| 678 | `f01105e881817f65697b6f2a56502594abc1da1c169919781eabeb8019f1bba7` |
| 679 | `448f7cb88e09b109f8b749f4b3a9627df918cb52e33a188320fc53ab712ea902` |
| 680 | Source review at `495660b93ab58f63b413d284b90bfcb3f0efa7a5` |
| 681 | `de39e09df28cbf93012241671ffff4bc8e24bdf93a1f59e1fb684ee0791c3957` |
| 682 | `7bbb546768aeedf73da9b4cf0cca6c5e023f17622e50af02255875978f639535` |
| 683 | `c08f6905a2e9893092ac83bc47ee463ffe3b9cf08ae8e5a214ff7f529138f7bb` |
| 684 | `40ddb7c17e60de3aec6175875f0c84730da4d3fdb066d939faa2438501cf9a62` |
| 685 | `99e7d16e93c175b2180594a3f881d9b66bd7ff71b15d2e5ee3f5ac04ba62250e` |
| 686 | `e60c7b011def499b77e5a5aff2efd9c1fd585bf5aab6775c7eee32849d3ce178` |
| 687 | `7719bd850dc428dbd861875fc4c49b883ce005ed2f4eb4f4706413574a75ef50` |
| 688 | `d852314273dff295e98ca64233bac14fbdbbf1b4e1fa1441fd98f38fdc085939` |
| 689 | `912a71b36da2875bb601c83de4221f88f71f8f7d69e446ca96b039a139bb8a5a` |
| 690 | `866c21930980d2e2ea6f952d520da9f4a3c8224f4c227c999dc7e1a149b46e6c` |
| 691 | `81bce806042021fdf238231a03e1f1268af88a576a5f388fd92562e48cc8cdbc` |
| 692 | `287cc33fd694753041b828cc65e76c99923e68bd53e27b621762792abcccdbcf` |
| 693 | `67c809e59d535a596761d531015fe6ced7d4990bd9fd2d321950dc1cebc6dd07` |
| 694 | `8c71bcd0e01358e20cdcf9c721b1314d3039fa1719902012cead8caebcb6de6e` |
| 695 | `4ab1f12ecaa11e45f3649e63f776f9d9f3561f7c0eca6363f9536d0fd2c61c87` |
| 696 | `53485c3387f14e8b47823f047a3aae4802d730a07da12a945f4163622256e4af` |
| 697 | `c59c9cc706c9d72bd69755cb64e6f4591a6b2038850ee0484ab8082b8bbdd384` |
| 698 | `29276f8d076fdab88e9c061ef7f7676bbea2a0a102eb6f3fb501e97cecad5504` |
| 699 | `57bcbc739c9195e1ed8075dc52649464c89c4453f5202b30f28727b261a37854` |
| 700 | `a03fd0f1ed1bc95bd837822b899dee6c64c229d5d58c695efc01dde49315b025` |

Additional release receipts:

- Native benchmark `63fccf84f700187a9ce5cc2ed6894555e422c359efc951989d6fab820e1ce303`.
- Native tour passed worker `a2ba362f057f821ad7ca9cc02d691d7f2c4983b8a7ffae5191a2e36ae8ad4357`.
- Final paired appearance `0fdca8a8ac5bc4cd0b25e7105a6a25c4cf2acfacdf91abad4c9e152af218f560`.
- Exact private PLY `40c5982194e51c5ee0e373e3a521626ac444fbcd8dbc52a05b4b5b56c3a1db64`.
- Qualified RC6 model `66b0b68d640c91ef5506edd2f97b655692db83ca7ab996691ea24e0adaac49c8`.

Personal footage, detailed local receipts, and the Build application remain private.

## Phase outcomes

- **674 · PASS · METADATA AUDIT.** Independently traced the remaining twenty rejected samples to candidate and inlier scarcity. Thirteen never supplied fifty pairs; all twenty lacked fifty inliers. Six previous qualified auxiliary anchors could not transfer sufficient support.
- **675 · PASS · WORLD-ATLAS AUDIT.** Verified 20,215 additional geometrically supported original-world landmarks, including 6,019 bridge-only; 83,637 observations across the connected reference set. Old 70,582 coordinates remain exact.
- **676 · PASS · SOURCE AND MAP ADMISSION.** Frozen full-world matcher consumed the audited additional-landmark index. Independently verified exact original transforms, original-world descriptor linkage, and the additional-point and known-truth gates.
- **677 · PASS · ADDITIONAL LANDMARK TRAIN GATE.** Ten of twelve controls passed, preserving nine. The recovered known pose had 53 inliers, four using additional world-point IDs, 3.1813 px p95 and 51/53 exact full-map track identities.
- **678 · COMPLETE · NO NEW FLYTHROUGH POSES.** Ran the frozen full-world matcher on all twenty missing samples. Maximum inliers increased from 33 to 40, but zero new poses qualified. Four prior poses preserved.
- **679 · PASS · SUPPORT COMPARISON.** Independent paired metadata comparison confirmed positive additional-world candidate support in 19/20 targets. Maximum candidate/inlier counts increased to 122/40; seven targets in each arm had fifty candidate pairs and none qualified.
- **680 · PASS · SOURCE QUALIFICATION.** Full-world point-level matcher passed independent source, coordinate, exact ten baseline and truth-gate review; retained original world/poses and requires eleven accepted controls.
- **681 · COMPLETE · POINT-LEVEL GATE HELD.** Ten prequalified controls reproduced; no added control reached the unchanged gate of eleven. Highest support for remaining controls was 32 and 22 inliers. No heldout retest.
- **682 · PASS · LOCALIZATION CAMPAIGN DISPOSITION.** Revalidated all campaign evidence, both full and trim maps, additional index, Phase665 fit/seed/cameras, exact four prior poses/scores, and RC5 signature. New point-level gate held.
- **683 · PASS · TRAIN APPEARANCE BASELINE.** Sixteen fixed original training comparisons measured 14.2363 dB at 384×216 and 12.8516 dB at 640×360. Ninety-six refinement and eight locked confirmation views fixed.
- **684 · PASS · EXACT CPU REPLAY.** Reproduced all 147,442 Phase665 splat records byte for byte with the historical training packet and learner.
- **685 · PASS · RGB-ONLY TRAIN ARM.** RGB-only refinement improved fixed 640×360 train-development PSNR from 12.85162 to 12.96709 dB; 137,610 RGB rows changed, with position, opacity, and covariance exact.
- **686 · PASS · FULL LOW-RES TRAIN ARM.** Conservative RGB, opacity and covariance refinement improved 640×360 train-development PSNR to 13.13952 dB with exact positions and positive-definite covariance.
- **687 · PASS · HIGH-RES TRAIN ARM.** Fixed high-resolution fitting improved 640×360 development PSNR to 13.412006 dB and SSIM to .528688, preserving original positions and SPD.
- **688 · PASS · ROBUST TRAIN ARM.** Robust high-resolution refinement reached 13.326016 dB on the fixed train-development views while preserving original positions and SPD.
- **689 · PASS · PRIVATE PLY EXPORT.** Fixed development ranking chose 687 and exported an independently roundtrippable 147,442-splat PLY preserving positions; exact candidate model and export hashes recorded.
- **690 · PASS · LOCKED TRAIN CONFIRMATION.** Eight reserved incremental-training controls improved PSNR from 16.70960 to 17.50063 dB (+.79103), SSIM .58419 to .59845 and visibility .89771 to .91263. Prior P665 trained on these images; no heldout claim.
- **691 · PASS · BASELINE CUSTODY.** Independently pinned previous map, fit, four accepted poses, their render outputs and both RC5 Living Room assets without opening evaluation images.
- **692 · PASS · INDEPENDENT LOCALIZATION AUDIT.** Recomputed exact 12 geometry receipts, controls, full atlas comparisons and fixed 4/24 closure; no additional test beyond qualified run.
- **693 · PASS · INDEPENDENT MODEL AUDIT.** Recomputed all eight appearance receipts and selection. All positions and cameras exact; all covariance eigenvalues positive; PLY independently roundtripped, and confirmation aggregates replicated.
- **694 · PASS · INDEPENDENT RENDER REGRESSION.** Eight different original controls excluded from incremental fitting improved 640×360 pooled PSNR from 13.75694 to 14.24180 dB, SSIM .551421 to .570170 and coverage .827965 to .852081.
- **695 · PASS · HISTORICAL APP INTEGRITY.** Eight installed historical previews, 102 non-Finder files and all strict deep signatures verified unchanged against sealed manifests.
- **696 · PASS · INPUT NEGATIVES.** Relocated signed RC5 positive verification and ten expected input rejections passed. Installed assets unchanged; no GPU.
- **697 · PASS · SIGNED STAGED PACKAGE.** Staged signed build 700, exactly updated Living Room model/pin and version. Clean verify/navigation and eight negatives passed; initial compiler cache failure recovered with a writable cache.
- **698 · PASS · RELOCATED CANDIDATE.** Independent space-containing relocation verified signed three-scene entry, navigation, ten expected rejects and recovered verification; all installed and staged file bytes preserved.
- **699 · PASS · GUARDED NATIVE QUALIFICATION.** 720p Living Room offscreen benchmark and actual 3-scene displayed tour pass. First tour admission closed with zero workers due to GPU busy; retry admitted 15/15%, all leases closed. Room 29.8058, Kitchen 29.5210, Living Room 29.7522 FPS.
- **700 · PASS · QUALIFIED PRIVATE RC6 PREVIEW.** Four fixed matched flythrough views improved paired old fit to candidate PSNR 14.73861→15.30128 dB and SSIM .533164→.545042, with prior scores exactly reproduced. Installed private RC6 side-by-side after independent native and image evidence, preserving eight earlier builds.
