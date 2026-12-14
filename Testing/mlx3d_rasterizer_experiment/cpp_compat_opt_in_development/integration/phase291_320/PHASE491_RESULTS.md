# Phase 491 · Observer isolation and exact M4 replay

The [frozen method](PHASE491_493_CONTRACT.md) kept 468 and 475G immutable. The 468 observer executed already imported modules again as __main__. The new [491 observer](../run_phase491_room.py) uses each imported module’s public main once, verifies its source path and propagates return codes. Only the implicit-argv reference gets temporary argument substitution. No warning filters, package changes or training changes were introduced.

The original prefix, resume and preview each reproduced one reload warning. Direct validation returned the same results without warnings. The [five CPU tests](../test_phase491_observer.py) covered help, usage errors, old warnings, state restoration, control routing and failed calls. CPU regression log SHA-256 `461c7a10093afa37640af706b57a850810fe8738625adeab6945d743d2220ccc`. Legacy and clean validation log `b14fd87c04301d76aac19735674abe7fd1ae3b3b51c8d8607d95970a356d50f8`. Direct validation `7ebf4448c17a5d30ec98344d8459c3298b3d8abc2bfd04912a132760c00b28b0`.

| Fresh workflow | Training views | Endpoint | Updates including recovery | Peak sampled active + cache (bytes) | Preview interactions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repaired observer, directional v4 | 251 | 241 | 482 | 2,245,580,768 | 147,598 |
| Unchanged 475G, corrected v3 | 255 | 255 | 510 | 2,771,665,158 | 131,648 |

Four fresh workers per path ran the uninterrupted reference, independent prefix, cold recovery from 239 and preview. All 16 GPU confirmations measured 0%, both leases closed and all eight child logs were warning-free. Independent checks matched all 114 tensor checksums across six models and confirmed prefix and endpoint bytes, view order, edits, loss, preview descriptor, float pixels, PNG and RGB against each workflow’s own archive. These checks establish observer equivalence. MLX and MLX-Metal remain at 0.32.4. No other version was qualified.

## SHA-256 receipts

### 491 directional replay

- preflight `2798e439074a4be451143be46c4e9e2ef5ac1524a394018535f5915b325ac0ef`
- supervisor `1bef8353f14d738ef2316cacae9fef097c641c9653bcd6267f5c65ceb639d791`
- prefix `842a771a978496fc7ee0bca9d04a206477b16eb7a09da0eadec0293286d2d4b9`
- endpoint `f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518`
- descriptor `704c738cf5b2007d1136ff482ecfff77775a92323caf9531b1ba4e470ab45ea6`
- frame `ea1cd465e944953390186272e0908f98a631dc7397d23602920ceb0d34b5f108`
- PNG `e91db8fb7c07a3e49f65943551aa7d04904b3cabfd9c09303df6904731997422`
- RGB `d0aabe2bc1b7ca0f3809295aa3f0b3fb7e55c0b68a2eb23cf9e4ca20238de372`

### 475G regression

- preflight `b813f4a499edb00bb7220c64dbb59c5665fca41c845467b9cb676d66f93ab93c`
- supervisor `c39956025852d543f2da5948dcb81fcbd2d28bfaf34cc966770e6e921cb0c154`
- prefix `dfd2e4f40624f23afe601e8f5468661c15e25e88f458297144c65fda9aa28ee9`
- endpoint `3d2bc2445e73f087a725351f231e3893b06d1581e367627a3038f557d1f82569`
- descriptor `0c6f118c82deb28ccfc554ded90d9f96aef08f6fcccc0eea1110b31041c82407`
- frame `43c706254366328c64336f425fa4475f1a420c1e336b632ef43b0d648021519c`
- PNG `4e79bbe93ea783b316b5c0a3c05f5fdf2c4e22bd264c8b36464e594fdfa1f7eb`
- RGB `e5bcdbeb30b566bd8947bba5a09039b6396e7b440ac7c4efcd5f047d63e52c26`

## Reproduce

From Phases/active use the qualified splat_apple environment. Run test_phase491_observer.py with python -BE. Follow the [468 procedure](PHASE468_475_RESULTS.md) with run_phase491_room.py replacing the control runner and fresh output names. For the [475G regression](PHASE475E_G_RESULTS.md), retain the original pack and audit pins and supply a fresh CPU receipt. Require independent verification before each guarded native launch.

## Decisions

- 491 · PASS. Direct entry-point calls removed all three reload warnings. Both workflows reproduced their archived checkpoints and pixels. Keep the dependency pins.
