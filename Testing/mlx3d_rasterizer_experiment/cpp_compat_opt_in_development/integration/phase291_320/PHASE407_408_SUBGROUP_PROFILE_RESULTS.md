# Phases 407–408 · Loss leads both scenes after subgroup qualification

The lead accepted independent review of the [frozen checkout profiles](PHASE407_408_SUBGROUP_PROFILE_CONTRACT.md) at 3bad07ccb5877215a27a73c24d7d3621feb76cbf. The two fresh jobs followed [three incomplete admissions](PHASE407_ADMISSION_READBACK.md). No prior worker evidence was reused as a new measurement.

On M4 24 GiB, macOS 26.7.3 arm64, CPython 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0, the two Phase 383 states per scene matched the archived loss, RGB, five gradients, detached cotangent and all 19 checkpoint fields. Eight complete endpoint files matched. Each worker recorded 42 calls to the subgroup kernel factory. Kitchen seed 36901 and Room seed 38001 are fixed-state controls, separate from the installed seed 20403 trajectory.

| Scene and state | Full median / p90 ms | Loss and image VJP median / p90 ms | Raster backward median / p90 ms |
| --- | ---: | ---: | ---: |
| Kitchen active | 66.156 / 67.918 | 30.266 / 30.393 | 22.400 / 22.605 |
| Kitchen ordinary | 65.920 / 66.603 | 30.273 / 30.650 | 25.039 / 26.178 |
| Room active | 23.188 / 24.805 | 11.857 / 12.102 | 4.739 / 4.985 |
| Room ordinary | 16.828 / 18.001 | 9.802 / 9.882 | 2.662 / 2.806 |

P407-R independently recomputed all clocks and routing. Loss and image VJP led both eligible states in each scene. The 12 synchronized complete samples and five fenced diagnostics per state use different clocks. Fenced spans can overlap. Historical Phase 398 and paired 401–402 controls are context only. These profiles establish no new speed ratio.

Screen a fixed 11-tap forward filter while keeping the compact three-lane input pullback. This targets convolution work directly, distinct from the failed Phase 395 repacking change. Require synthetic exactness before full-step comparison.

### Phase 407 · phase407-kitchen-20261214-075803

Admission readings in percent were 5, 6. Free memory was 55% at admission and at least 53% across host samples. Peak sampled active plus cache was 656,121,328 bytes. 80 sources, one fresh worker, no reuse, lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | c8d3f2420c675e5de59d15bdf868e059ac70cbda29e0c06b68301ef3a46a8ed6 |
| Log | e7c8a1abc3db0b099c937459fcabb91976a5b875e1bbf47dca78d2fd6708bf75 |
| Command script | 01f1d43f11ac52007287abe2576a46e0e956c60aca23caa2668922578ed2ff56 |
| Manifest | 2d08a251b664ad9b558749285d11baf481a10addf3344be4c7c8575dd88267b8 |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### Phase 408 · phase408-room-20261214-075803

Admission readings in percent were 6, 8. Free memory was 56% at admission and at least 50% across host samples. Peak sampled active plus cache was 143,061,078 bytes. 80 sources, one fresh worker, no reuse, lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 6ce0b198db7160f1c88f87375877116bcc766a78a689bf88b73ee085fcd242bf |
| Log | 5c69f58a6fb69cee8c86027b0681d9f3fc7bac4372c9022a8e04c55d2c7f09c3 |
| Command script | c5dbeadeec4a2d9f804c78346b2c71717cc12ac3707f4087d215af4bd7e5fe86 |
| Manifest | 986614a42dab5390fbe5e393ab19108743004f60f7eff5e69a0ca694cb7e6c7f |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |
