# Phase 413 · Room fixed-filter recovery

Continuous Room training and cold continuation matched the 19-field step-241 checkpoint and corrected preview. [Frozen gates and reproduction](PHASE413_ROOM_FILTER_CONTRACT.md)

The 241-step run and the 124 updates after the Phase 388 prefix each used both fixed axes and subgroup tiles every step. Exposure order, directional and pullback traces, nine signed samples of seven outputs, and edits at 120 and 240 matched. The checkpoint SHA-256 was f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518. The separately admitted preview reproduced the frame, RGB and PNG. Independent audit log SHA-256 b79fd5dced81d18e8e7a2a041a4f76512b01b6a6f9a85c21169369dcd93669ab.

The first 084259 attempt was incomplete. All 12 utilization readings exceeded 15% (19, 20, 20, 93, 93, 93, 100, 97, 94, 95, 94, 91). Zero workers launched and the lease closed. Retained phase413-room-20261214-084259.json SHA-256 08f4de517533c00ca99d4fcdb70a5de9840b80392d0320a148f3703779b31052 and log 6df7d269ba90aff447fb26504c83c0596735b5d01e953ed79b0b1ee8cb3d7c70. The earlier 082600 mock used a stale stub. The corrected 084209 CPU smoke exercised all three jobs and rejected a missing axis.

## Evidence

Frozen source 8220c019345707bf8714bd92d805977bba8a25cc. Use the private results/phase291-320 collection, supervisor phase413-room-20261214-084636.json and adjacent artifacts. The M4 has 24 GiB of unified memory, macOS 26.7.3 arm64, Python 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0.

| Private record | SHA-256 |
| --- | --- |
| CPU preflight | a6049252c4e32e2da3cf0b46aaf6eed816d173b76bf26dd231df3ef7caf90abf |
| Supervisor | b7ce2534376a18149eaf3d98021769e68fc9c0e9f909c0b0d049699f21b30488 |
| Command script | cb84b5f2e2e710472f3f821555a0647bf933a07eee407a709ee3d4663fd50b58 |
| Log | 18cd6828e7a9afa51cfee3a85c4ac47c3103fc0603b42828f864c722ed1dc5e5 |
| Manifest | b72158a34198cc5b5a925071a5d12b2d5cd97a3cae910901e8fd8ba416f57d12 |
| Runtime inventory | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

136 sources. 3 fresh worker(s), zero reuse. Admission readings by worker in percent were 20/19/0/8, 9/11, 9/19/19/22/24/9/24/13/18/0/9. Free memory at admission in percent was 59/59/60. Minimum recorded free memory 55%. Largest recorded active plus cache 2,251,708,109 bytes. Thermal checks and four-second settling retained. Lease owner closed. No production default change or public artifact distribution.

## Decision

Build an isolated private development wheel for CPU verification. Room quality remains blocked at 14/15 development poses. All 41 final views remain sealed.
