# Phase 379 compact-list directional VJP results

The actual v4 renderer produced byte-identical RGB and all five world-gradient fields on the original and compact lists in Kitchen and Room, for both retained loss and signed cotangents. Every field was finite. The original arms reproduced the retained Phase 375 bytes. The directional replay received the expected lists and cotangents, and its masks and direct-world gradients were exact.

| Retained scene | Original interactions | Compact interactions | Selected directional rows | Exact RGB and all gradients |
| --- | ---: | ---: | --- | --- |
| Kitchen | 668,797 | 401,185 | 713 | Loss and signed |
| Room | 64,085 | 46,075 | 298, 2209 | Loss and signed |

The CPU readback reopened both native output archives and checked 46 source files against the frozen GitHub tree. GPU admission was 0% and 0% for each worker against the shared 15% threshold. The supervisor released the lease at 18:13:32 PST on December 9, 2026. Its report SHA-256 is `ee01e58411b6d8c98d1b780952260528849a14c4aee6981cc2d9e1b4ec979910`.

The gradient-equivalence finding applies to these two retained positions and their exact omission arrays. Phase 373's two-scene cost gate remains failed. This run made no timing measurements, read zero source images or prepared target pixels, and performed zero optimizer updates.

- [Frozen source](https://github.com/KingdomDesignsConsulting/splat-apple/tree/b4473768e7121dc2649a84207fef6d92186eaa6c)
- [Experiment contract](PHASE379_COMPACT_DIRECTIONAL_VJP_CONTRACT.md)
- [CPU preflight](phase379_compact_directional_cpu_preflight.json)
- [Native evidence readback](phase379_compact_directional_native_readback.json)
