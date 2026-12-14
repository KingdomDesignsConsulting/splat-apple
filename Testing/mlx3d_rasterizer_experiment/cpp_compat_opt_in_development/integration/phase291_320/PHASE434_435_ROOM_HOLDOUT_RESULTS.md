# Phases 434–435 · Disjoint training cameras for Room

[Frozen method](PHASE434_435_ROOM_HOLDOUT_CONTRACT.md) at e6d5e287f6f64810f9574ee38e6eef9e546986b3. These independent CPU tests ran in gaps in the quality campaign using the Phase 431 CPU environment. The original 251 cameras were split into 239 sources and 12 training witnesses. No development or final images, fresh descriptor extraction, refitting on withheld observations, map writes or pose scoring.

Phase 434 fit 32,610 of 32,945 source components after exclusions. Of 514 new midpoint projections, 111 fell outside cell 15, with four qualifying cells after combining with the original evidence. This was an upper bound before corroboration.

Phase 435 found that 32,605 fits lacked a direct withheld match. Of five matched components, three failed the unchanged geometry checks. The remaining two observations came from one camera. Neither track validated at the midpoint. The gain there was zero and only one cell met the minimum. Independent readback verified the exclusions, earlier receipt, withheld observation counts and unchanged grid. Do not interpret projected source coverage as successful localization.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase434-room-geometry-20261214-093203.json | 1c231da6a7fedc2640def6ff22aa53f049b20a656520ae3318b042a9048325e1 | f417af8c0d149b089c4cede5c245bcf9d21f7c5d0f788f0de94e5007aaf17907 | 14a0edbbde26c8e8d8b8782c17edef9f1589b23601542fdb70f555d21451bee9 |
| phase435-room-geometry-20261214-093449.json | dc3e6a0d1ca049c96ba686479215f41e3961d165ce23a6266b32a8f8a4c0354e | 2992c71ddb9f360d48453da6c7c3c1996a62557d61204ef27772d993239471d8 | da785b2a20a4f5738c5cbe33e140269d48de92375e441b624362f52ebe878cba |


## Decisions

- 434 · SOURCE SCREEN PASS. Test the optimistic bound against the 12 reserved training cameras.
- 435 · INSUFFICIENT. No additional validated midpoint tracks. Preserve the map and withhold development scoring.
