# Phase 397 Room rank-300 one-hop feasibility results

**Insufficient distributed training support.** The independently frozen one-hop expansion improved the number of geometrically valid tracks, and missed both off-cell criteria. Room remains at 14 of 15 accepted development poses. Rank 300's development image and pose were outside this CPU test.

| Training-only metric | Strong-edge comparator | One-hop expansion |
| --- | ---: | ---: |
| Accepted unique multiview tracks | 14 | 103 |
| Inside independent bracket raster | 10 | 46 |
| Outside dominant bottom-right cell | 1 | 14 |
| Non-dominant cells with five or more tracks | 0 | 1 |

The gain of 13 off-cell tracks missed the frozen requirement of 15. The three non-dominant occupied cells contained 9, 2 and 3 tracks. One cell met the minimum of five, short of the required three. The expanded graph produced 543 unambiguous components with at least three training cameras and rejected two conflicting components. Of the unambiguous components, 440 failed depth or training-camera reprojection checks.

The native CPU fit took 3.63 seconds on the host. The optional niceness setting was denied, so it ran at its inherited priority. Original sparse map and SQLite identities were reverified, no image pixels were read in any role and no baseline or replacement map was written. Projection here estimates training-geometry support only.

**Decision.** Close this one-hop variant. Continue to require 15 independently accepted development poses before assembling targets or scoring Room. Consider a new map experiment only with a materially different mechanism for spatial support and separate provenance. All 41 final views remain sealed.

| Evidence | SHA-256 |
| --- | --- |
| Private CPU feasibility receipt | `e153bea72d1bc1c1a73cdd91c3413bd4ee3c29303d986cb964fc6b9285b4b76f` |
| Private CPU log | `0c51c81d481b29230cecbd30edb30807003319f291c3edd757c16abeb0c496c6` |

[Frozen feasibility protocol](PHASE397_ROOM_RANK300_ONE_HOP_FEASIBILITY_CONTRACT.md) · [Phase 396 localization result](PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md)
