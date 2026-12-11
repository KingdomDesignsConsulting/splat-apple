# Phase 403 first-attempt readback

The supervisor admitted at 0% and 9%. Its worker stopped before spawning the prepared training CLI because the wrapper omitted the `Path` import. Zero training workers verified and the lease closed.

The correction adds the missing import. All three Python sources passed unresolved-name checking. A fresh CPU preflight verified the six-job matrix. Mocked fresh, cold-resume and public-preview worker dispatches passed against archived file scaffolding. All six native workers will start fresh under the unchanged protocol.

| Private evidence | SHA-256 |
| --- | --- |
| Stopped supervisor | `74d3fd1f05b6cefbb2a49ab54a9643d10d5aac0c2507e49a7ac7c850cc855748` |
| Supervisor log | `9c2094d4024d7c02e70d389bce19fc282299fc8e6a0db5dfeec85748ae9c20f0` |
| Worker log | `37a75ab1d6faf6a4f95e5d16943201f5e48b298e8bb8e3d2ae4b154b2849155a` |
| Corrected source | `15588b545b0083927694794c914c8a7070bf44cdac0d03d558c687302088bebf` |
| Corrected CPU preflight | `bd09bf324edd91929c90643a68377c6214d60533f060e20429a69ca2b64ccdfc` |

[Unchanged contract](PHASE403_KITCHEN_SUSTAINED_TILES_CONTRACT.md)
