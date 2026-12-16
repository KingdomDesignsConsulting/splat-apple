# Phases 659–660 · Initial Living Room model and flythrough outcome

Build an initial partial splat from the selected 79-camera, 7,846-landmark training map. Authenticate the camera, image and point files, and the unchanged training photo manifest. The first loader refused a per-landmark same-image repeat. The existing track reader deduplicates these observations by landmark and image. A revised loader retained reciprocal validation and the requirement for at least two distinct cameras per landmark. The accepted map has 31,265 unique image-to-landmark pairs, 180 duplicate same-image observations removed, and zero singleton tracks. All 79 selected cameras retain at least 31 landmarks.

Build 42,390 Gaussian splats consisting of the 7,846 sparse landmarks and 34,544 multiview-interpolated points. Fit appearance in a bounded single-threaded CPU pass using the 79 registered training photos only. Preserve all positions exactly, export standard binary Gaussian PLY and basic camera calibration data, and independently verify 17 finite fields per PLY record, RGB and alpha conversion, count and geometry identity. Program time 5.77 seconds, 216,793,088 B peak RSS. A train-only calibrated alternate map registered 80 images, but the extra view carried only 26 observations. It retained the same 79 well-supported cameras, slightly increased mean reprojection error, and has no justified component merge. Keep the original model. Calibrated comparison receipt `8d15818896ee2a23b04c509c3aa397b4013dc8b742431ba5bf1ca5521410a171`.

The first read-only held-out localization protocol used only references from the frozen map, and certified zero of 24 independently selected flight frames. One stricter correspondence-consensus alternate was frozen. Its own-query-excluded training replay sanity gate passed 9/12, with at least 96.19% exact inlier track agreement for the accepted controls. The independent flythrough retry still certified zero of 24, with the strongest candidate exceeding the 4-pixel reprojection limit. Keep both failures. No camera pose was forced through, no image quality score was produced, and the flythrough supplied zero training updates or geometry changes. A separate contact sheet illustrates four original training views. It shows incomplete coverage and blurred appearance, and does not substitute for a flythrough quality comparison.

The sparse map, checkpoint, media, photo identifiers, locations and absolute paths remain private. Provide the user with the portable partial PLY, its camera sidecar and the clearly labeled training contact sheet in the requested scene area. This model does not become a third production scene.

| Receipt | SHA-256 |
| --- | --- |
| Train-only fit | 048c773d06eb010672d21644f10b300ea382c86594e461ca2beb0f404233fe26 |
| Portable PLY | 2b732e6ae495201190baf1b80c7cddbc2aa7bd8864eacb6e193995ac52198aaa |
| Initial localization | 7470d9f19ab08a336a173792b6d75b1faedead82707bfb7b9b657252b5bebcfa |
| Consensus training validation | 0cacb61dee97f9278ac3b1ac3d8b1e1d6c05a254d2ecefed8e0f019de3d929b3 |
| Consensus held-out localization | fd74113fb9224f59224202976b17b35a3b08c894fe7898391d49d84e5f5240b4 |
| Initial held-out renderer disposition | 525d365b39594b1ef807f12e49a7f4a6dd2a3459c707c898b2a9eca8aacb9938 |
| Consensus held-out renderer disposition | b8f3260ec61fab037b7499b2717b20f2bbcdabf12e4df86eb1e68d4cdfd4a2de |
| Training contact sheet review | 84e5dc11cc3db93b3fdaaf51feaf9bccbf319106d8d1ca4f4424a3041e46f892 |

Code for the [bounded CPU model](../../../../../Native/Flight/living659.py), [read-only consensus localization](living659consensus.py), and [holdout rendering](../../../../../Native/Flight/living660.py).

## Phase outcomes

- **659 · PASS · PARTIAL CPU MODEL.** Fit and export a 42,390-splat model using 79 verified training-only cameras. A calibrated alternate did not broaden the usable subset.
- **660 · INCOMPLETE · HELD-OUT POSES.** Two frozen localization methods certified zero of 24 separate flythrough frames. Record coverage failure and retain private training-view illustrations without claiming held-out quality.
