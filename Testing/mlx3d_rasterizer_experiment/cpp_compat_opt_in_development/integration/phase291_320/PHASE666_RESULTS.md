# Phase 666 · Living Room free-flight preview

RC5 packages the exact 147,442-splat Living Room fit and 248 camera poses from Phase 665, with capture pose index 51 as its home view. Scene selection works from the toolbar, Scene menu and Tab. The app retains its 1080p, 720p and 360p controls; this new package was qualified at 720p. Room and Kitchen assets, their homes and the renderer were preserved. The model visibly retains source blur and incomplete coverage.

| Native 720p tour | Frames displayed | Displayed FPS |
| --- | ---: | ---: |
| Room | 119/120 | 29.7264 |
| Kitchen | 120/120 | 29.6727 |
| Living Room | 120/120 | 30.1032 |

The separate Living Room offscreen render benchmark exercised two exact anchors plus four moving captures without a display-rate claim. Elapsed presentation windows and monotone drawable timestamps determined the displayed rates above. Each GPU lease required two consecutive readings at or below 15%. Both admitted on readings of 8% and 9%, with the tour lease acquired 5.735 seconds after the benchmark lease released. No prior preview was replaced. Installation rechecked the signed app, both packaged entry points and all seven prior build inventories.

| Evidence | SHA-256 |
| --- | --- |
| Exact signed executable | `e3ecded3208557c3dafe40daf9ddb902de799ca6aa048bc09b6d7ab85ab7c9ed` |
| Staged package receipt | `b8c6c4e2ac2fce532615d073bb554c5d61eb16158806855ed2d8891119c05a86` |
| CPU evidence manifest | `2fb4b5e3553f1e5c3ba2663a3e51ca51ff3b9325dd94631a49f272efe89eae6f` |
| Living Room benchmark | `975de7a68c28ce441af488d25670537397c5bb6119b21f317dde09b81b49c984` |
| Three-scene native tour | `766a878cc121fa4cab31dd7bbdf576928eb9f0ec7c077b79944e4f74b1e73887` |
| Native tour worker and presentation evidence | `56b816546b887006e8d7e8efaefff5aee317662e5f3447c9751c37768bde0d1c` |
| Installed preview receipt | `8d750f701cf5ea79eaf2dd380c11cd7f15e0cf5035c6236e87e88cea54ef6ef0` |

The app, media, camera geometry, and detailed receipts stay private.

## Phase outcomes

- **666 · PASS · PRIVATE PREVIEW.** Installed private 0.66 RC5 preview with the expanded Living Room as the third free-flight scene. Signed package and navigation gates passed. Guarded 720p on-screen tour displayed 119/120 Room, 120/120 Kitchen and 120/120 Living Room frames. The two GPU leases closed and all seven prior builds were preserved.
