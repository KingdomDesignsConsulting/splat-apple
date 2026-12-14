# Splat Apple 0.6 · Build 550

Private M4 test build

Open Splat Apple.app in the private Build/0.6 folder. Keep Library beside it. The app starts inside Room. Drag in the scene to look around. Scroll forward slowly. Press R if you lose the scene.

## Move

- **W / S** — Forward and back
- **A / D** — Left and right
- **Q / E** — Down and up
- **Shift** — Move faster
- **Option** — Fine movement
- **, / .** — Decrease or increase travel speed

## Look

- **Drag** — Turn the camera
- **Pinch or − / +** — Change field of view
- **Space or O** — Toggle orbit about the view center
- **F** — Focus toward the scene
- **R** — Return to the starting view
- **[ / ]** — Previous or next captured camera
- **Option 1–9** — Save a view for this scene
- **1–9** — Recall a saved view

## Explore

Use the top bar to switch scenes, choose Fly or Orbit, or change between 720p and 360p. Changing scenes clears the current bookmarks. The lower resolution needs less GPU work. Idle means the camera has stopped and the viewer is conserving GPU time.

Press ⌘S to save a PNG under a new name. Use ? for help.

Both scenes are reconstructed from 255 training views each. The renderer has no collision geometry. Stay near the original camera paths for the most convincing result. Large moves can reveal gaps, floating fragments or blurry background regions. The viewer takes only its matching private scene files.

Keep this folder private. Locally signed and tested on M4. The 0.5 viewer and its older library remain separate.

[Plan](PLAN.md) · [Results and reproduction](RESULTS.md)
