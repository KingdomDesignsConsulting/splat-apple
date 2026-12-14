import SwiftUI
import AppKit

@main
struct SplatApple {
    @MainActor static func main() {
        let args = CommandLine.arguments
        if args.count > 1 && args[1].hasPrefix("--") {
            if ["--render", "--preflight"].contains(args[1]) {
                guard args.count == 4 else { exit(64) }
                do {
                    let library = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Library")
                    let frames = try Frame.load(library)
                    guard let anchor = frames.first(where: { $0.record.key == args[2] }) else { exit(64) }
                    let output = URL(fileURLWithPath: args[3], isDirectory: true)
                    if let rendered = try render(anchor.record, output: output, live: args[1] == "--render") {
                        _ = NSApplication.shared
                        try displayFrame(rendered)
                    }
                } catch {
                    print("Renderer verification failed: \(error)")
                    exit(1)
                }
                return
            }
            guard args.count == 3, ["--verify", "--display-test"].contains(args[1]) else { exit(64) }
            do {
                let frames = try Frame.load(URL(fileURLWithPath: args[2], isDirectory: true))
                if args[1] == "--display-test" {
                    _ = NSApplication.shared
                    try displayTest(frames)
                }
                print("Verified \(frames.count) frames")
            } catch {
                print("Verification failed: \(error)")
                exit(1)
            }
            return
        }
        Workbench.main()
    }
}

struct Workbench: App {
    var body: some Scene {
        Window("Splat Apple", id: "viewer") {
            Viewer().preferredColorScheme(.dark)
        }.defaultSize(width: 1100, height: 740)
    }
}

struct CanvasView: NSViewRepresentable {
    let image: CGImage
    let zoom: CGFloat
    func makeNSView(context: Context) -> FrameView { FrameView() }
    func updateNSView(_ view: FrameView, context: Context) { view.zoom = zoom; view.image = image }
}

struct Viewer: View {
    @State private var frames: [Frame] = []
    @State private var failed = false

    var body: some View {
        Group {
            if !frames.isEmpty {
                Browser(frames: frames)
            } else if failed {
                ContentUnavailableView("Library verification failed", systemImage: "lock.trianglebadge.exclamationmark",
                    description: Text("Restore the original Library folder beside Splat Apple."))
            } else {
                ProgressView("Verifying checkpoints and previews…")
            }
        }
        .frame(minWidth: 820, minHeight: 540)
        .task {
            let root = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Library")
            do { frames = try Frame.load(root) }
            catch { failed = true }
        }
    }
}
