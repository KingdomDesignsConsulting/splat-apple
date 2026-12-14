import AppKit
import Metal

@main struct Flight {
    @MainActor static func main() {
        do {
            let args = Array(CommandLine.arguments.dropFirst())
            if args == ["--verify"] {
                for name in ["room","kitchen"] {
                    let scene = try Scene(name)
                    print(name,scene.points.count,scene.poses.count)
                }
                print("PASS verify")
                return
            }
            if args.first == "--bench" || args.first == "--synthetic" {
                try runBench(args)
                return
            }
            if args == ["--navigation-test"] {
                for name in ["room","kitchen"] { try Pilot.test(Scene(name)) }
                print("PASS navigation")
                return
            }
            let tour = args == ["--tour"]
            if tour { try requireBenchLease() }
            guard args.isEmpty || tour else { throw FlightError.invalidArguments }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            guard let device = MTLCreateSystemDefaultDevice() else { throw FlightError.unavailable }
            let studio = try Studio(device:device,scene:Scene("room"))
            app.delegate = studio
            withExtendedLifetime(studio) { app.run() }
        } catch {
            if CommandLine.arguments.count == 1 {
                let alert = NSAlert()
                alert.messageText = "Splat Apple couldn’t start"
                alert.informativeText = "Keep the original Library folder beside Splat Apple.app and use a Metal-capable Mac.\n\n\(error)"
                alert.runModal()
            }
            fputs("Splat Apple: \(error)\n",stderr)
            exit(1)
        }
    }
}
