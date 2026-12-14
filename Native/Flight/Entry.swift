import AppKit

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
            throw FlightError.invalidArguments
        } catch {
            fputs("Splat Apple: \(error)\n",stderr)
            exit(1)
        }
    }
}
