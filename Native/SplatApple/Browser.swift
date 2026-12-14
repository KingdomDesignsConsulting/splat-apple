import SwiftUI
import UniformTypeIdentifiers

struct Browser: View {
    let frames: [Frame]
    @State private var selection = 0
    @State private var zoom: CGFloat = 1
    @State private var rejected = false

    private func openCheckpoint() {
        let panel = NSOpenPanel()
        panel.directoryURL = Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Library")
        panel.resolvesAliases = false
        panel.message = "Choose the verified Room or Kitchen checkpoint."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            selection = try matchCheckpoint(url, frames: frames)
            zoom = 1
            rejected = false
        } catch { rejected = true }
    }

    @State private var exportError = false

    private func exportPNG() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "\(record.scene)-\(record.camera)-\(record.width).png"
        panel.message = "Save the original preview using a new filename."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try savePreview(current, to: url) }
        catch { exportError = true }
    }

    private var current: Frame { frames[selection] }
    private var record: Record { current.record }
    private let accent = Color(red: 0.42, green: 0.87, blue: 0.79)

    var body: some View {
        HStack(spacing: 0) {
            sidebar
            Divider()
            if rejected {
                ContentUnavailableView("Checkpoint rejected", systemImage: "exclamationmark.shield",
                    description: Text("Open a verified checkpoint or select a scene to return to the library."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
            VStack(spacing: 0) {
                HStack {
                    Text(record.scene.capitalized).font(.title2.weight(.semibold))
                    Image(systemName: "chevron.right").foregroundStyle(.tertiary)
                    Text(record.camera).monospacedDigit().foregroundStyle(.secondary)
                    Spacer()
                    Picker("Resolution", selection: $selection) {
                        ForEach(frames.indices, id: \.self) { i in
                            let r = frames[i].record
                            if r.scene == record.scene && r.camera == record.camera {
                                Text("\(r.width) × \(r.height)").tag(i)
                            }
                        }
                    }.labelsHidden().pickerStyle(.segmented).frame(width: 220)
                    Button(action: exportPNG) { Image(systemName: "square.and.arrow.up") }
                        .keyboardShortcut("s").help("Save original PNG")
                        .alert("Choose a new writable file", isPresented: $exportError) {
                            Button("OK", role: .cancel) {}
                        }
                }.padding(20)
                Divider()
                CanvasView(image: current.image, zoom: zoom)
                    .id(selection).clipped().help("Drag to pan when zoomed")
                    .padding(24).background(Color(white: 0.065))
                    .accessibilityLabel("\(record.scene) • \(record.camera) recorded preview")
                Divider()
                HStack(spacing: 16) {
                    Label("Verified RGB", systemImage: "checkmark.seal.fill").foregroundStyle(accent)
                    Text("\(record.interactions) interactions")
                    Spacer()
                    Button { zoom = max(1, zoom / 2) } label: { Image(systemName: "minus.magnifyingglass") }
                        .keyboardShortcut("-").disabled(zoom == 1)
                    Button(zoom == 1 ? "Fit" : "Fit ×\(Int(zoom))") { zoom = 1 }
                        .keyboardShortcut("0").help("Reset zoom")
                    Button { zoom = min(8, zoom * 2) } label: { Image(systemName: "plus.magnifyingglass") }
                        .keyboardShortcut("=").disabled(zoom == 8)
                }.font(.callout).foregroundStyle(.secondary).padding(16)
            }
            }
        }.background(Color(white: 0.115)).tint(accent)
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Checkpoints", systemImage: "square.stack.3d.up").font(.headline).padding(.bottom, 4)
            ForEach([0, 4], id: \.self) { i in
                let r = frames[i].record
                Button {
                    selection = i + selection % 2
                    rejected = false
                } label: {
                    HStack {
                        Image(systemName: r.scene == "room" ? "sofa" : "stove")
                        Text(r.scene.capitalized)
                        Spacer()
                        Text("Step \(r.step)").foregroundStyle(.secondary).font(.caption)
                    }.padding(10).contentShape(Rectangle())
                        .background(record.scene == r.scene ? accent.opacity(0.15) : Color.clear,
                                    in: RoundedRectangle(cornerRadius: 8))
                }.buttonStyle(.plain)
            }
            Divider()
            Text("Training cameras").font(.headline)
            ForEach([0, 2], id: \.self) { i in
                let index = (selection / 4) * 4 + i + selection % 2
                let frame = frames[index]
                Button { selection = index; rejected = false } label: {
                    HStack(spacing: 10) {
                        Image(decorative: frame.image, scale: 1).resizable().scaledToFill()
                            .frame(width: 72, height: 48).clipShape(RoundedRectangle(cornerRadius: 5))
                        Text(frame.record.camera).font(.callout.monospacedDigit())
                        Spacer()
                    }.padding(5).contentShape(Rectangle())
                        .overlay(RoundedRectangle(cornerRadius: 8)
                            .stroke(selection == index ? accent : Color.clear, lineWidth: 1.5))
                }.buttonStyle(.plain)
            }
            Spacer()
            Divider()
            Button("Open checkpoint…", systemImage: "folder", action: openCheckpoint)
                .keyboardShortcut("o")
            Text("4,096 Gaussians  ·  SH0").font(.headline)
            Text("Recorded M4 previews").foregroundStyle(.secondary)
            Text(String(record.checkpoint.prefix(16))).font(.system(.caption, design: .monospaced))
                .textSelection(.enabled).help(record.checkpoint)
        }.padding(18).frame(width: 236).background(Color(white: 0.14))
    }
}

func matchCheckpoint(_ url: URL, frames: [Frame]) throws -> Int {
    for i in frames.indices where frames[i].record.index == 0 {
        if (try? validateModel(url, against: frames[i].record)) != nil { return i }
    }
    throw Verification.checkpoint
}

func savePreview(_ frame: Frame, to url: URL) throws {
    try frame.data.write(to: url, options: .withoutOverwriting)
}
