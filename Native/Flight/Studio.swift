import MetalKit
import AppKit
import UniformTypeIdentifiers
import simd

private let aqua = NSColor(srgbRed:0.38,green:0.91,blue:0.79,alpha:1)
private let graphite = NSColor(srgbRed:0.066,green:0.076,blue:0.092,alpha:1)

@MainActor final class Canvas: MTKView {
    weak var owner: Studio?
    override var acceptsFirstResponder: Bool { true }
    override func mouseDown(with event:NSEvent) {
        window?.makeFirstResponder(self)
        if event.clickCount == 2 { owner?.focus() }
    }
    override func mouseDragged(with event:NSEvent) {
        owner?.pilot.look(Float(event.deltaX),Float(event.deltaY))
        owner?.dirty = true
    }
    override func rightMouseDragged(with event:NSEvent) { mouseDragged(with:event) }
    override func scrollWheel(with event:NSEvent) {
        let f:Float = event.hasPreciseScrollingDeltas ? 0.08 : 1
        owner?.pilot.scroll(Float(event.scrollingDeltaY)*f)
        owner?.dirty = true
    }
    override func magnify(with event:NSEvent) { owner?.zoom(by:exp(Float(event.magnification))) }
    override func keyDown(with event:NSEvent) {
        if event.modifierFlags.contains(.command) { super.keyDown(with:event); return }
        if let key = event.charactersIgnoringModifiers?.lowercased() {
            owner?.press(key,event.isARepeat,event.modifierFlags)
        }
    }
    override func keyUp(with event:NSEvent) {
        if let key = event.charactersIgnoringModifiers?.lowercased() { owner?.keys.remove(key) }
    }
    override func resignFirstResponder() -> Bool {
        owner?.keys.removeAll()
        return super.resignFirstResponder()
    }
}

@MainActor final class Studio: NSObject, NSApplicationDelegate, NSWindowDelegate {
    let device: MTLDevice
    let queue: MTLCommandQueue
    var scene: Scene
    var pilot: Pilot
    var engine: Engine
    var window: NSWindow!
    let view: Canvas
    var timer: Timer?
    var keys = Set<String>()
    var dirty = true
    var busy = false
    var lastTick = CACurrentMediaTime()
    var since = CACurrentMediaTime()
    var count = 0
    var width = 1280
    var noteUntil: Double = 0
    let status = NSTextField(labelWithString:"")
    let tips = NSTextField(labelWithString:"")
    let scenes = NSSegmentedControl(labels:["Room","Kitchen"], trackingMode:.selectOne, target:nil, action:nil)
    let modes = NSSegmentedControl(labels:["Fly","Orbit"], trackingMode:.selectOne, target:nil, action:nil)
    let sizes = NSSegmentedControl(labels:["720p","360p"], trackingMode:.selectOne, target:nil, action:nil)
    var readback: MTLBuffer?
    var shot = false
    var lastActive = CACurrentMediaTime()
    let lockFD:Int32
    let tour = CommandLine.arguments.dropFirst().first == "--tour"
    var tourStep = 0
    var shown = [Int:Double]()
    var began = [0.0,0.0], ended = [0.0,0.0]
    var tourDone = false
    func tourTick() {
        if tourDone { return }
        if tourStep == 240 {
            if shown.count < 240 { return }
            for start in [0,120] {
                let times = (start..<(start+120)).map{shown[$0]!}
                let group = start / 120
                let span = ended[group] - began[group]
                let presented = times.filter { $0 > 0 }
                let rate = Double(presented.count)/span
                let raw = "[" + times.map { String($0) }.joined(separator:",") + "]"
                let bounds = "[\(began[group]),\(ended[group])]"
                print("DISPLAY",start == 0 ? "room" : "kitchen",120,width,rate,raw,bounds)
                fflush(stdout)
                guard span > 0, times.allSatisfy({ $0 >= 0 && $0.isFinite }),
                      rate >= 15, zip(presented,presented.dropFirst()).allSatisfy({$0 < $1})
                else { exit(2) }
            }
            tourDone = true
            scenes.selectedSegment = 0; changeScene()
            press("w",false,[]); pilot.advance(keys,dt:0.05,boost:false,slow:false)
            keys.removeAll(); press(" ",false,[]); press("f",false,[])
            press("1",false,[.option]); press("]",false,[]); press("1",false,[])
            press("r",false,[]); sizes.selectedSegment = 1; changeSize()
            return
        }
        if tourStep == 120 { scenes.selectedSegment = 1; changeScene() }
        pilot.look(tourStep%60 < 30 ? 0.8 : -0.8,0.05)
        dirty = true
    }

    init(device:MTLDevice, scene:Scene) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else { throw FlightError.unavailable }
        self.queue = queue
        self.scene = scene
        self.pilot = Pilot(scene:scene)
        self.engine = try Engine(device:device,points:scene.points)
        view = Canvas(frame:NSRect(x:0,y:0,width:1280,height:720),device:device)
        let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/SplatApple")
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        lockFD = open(dir.appendingPathComponent("gpu-experiment.lock").path,O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0o600)
        guard lockFD >= 0 else { throw FlightError.unavailable }
        super.init()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication) -> Bool { true }
    func windowDidResignKey(_ notification:Notification) { keys.removeAll() }
    func windowDidBecomeKey(_ notification:Notification) { dirty = true }
    func windowDidResize(_ notification:Notification) { dirty = true }
    func windowWillClose(_ notification:Notification) { timer?.invalidate() }

    func icon(_ symbol:String, _ tip:String, _ action:Selector) -> NSButton {
        let b = NSButton(image:NSImage(systemSymbolName:symbol,accessibilityDescription:tip)!, target:self,action:action)
        b.bezelStyle = .texturedRounded
        b.isBordered = false
        b.contentTintColor = .white
        b.toolTip = tip
        b.widthAnchor.constraint(equalToConstant:30).isActive = true
        return b
    }

    func applicationDidFinishLaunching(_ notification:Notification) {
        let menu = NSMenu()
        let app = NSMenu()
        app.addItem(withTitle:"About Splat Apple",action:#selector(NSApplication.orderFrontStandardAboutPanel(_:)),keyEquivalent:"")
        app.addItem(.separator())
        app.addItem(withTitle:"Hide Splat Apple",action:#selector(NSApplication.hide(_:)),keyEquivalent:"h")
        app.addItem(withTitle:"Quit Splat Apple",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let item = NSMenuItem()
        menu.addItem(item); item.submenu = app
        let file = NSMenu(title:"View")
        file.addItem(withTitle:"Save Frame…",action:#selector(exportFrame),keyEquivalent:"s").target = self
        file.addItem(withTitle:"Controls",action:#selector(helpPanel),keyEquivalent:"/").target = self
        file.addItem(withTitle:"Close",action:#selector(NSWindow.performClose(_:)),keyEquivalent:"w")
        let v = NSMenuItem()
        menu.addItem(v); v.submenu = file
        NSApp.mainMenu = menu
        let w = min(1216.0,(NSScreen.main?.visibleFrame.width ?? 1280)-64,((NSScreen.main?.visibleFrame.height ?? 900)-180)*16/9)
        let size = NSSize(width:max(w,800),height:max(w,800)*9/16+96)
        window = NSWindow(contentRect:NSRect(origin:.zero,size:size),styleMask:[.titled,.closable,.miniaturizable,.resizable],backing:.buffered,defer:false)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.title = "Splat Apple"
        window.appearance = NSAppearance(named:.darkAqua)
        window.contentMinSize = NSSize(width:800,height:546)
        window.backgroundColor = graphite
        window.titlebarSeparatorStyle = .none
        window.titlebarAppearsTransparent = true
        window.collectionBehavior = [.fullScreenPrimary]
        let root = window.contentView!
        let brand = NSTextField(labelWithString:"●  LIVE 3D")
        brand.font = .monospacedSystemFont(ofSize:11,weight:.bold)
        brand.textColor = aqua
        for (seg,sel) in [(scenes,#selector(changeScene)),(modes,#selector(changeMode)),(sizes,#selector(changeSize))] {
            seg.target = self; seg.action = sel; seg.selectedSegment = 0
            seg.segmentStyle = .rounded
            seg.controlSize = .regular
            seg.setWidth(67,forSegment:0); seg.setWidth(67,forSegment:1)
        }
        let spacer = NSView()
        let header = NSStackView(views:[brand,scenes,spacer,modes,sizes,
            icon("scope","Focus  ·  F",#selector(focus)),
            icon("arrow.counterclockwise","Reset  ·  R",#selector(home)),
            icon("square.and.arrow.up","Save frame  ·  ⌘S",#selector(exportFrame)),
            icon("questionmark.circle","Controls  ·  ?",#selector(helpPanel))])
        header.spacing = 10
        header.orientation = .horizontal
        header.distribution = .fill
        header.setCustomSpacing(20,after:brand)
        status.font = .monospacedDigitSystemFont(ofSize:12,weight:.medium)
        status.textColor = aqua
        tips.font = .systemFont(ofSize:12,weight:.regular)
        tips.textColor = .secondaryLabelColor
        tips.lineBreakMode = .byTruncatingTail
        tips.setContentCompressionResistancePriority(.defaultLow,for:.horizontal)
        view.owner = self
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.framebufferOnly = false
        view.colorPixelFormat = .bgra8Unorm
        view.drawableSize = CGSize(width:width,height:width*9/16)
        view.layer?.magnificationFilter = .linear
        for child in [header as NSView,view,status,tips] {
            child.translatesAutoresizingMaskIntoConstraints = false
            root.addSubview(child)
        }
        let fullW = view.widthAnchor.constraint(equalTo:root.widthAnchor)
        let fullH = view.heightAnchor.constraint(equalTo:root.heightAnchor,constant:-96)
        fullW.priority = .defaultHigh; fullH.priority = .defaultLow
        NSLayoutConstraint.activate([
            header.leadingAnchor.constraint(equalTo:root.leadingAnchor,constant:20),header.trailingAnchor.constraint(equalTo:root.trailingAnchor,constant:-16),
            header.topAnchor.constraint(equalTo:root.topAnchor), header.heightAnchor.constraint(equalToConstant:54),
            view.widthAnchor.constraint(lessThanOrEqualTo:root.widthAnchor),
            view.heightAnchor.constraint(lessThanOrEqualTo:root.heightAnchor,constant:-96),
            view.centerXAnchor.constraint(equalTo:root.centerXAnchor),view.centerYAnchor.constraint(equalTo:root.centerYAnchor,constant:6),
            view.widthAnchor.constraint(equalTo:view.heightAnchor,multiplier:16/9),fullW,fullH,
            tips.leadingAnchor.constraint(equalTo:root.leadingAnchor,constant:18),
            tips.centerYAnchor.constraint(equalTo:root.bottomAnchor,constant:-21),
            status.trailingAnchor.constraint(equalTo:root.trailingAnchor,constant:-18),
            status.centerYAnchor.constraint(equalTo:tips.centerYAnchor),tips.trailingAnchor.constraint(lessThanOrEqualTo:status.leadingAnchor,constant:-12)])
        window.center()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)
        NSApp.activate(ignoringOtherApps:true)
        let t = Timer(timeInterval:1.0/30,target:self,selector:#selector(tick),userInfo:nil,repeats:true)
        RunLoop.main.add(t,forMode:.common)
        timer = t
        refresh()
    }

    func refresh() {
        modes.selectedSegment = pilot.orbit ? 1 : 0
        if CACurrentMediaTime() >= noteUntil {
            tips.stringValue = "Drag to look    ·    WASD move    ·    Q/E height    ·    Scroll to travel    ·    ? controls"
        }
        dirty = true
        window.makeFirstResponder(view)
    }
    func notice(_ text:String) {
        tips.stringValue = text
        noteUntil = CACurrentMediaTime()+3
    }
    @objc func changeScene() {
        let name = scenes.selectedSegment == 0 ? "room" : "kitchen"
        if name != scene.name {
            do {
                let next = try Scene(name)
                let replacement = try Engine(device:device, points:next.points)
                scene = next; engine = replacement; pilot = Pilot(scene:next)
                keys.removeAll()
            } catch {
                scenes.selectedSegment = scene.name == "room" ? 0 : 1
                notice("Could not open scene. Check the matching Library folder.")
            }
        }
        refresh()
    }
    @objc func changeMode() {
        if (modes.selectedSegment == 1) != pilot.orbit { pilot.toggleOrbit() }
        refresh()
    }
    @objc func changeSize() {
        width = sizes.selectedSegment == 0 ? 1280 : 640
        view.drawableSize = CGSize(width:width,height:width*9/16)
        refresh()
    }
    @objc func home() { keys.removeAll(); pilot.reset(); refresh() }
    @objc func focus() { pilot.focus(); refresh() }
    @objc func exportFrame() { shot = true; refresh() }
    @objc func helpPanel() {
        keys.removeAll()
        let alert = NSAlert()
        alert.messageText = "Explore " + scene.name.capitalized
        alert.informativeText = """
        Drag to look around. Scroll to travel, or pinch to zoom.
        W A S D    Move      Q / E    Down / up
        Shift    Faster      Option    Precision
        − / +    Zoom      , / .    Adjust speed
        Space    Toggle orbit      F    Focus      R    Reset
        [ / ]    Previous or next training camera
        1–9    Recall view      ⌥ 1–9    Save view in this scene
        Tab    Switch scene      ⌘ S    Export current frame

        Bookmarks last until you change scenes or close the app.
        If you leave the captured area, press R to return.
        """
        alert.beginSheetModal(for:window)
    }

    func zoom(by factor:Float) {
        pilot.zoom = min(6,max(0.25,pilot.zoom*factor)); dirty = true
    }
    func press(_ k:String,_ repeating:Bool,_ flags:NSEvent.ModifierFlags) {
        if ["w","a","s","d","q","e"].contains(k) {
            if keys.insert(k).inserted {
                pilot.advance([k],dt:0.012,boost:flags.contains(.shift),slow:flags.contains(.option))
                dirty = true
            }
            return
        }
        if repeating && !["[","]","+","=","-"].contains(k) { return }
        switch k {
        case "r": home()
        case "f": focus()
        case " ", "o": pilot.toggleOrbit()
        case "]","[": pilot.go(pilot.index+(k == "]" ? 1 : -1))
        case "+","=": zoom(by:1.1)
        case "-": zoom(by:1/1.1)
        case ".",",":
            pilot.speed = max(0.1,min(8,pilot.speed * (k == "." ? 1.4 : 1/1.4)))
            notice(String(format:"Travel speed  %.2f×",pilot.speed))
        case "\t": scenes.selectedSegment = 1-scenes.selectedSegment; changeScene()
        case "/", "?": helpPanel()
        default:
            guard let slot = Int(k), (1...9).contains(slot) else { return }
            if flags.contains(.option) {
                pilot.save(slot); notice("Saved view \(slot)")
            } else { pilot.recall(slot) }
        }
        refresh()
    }

    func saveFrame(_ bytes:Data, _ w:Int, _ h:Int) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = scene.name.capitalized+" – View.png"
        panel.beginSheetModal(for:window) { result in
            guard result == .OK, let url = panel.url,
                  let provider = CGDataProvider(data:bytes as CFData),
                  let image = CGImage(width:w,height:h,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:4*w,
                    space:CGColorSpace(name:CGColorSpace.sRGB)!,
                    bitmapInfo:[.byteOrder32Little,CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedFirst.rawValue)],
                    provider:provider,decode:nil,shouldInterpolate:false,intent:.defaultIntent) else { return }
            do {
                guard let png = NSBitmapImageRep(cgImage:image).representation(using:.png,properties:[:]) else { throw FlightError.unavailable }
                try png.write(to:url,options:.withoutOverwriting)
                self.notice("Saved "+url.lastPathComponent)
            } catch { self.notice("Could not save. Choose a new filename.") }
        }
    }
    @objc func tick() {
        let now = CACurrentMediaTime()
        let dt = Float(min(0.075,now-lastTick))
        if noteUntil > 0 && now > noteUntil {
            noteUntil = 0; refresh()
        }
        guard !busy, window.occlusionState.contains(.visible), window.attachedSheet == nil else { return }
        lastTick = now
        if tour { tourTick(); if tourStep == 240 && !tourDone && !dirty { return } }
        if window.isKeyWindow && !keys.isEmpty {
            let flags = NSEvent.modifierFlags
            pilot.advance(keys,dt:dt,boost:flags.contains(.shift),slow:flags.contains(.option))
            dirty = true
        }
        if !dirty {
            if now-lastActive > 0.4 && count > 0 {
                count = 0; since = now
                updateStatus("Idle")
            }
            return
        }
        guard tour || flock(lockFD, LOCK_EX|LOCK_NB) == 0 else {
            status.stringValue = "Waiting for GPU"
            return
        }
        guard let layer = view.layer as? CAMetalLayer else { if !tour { flock(lockFD,LOCK_UN) }; return }
        let requested = CGSize(width:width,height:width*9/16)
        if layer.drawableSize != requested {
            if tour { fputs("Restoring requested drawable from \(layer.drawableSize) to \(requested)\n",stderr) }
            layer.drawableSize = requested
        }
        guard let drawable = layer.nextDrawable(), let command = queue.makeCommandBuffer() else {
            if !tour { flock(lockFD, LOCK_UN) }; return
        }
        let w = drawable.texture.width, h = drawable.texture.height
        let sample = tour && !tourDone ? tourStep : -1
        if sample == 0 || sample == 120 { began[sample/120] = now }
        do {
            try engine.encode(command,target:drawable.texture,camera:pilot.pose.scaled(w,h,zoom:pilot.zoom))
        } catch {
            if !tour { flock(lockFD, LOCK_UN) }
            if tour { exit(6) }
            status.stringValue = "Frame unavailable · R to reset"
            dirty = false; return
        }
        let capture = shot
        shot = false; busy = true; dirty = false
        lastActive = now
        let fd = tour ? -1 : lockFD
        readback = nil
        if capture, let storage = device.makeBuffer(length:w*h*4,options:.storageModeShared),
            let blit = command.makeBlitCommandEncoder() {
            blit.copy(from:drawable.texture,sourceSlice:0,sourceLevel:0,sourceOrigin:MTLOrigin(x:0,y:0,z:0),
                sourceSize:MTLSize(width:w,height:h,depth:1),to:storage,destinationOffset:0,
                destinationBytesPerRow:w*4,destinationBytesPerImage:w*h*4)
            blit.endEncoding()
            readback = storage
        }
        if tour && !tourDone {
            let frame = tourStep
            let inherited = (try? requireBenchLease()) != nil
            guard scene.name == (frame < 120 ? "room" : "kitchen"), device.name == "Apple M4",
                  inherited, frame < 240, width == 1280, w == width, h == 720, device.currentAllocatedSize < 13*1024*1024*1024 else {
                fputs("Bad tour frame \(frame) scene \(scene.name) GPU \(device.name) lease \(inherited) target \(width) actual \(w)x\(h) allocated \(device.currentAllocatedSize)\n",stderr)
                exit(3)
            }
            tourStep += 1
            drawable.addPresentedHandler { [weak self] shown in
                let time = shown.presentedTime
                let callback = CACurrentMediaTime()
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.shown[frame] = time
                    self.ended[frame/120] = max(self.ended[frame/120],callback)
                }
            }
        }
        let ending = tourDone
        command.present(drawable)
        command.addCompletedHandler { [weak self] done in
            let ok = done.status == .completed
            if fd >= 0 { flock(fd, LOCK_UN) }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                var pixels:Data?
                if let readback = self.readback, ok {
                    pixels = Data(bytes:readback.contents(),count:w*h*4)
                }
                self.readback = nil
                if sample >= 0 { self.ended[sample/120] = max(self.ended[sample/120],CACurrentMediaTime()) }
                self.busy = false
                if self.tour && !ok { exit(5) }
                if !ok { self.status.stringValue = "Metal error · R to reset"; return }
                if ending {
                    guard w == 640, h == 360, self.scene.name == "room" else { exit(4) }
                    print("PASS tour")
                    exit(0)
                }
                let t = CACurrentMediaTime()
                self.count += 1
                if self.count == 1 { self.since = t; self.updateStatus("Live") }
                if t-self.since >= 0.6 {
                    self.updateStatus(String(format:"%.0f fps",Double(self.count-1)/(t-self.since)))
                    self.since = t; self.count = 1
                }
                if let pixels { self.saveFrame(pixels,w,h) }
            }
        }
        command.commit()

    }
    func updateStatus(_ state:String) {
        status.stringValue = String(format:"%03d   ·   %.0fk splats   ·   %.1f×   ·   %@",pilot.index+1,Double(scene.points.count)/1000,pilot.zoom,state)
    }
}
