import Foundation
import CryptoKit
import Darwin
import Metal

private let n = 12, pixels = 64*36
private let rowBytes = 12*64
private let fixtureHash = "f4965aaa689e739b347119467c13e7bed63ee57c82b29bd3f41faea6e3f2f1a5"
private let shaderHash = "33d8573a7bdb5060d922f34b6a0dae04ee722ce874f7a8bc502b4c2816ef1143"
private let names = ["project_rows","cover_tiles","forward_rgb","pullback","accumulate_rows","optimize_rows"]
private enum Failure: Error { case arguments, identity, lease, allocation, device, command, invalid, resource }

private func sha(_ data:Data) -> String {
    SHA256.hash(data:data).map {String(format:"%02x",$0)}.joined()
}

private func read(_ file:String, _ hash:String, _ limit:Int) throws -> Data {
    let fd = open(file,O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW)
    guard fd >= 0 else { throw Failure.identity }
    let handle = FileHandle(fileDescriptor:fd,closeOnDealloc:true)
    var info = stat()
    guard fstat(fd,&info) == 0, (info.st_mode & S_IFMT) == S_IFREG, info.st_size > 0,
          info.st_size <= limit, let data = try handle.read(upToCount:limit+1),
          data.count == info.st_size, sha(data) == hash else { throw Failure.identity }
    return data
}

private func inherited() throws {
    let env = ProcessInfo.processInfo.environment
    guard let fd = Int32(env["SPLAT_LEASE_FD"] ?? ""), fd >= 3,
          let pid = Int32(env["SPLAT_LEASE_PID"] ?? ""), pid > 1, pid == getppid() else {
        throw Failure.lease
    }
    let location = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Caches/SplatApple/gpu-experiment.lock")
    let probe = open(location.path,O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW)
    guard probe >= 0 else { throw Failure.lease }
    defer { close(probe) }
    var held = stat(), actual = stat()
    guard fstat(fd,&held) == 0, fstat(probe,&actual) == 0, (held.st_mode & S_IFMT) == S_IFREG,
          held.st_ino == actual.st_ino, held.st_dev == actual.st_dev,
          flock(probe,LOCK_EX|LOCK_NB) == -1, errno == EWOULDBLOCK else { throw Failure.lease }
}

private func checkpointHeader(_ step:Int) -> Data {
    Data("Flight-561-v1 \(fixtureHash) \(shaderHash) step=\(step)/10 batch=5\n".utf8)
}

private func f32(_ bytes:Data, _ index:Int) -> Float {
    bytes.withUnsafeBytes { $0.loadUnaligned(fromByteOffset:index*4, as:Float.self) }
}

private func train(_ args:[String]) throws -> [String:Any] {
    guard args.count >= 3 else { throw Failure.arguments }
    let mode = args[0]
    guard (mode=="--cpu" && args.count==3) || (mode=="--suffix" && args.count==6) ||
          (["--full","--prefix"].contains(mode) && args.count==4) else { throw Failure.arguments }
    let input = try read(args[1],fixtureHash,rowBytes+pixels*12)
    let shader = try read(args[2],shaderHash,65536)
    let target = Data(input.dropFirst(rowBytes))
    var model = Data(input.prefix(rowBytes))
    if mode=="--suffix" {
        let header = checkpointHeader(5)
        let saved = try read(args[4],args[5],header.count+rowBytes)
        guard saved.count==header.count+rowBytes, saved.starts(with:header) else { throw Failure.identity }
        model = Data(saved.dropFirst(header.count))
        for i in 0..<n {
            for k in 0..<16 {
                let v = f32(model,i*16+k)
                guard v.isFinite, (k>3 || v==f32(input,i*16+k)) else { throw Failure.invalid }
            }
        }
    }
    let order = (0..<n).sorted { a,b in
        let x=f32(model,a*16+2), y=f32(model,b*16+2)
        return x==y ? a>b : x<y
    }.map { UInt32($0) }
    var report:[String:Any] = ["fixture":fixtureHash,"shader":shaderHash,"mode":mode,
        "inputModel":sha(model),"order":order,"kernels":names,"pid":getpid()]
    if mode=="--cpu" { return report }
    let folder = URL(fileURLWithPath:args[3])
    try inherited()
    guard mkdir(folder.path,0o700)==0 else { throw Failure.arguments }
    guard let gpu=MTLCreateSystemDefaultDevice(),gpu.name=="Apple M4",
          let queue=gpu.makeCommandQueue(), let source=String(data:shader,encoding:.utf8)
          else { throw Failure.device }
    let options=MTLCompileOptions()
    options.mathMode = .safe
    let lib=try gpu.makeLibrary(source:source,options:options)
    let states=try names.map { name -> MTLComputePipelineState in
        guard let fn=lib.makeFunction(name:name) else { throw Failure.command }
        return try gpu.makeComputePipelineState(function:fn)
    }
    func make(_ count:Int, _ data:Data? = nil) throws -> MTLBuffer {
        guard let buf=gpu.makeBuffer(length:count,options:.storageModeShared) else { throw Failure.allocation }
        if let data {
            guard data.count==count else { throw Failure.invalid }
            data.copyBytes(to:buf.contents().assumingMemoryBound(to:UInt8.self),count:count)
        }
        return buf
    }
    let rows=try make(rowBytes,model), proj=try make(n*32), tiles=try make(12*4)
    let indices=try make(n*4,order.withUnsafeBytes {Data($0)})
    let targets=try make(pixels*12,target), image=try make(pixels*16)
    let rays=try make(n*pixels*16), support=try make(n*pixels*4)
    let partial=try make(n*pixels*32), sum=try make(n*32)
    var trace=Data(), readings=[[String:Int]]()
    let first = mode=="--suffix" ? 6 : 1, last = mode=="--prefix" ? 5 : 10
    for step in first...last {
        try autoreleasepool {
            try inherited()
            guard let cmd=queue.makeCommandBuffer() else { throw Failure.command }
            func dispatch(_ index:Int,_ count:Int,_ buffers:[MTLBuffer]) throws {
                guard let enc=cmd.makeComputeCommandEncoder() else { throw Failure.command }
                let ps=states[index]
                enc.setComputePipelineState(ps)
                for (k,b) in buffers.enumerated() { enc.setBuffer(b,offset:0,index:k) }
                if index>=4 {
                    var value=UInt32(step)
                    enc.setBytes(&value,length:4,index:2)
                }
                enc.dispatchThreads(MTLSize(width:count,height:1,depth:1),
                    threadsPerThreadgroup:MTLSize(width:min(count,ps.threadExecutionWidth),height:1,depth:1))
                enc.endEncoding()
            }
            try dispatch(0,n,[rows,proj])
            try dispatch(1,12,[proj,tiles])
            try dispatch(2,pixels,[rows,proj,tiles,indices,image,rays,support])
            try dispatch(3,pixels,[rows,indices,image,rays,targets,partial])
            try dispatch(4,n,[partial,sum])
            try dispatch(5,n,[rows,sum])
            cmd.commit()
            cmd.waitUntilCompleted()
            guard cmd.status == .completed, cmd.error==nil else { throw Failure.command }
            var usage=rusage()
            let bytes=gpu.currentAllocatedSize
            guard getrusage(RUSAGE_SELF,&usage)==0, usage.ru_maxrss>0, usage.ru_maxrss<=13<<30,
                  bytes>0,bytes<=13<<30 else { throw Failure.resource }
            readings.append(["step":step,"allocated":bytes,"rss":usage.ru_maxrss])
            for b in [image,sum,rows,support] {
                let ptr=b.contents().assumingMemoryBound(to:Float.self)
                guard (0..<(b.length/4)).allSatisfy({ptr[$0].isFinite}) else { throw Failure.invalid }
                trace.append(b.contents().assumingMemoryBound(to:UInt8.self),count:b.length)
            }
        }
    }
    try inherited()
    let checkpoint=checkpointHeader(last)+Data(bytes:rows.contents(),count:rowBytes)
    try trace.write(to:folder.appendingPathComponent("trace.bin"),options:.withoutOverwriting)
    try checkpoint.write(to:folder.appendingPathComponent("checkpoint.bin"),options:.withoutOverwriting)
    report["checkpoint"]=sha(checkpoint)
    report["trace"]=sha(trace)
    report["device"]=gpu.name
    report["samples"]=readings
    return report
}

@main struct Trainer {
    static func main() {
        do {
            let record=try train(Array(CommandLine.arguments.dropFirst()))
            let bytes=try JSONSerialization.data(withJSONObject:record,options:.sortedKeys)
            print(String(decoding:bytes,as:UTF8.self))
        } catch {
            fputs("Flight training: \(error)\n",stderr)
            exit(1)
        }
    }
}
