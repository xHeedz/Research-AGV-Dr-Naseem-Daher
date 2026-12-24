// extract frames from a video: swift frames.swift <video> <start s> <duration s> <fps> <out dir> <width>
import AVFoundation
import AppKit

let a = CommandLine.arguments
let asset = AVURLAsset(url: URL(fileURLWithPath: a[1]))
let start = Double(a[2])!, dur = Double(a[3])!, fps = Double(a[4])!, out = a[5], width = Double(a[6])!
let gen = AVAssetImageGenerator(asset: asset)
gen.appliesPreferredTrackTransform = true
gen.requestedTimeToleranceBefore = .zero
gen.requestedTimeToleranceAfter = .zero
gen.maximumSize = CGSize(width: width, height: width)
try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
let n = Int(dur * fps)
for i in 0..<n {
    let t = CMTime(seconds: start + Double(i) / fps, preferredTimescale: 600)
    guard let img = try? gen.copyCGImage(at: t, actualTime: nil) else { continue }
    let rep = NSBitmapImageRep(cgImage: img)
    let data = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.92])!
    try! data.write(to: URL(fileURLWithPath: String(format: "%@/%05d.jpg", out, i)))
}
print("frames", n)
