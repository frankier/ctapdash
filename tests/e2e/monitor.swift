import AppKit
var last = ""
while true {
    let name = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "none"
    if last != name {
        print(Date(), name)
        fflush(stdout)
        last = name
    }
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.25))
}
