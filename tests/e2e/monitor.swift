import AppKit
var last = ""
while true {
    let name = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "none"
    if last != name {
        print(Date(), name)
        fflush(stdout)
        last = name
    }
    Thread.sleep(forTimeInterval: 0.25)
}
