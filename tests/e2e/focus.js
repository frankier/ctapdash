const [mode, n] = arguments
if (mode === "2d") {
  const check = []
  for (const size of [1, 32, 256, 512, 958, 1024]) {
    for (const willReadFrequently of [false, true]) {
      const c = document.createElement("canvas")
      c.width = size
      c.height = size === 958 ? 584 : size
      const context = c.getContext("2d", {willReadFrequently})
      context.fillStyle = "red"
      context.fillRect(0, 0, size, size)
      try {
        check.push([size, willReadFrequently, context.getImageData(0, 0, 1, 1).data[0]])
      } catch (e) {
        check.push([size, willReadFrequently, String(e)])
      }
    }
  }
  if (mode === "2d") return [screen.width, screen.height, devicePixelRatio, check]
}
function canvas() {
  const c = document.createElement("canvas")
  c.width = mode === "small" ? 32 : 958
  c.height = mode === "small" ? 32 : 584
  return c
}
if (!window.gl) {
  window.src = canvas()
  window.dst = canvas()
  document.body.appendChild(dst)
  window.gl = src.getContext("webgl", {antialias: false, depth: false})
  window.ctx = dst.getContext("2d")
  window.lost = false
  src.addEventListener("webglcontextlost", () => (window.lost = true))
}
const trace = []

for (let i = 0; i < n; i++) {
  if (mode === "resize") src.width = 958 + i
  if (mode === "reset") src.width = 958
  const t0 = performance.now()
  gl.clearColor((i + 1) / 8, 0, 0, 1)
  gl.clear(gl.COLOR_BUFFER_BIT)
  gl.finish()
  const t1 = performance.now()
  ctx.drawImage(src, 0, 0)
  const t2 = performance.now()
  gl.finish()
  trace.push([t1 - t0, t2 - t1, gl.isContextLost()])
  if (gl.isContextLost() || t2 - t0 > 4000) break
}
return trace
