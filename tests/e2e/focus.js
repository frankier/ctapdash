const [mode, n] = arguments
function canvas() {
  const c = document.createElement("canvas")
  c.width = 958
  c.height = 584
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
const pixel = new Uint8Array(4)

try {
  if (mode === "prime") {
    ctx.fillStyle = "red"
    ctx.fillRect(0, 0, 3, 3)
    trace.push(["prime", ctx.getImageData(0, 0, 1, 1).data[0]])
  }
  const spare = canvas(),
    ctx2 = spare.getContext("2d")
  for (let i = 0; i < n; i++) {
    const t0 = performance.now()
    if (mode === "plain") {
      ctx2.fillStyle = "rgb(" + i * 25 + ",0,0)"
      ctx2.fillRect(0, 0, 958, 584)
    } else if (i === 0 || mode !== "static") {
      gl.clearColor((i + 1) / 8, 0, 0, 1)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.finish()
    }
    const t1 = performance.now()
    const target = mode === "newDest" ? canvas().getContext("2d") : ctx
    target.drawImage(mode === "plain" ? spare : src, 0, 0, 958, 584, 0, 0, 958, 584)
    const t2 = performance.now()
    if (mode === "plain" || mode === "readDest") pixel.set(target.getImageData(0, 0, 1, 1).data)
    gl.finish()
    const t3 = performance.now()
    trace.push([t1 - t0, t2 - t1, t3 - t2, pixel[0], gl.isContextLost()])
    if (gl.isContextLost() || t3 - t0 > 4000) break
  }
} catch (e) {
  trace.push(String(e), e.stack)
}
return trace
