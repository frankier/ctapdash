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
for (let i = 0; i < n; i++) {
  const t0 = performance.now()
  gl.clearColor((i + 1) / 8, 0, 0, 1)
  gl.clear(gl.COLOR_BUFFER_BIT)
  gl.finish()
  const t1 = performance.now()
  if (mode === "warm" || mode === "readSource")
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel)
  const t2 = performance.now()
  if (mode !== "warm") ctx.drawImage(src, 0, 0, 958, 584, 0, 0, 958, 584)
  const t3 = performance.now()
  if (mode === "readDest") pixel.set(ctx.getImageData(0, 0, 1, 1).data)
  gl.finish()
  const t4 = performance.now()
  trace.push([t1 - t0, t2 - t1, t3 - t2, t4 - t3, pixel[0], gl.isContextLost()])
  if (gl.isContextLost() || t4 - t0 > 4000) break
}
return trace
