const mode = arguments[0]
const src = document.createElement("canvas"),
  dst = document.createElement("canvas")
src.width = dst.width = 958
src.height = dst.height = 584
document.body.appendChild(dst)
if (mode === "attached") document.body.prepend(src)
const gl = src.getContext("webgl", {antialias: false, depth: false})
const ctx = dst.getContext("2d")
src.addEventListener("webglcontextlost", (e) => record("lost", e.statusMessage))
let frames = 0
function animate() {
  frames++
  if (!window.finished) requestAnimationFrame(animate)
}
requestAnimationFrame(animate)
setTimeout(async () => {
  record("start", frames)
  for (let i = 0; i < 4; i++) {
    if (mode === "paced") await new Promise((resolve) => requestAnimationFrame(resolve))
    gl.clearColor(i / 5, 0, 0, 1)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.finish()
    if (gl.isContextLost()) break
    ctx.drawImage(src, 0, 0, 958, 584, 0, 0, 958, 584)
    gl.finish()
  }
  record("sync end", gl.isContextLost(), frames)
  setTimeout(() => {
    record("later", gl.isContextLost(), frames)
    window.finished = true
  }, 1500)
}, 1500)
