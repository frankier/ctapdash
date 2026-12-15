// Diagnostic branch only. Observe page lifecycle and GPU state without changing the copy.
window.observation = []
window.record = (event, ...extra) => {
  observation.push([
    Math.round(performance.now()),
    event,
    document.hasFocus(),
    document.visibilityState,
    ...extra,
  ])
}
for (const event of [
  "focus",
  "blur",
  "pageshow",
  "pagehide",
  "freeze",
  "resume",
  "visibilitychange",
  "webglcontextlost",
  "webglcontextrestored",
]) {
  window.addEventListener(event, (e) => record(event, e.statusMessage), true)
}
record("init")
const draw = CanvasRenderingContext2D.prototype.drawImage
const webgl = new WeakSet()
const context = HTMLCanvasElement.prototype.getContext
HTMLCanvasElement.prototype.getContext = function (kind, ...args) {
  if (kind === "webgl") webgl.add(this)
  return context.call(this, kind, ...args)
}
let copies = 0
CanvasRenderingContext2D.prototype.drawImage = function (src, ...args) {
  if (!webgl.has(src) || copies++ >= 4) return draw.call(this, src, ...args)
  const gl = src.getContext("webgl")
  record("before", gl.isContextLost())
  const result = draw.call(this, src, ...args)
  record("after", gl.isContextLost())
  return result
}
