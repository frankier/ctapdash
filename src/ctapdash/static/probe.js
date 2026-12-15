const mode = location.hash.slice(1)
const trace = (window.trace = [])
const glp = WebGLRenderingContext.prototype
let active = false
let draws = 0
let lost = false
for (const name of [
  "getExtension",
  "shaderSource",
  "compileShader",
  "linkProgram",
  "texImage2D",
  "drawArrays",
  "drawElements",
  "flush",
  "clear",
  "readPixels",
]) {
  const old = glp[name]
  glp[name] = function (...args) {
    if (name === "shaderSource" && args[1].includes("u_ranges_c")) {
      active = true
      trace.push("Venn shader")
      if (mode === "short") args[1] = args[1].replace("offset < 2048", "offset < 16")
    }
    if (name === "drawArrays" && active) {
      draws++
      if (mode === "skip") return
    }
    const start = performance.now()
    const result = old.apply(this, args)
    if (!lost) {
      this.finish()
      const err = this.getError()
      lost = this.isContextLost()
      const time = performance.now() - start
      if (active || err || lost || time > 100 || args[0] === "OES_texture_float") {
        trace.push([
          name,
          time,
          err,
          lost,
          name === "texImage2D" ? args.slice(2, 8) : name === "getExtension" ? args[0] : draws,
        ])
        if (trace.length > 20) trace.shift()
      }
    }
    return result
  }
}
const context = HTMLCanvasElement.prototype.getContext
const webgl = new WeakSet()
HTMLCanvasElement.prototype.getContext = function (type, attrs, ...rest) {
  if (type === "webgl") {
    webgl.add(this)
    if (mode === "preserve") attrs = {...attrs, preserveDrawingBuffer: true}
    if (mode === "depth") attrs = {...attrs, depth: true}
  } else if (type === "2d" && mode === "cpu") attrs = {...attrs, willReadFrequently: true}
  return context.call(this, type, attrs, ...rest)
}
const draw = CanvasRenderingContext2D.prototype.drawImage
CanvasRenderingContext2D.prototype.drawImage = function (src, ...args) {
  if (!webgl.has(src)) return draw.call(this, src, ...args)
  trace.push(["blit", src.width, src.height, ...args])
  if (mode === "noblit") return
  const gl = src.getContext("webgl")
  const start = performance.now()
  const result = draw.call(this, src, ...args)
  gl.finish()
  trace.push(["after", performance.now() - start, gl.isContextLost()])
  return result
}
