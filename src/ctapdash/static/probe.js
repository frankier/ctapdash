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
