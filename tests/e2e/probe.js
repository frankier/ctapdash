function probe(gl, v2 = false) {
  if (!gl) return null
  const debug = gl.getExtension("WEBGL_debug_renderer_info")
  const result = {
    version: gl.getParameter(gl.VERSION),
    gpu: debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL),
    lost: gl.isContextLost(),
    extensions: gl.getSupportedExtensions()?.filter((e) => e.includes("float")),
    float: !!gl.getExtension("OES_texture_float"),
    highp: gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT)?.precision,
    attrs: gl.getContextAttributes(),
    priorError: gl.getError(),
  }
  const old = gl.getParameter(gl.TEXTURE_BINDING_2D)
  const texture = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, texture)
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    v2 ? gl.RGBA32F : gl.RGBA,
    1,
    1,
    0,
    gl.RGBA,
    gl.FLOAT,
    new Float32Array([1, 2, 3, 4]),
  )
  result.uploadError = gl.getError()
  gl.bindTexture(gl.TEXTURE_2D, old)
  gl.deleteTexture(texture)
  return result
}
const view = window.probeView
const canvas = () => document.createElement("canvas")
return JSON.stringify({
  browser: navigator.userAgent,
  error: view?.model.error,
  bokeh: view && probe(view.canvas.webgl.canvas.getContext("webgl")),
  fresh: probe(canvas().getContext("webgl")),
  webgl2: probe(canvas().getContext("webgl2"), true),
  hardwareOnly: !!canvas().getContext("webgl", {failIfMajorPerformanceCaveat: true}),
})
