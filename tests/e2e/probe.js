const [vertex, fragment, bound] = arguments
const canvas = document.createElement("canvas")
canvas.width = canvas.height = 4
const gl = canvas.getContext("webgl")
const start = performance.now()
const trace = []
function check(stage) {
  gl.finish()
  trace.push([stage, performance.now() - start, gl.isContextLost(), gl.getError()])
}
try {
  gl.getExtension("OES_texture_float")
  check("init")
  const p = gl.createProgram()
  for (const [type, source] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment.replace("offset < 2048", "offset < " + bound)],
  ]) {
    const s = gl.createShader(type)
    gl.shaderSource(s, source)
    gl.compileShader(s)
    trace.push([gl.getShaderParameter(s, gl.COMPILE_STATUS), gl.getShaderInfoLog(s)])
    check("compile")
    gl.attachShader(p, s)
  }
  gl.linkProgram(p)
  trace.push([gl.getProgramParameter(p, gl.LINK_STATUS), gl.getProgramInfoLog(p)])
  check("link")
  gl.useProgram(p)
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA,
    1,
    1,
    0,
    gl.RGBA,
    gl.FLOAT,
    new Float32Array([1, 1, 1, 1]),
  )
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
  const pos = gl.getAttribLocation(p, "a_position")
  gl.enableVertexAttribArray(pos)
  gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 0, 0)
  for (const name of [
    "u_entry_count",
    "u_source_time_step",
    "u_amplitude_scale",
    "u_x_end",
    "u_y_end",
  ])
    gl.uniform1f(gl.getUniformLocation(p, name), 1)
  gl.uniform2f(gl.getUniformLocation(p, "u_frame_size"), 4, 4)
  gl.uniform2f(gl.getUniformLocation(p, "u_texture_size"), 1, 1)
  gl.uniform4fv(gl.getUniformLocation(p, "u_palette"), new Float32Array(32).fill(1))
  check("setup")
  gl.drawArrays(gl.TRIANGLES, 0, 3)
  const pixel = new Uint8Array(4)
  gl.readPixels(0, 3, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel)
  trace.push([...pixel])
  check("draw")
} catch (e) {
  trace.push(String(e))
}
return JSON.stringify(trace)
