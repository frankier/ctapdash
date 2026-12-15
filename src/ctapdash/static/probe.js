// Diagnostic only. Stage WebGL pixels through a 2D canvas to avoid direct drawImage.
if (navigator.userAgent.includes("Safari/") && !navigator.userAgent.includes("Chrome/")) {
  const draw = CanvasRenderingContext2D.prototype.drawImage
  const buffer = document.createElement("canvas")
  const ctx = buffer.getContext("2d")
  CanvasRenderingContext2D.prototype.drawImage = function (src, ...args) {
    const gl = src instanceof HTMLCanvasElement && src.getContext("webgl")
    if (!gl) return draw.call(this, src, ...args)
    const {width: w, height: h} = src
    if (buffer.width !== w) buffer.width = w
    if (buffer.height !== h) buffer.height = h
    const pixels = new Uint8Array(w * h * 4)
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
    const image = ctx.createImageData(w, h)
    for (let i = 0; i < h; i++)
      image.data.set(pixels.subarray(i * w * 4, (i + 1) * w * 4), (h - 1 - i) * w * 4)
    ctx.putImageData(image, 0, 0)
    return draw.call(this, buffer, ...args)
  }
}
