// Selenium runs this in the viewer tab. Keep WebDriver round trips out of the timings.
async function benchmark() {
  const frame = () =>
    new Promise((resolve) => requestAnimationFrame(() => resolve(performance.now())))
  const deadline = performance.now() + 120000
  let model
  while (!model?.ready || model.request_seq === 0) {
    if (model?.error || performance.now() > deadline)
      throw Error(model?.error || "VennDiff did not become ready")
    await frame()
    model = window.Bokeh?.documents
      ?.flatMap((doc) => [...doc.all_models])
      .find((m) => m.type === "venn_ts.renderer.VennTimeSeriesRenderer" && Bokeh.index.find_one(m))
  }
  const view = Bokeh.index.find_one(model)
  const slider = [...model.document.all_models].find((m) => m.name === "horizontal-range-scrollbar")
  const range = view.coordinates.x_source
  const matchesTarget = ({start, end}) =>
    Math.abs(range.start - start) < 1e-5 && Math.abs(range.end - end) < 1e-5

  // The slider applies its range asynchronously. Let the range change queue
  // the renderer's frame before we queue the next input, without awaiting a draw.
  async function applyTarget(target) {
    const {start, end} = target
    if (range.start === start && range.end === end) throw Error("Zoom target did not change")
    const {promise, resolve, reject} = Promise.withResolvers()
    const timeout = setTimeout(() => reject(Error("Timed out applying zoom target")), 5000)
    range.change.connect(resolve)
    try {
      slider.value = [start, end]
      await promise
      if (!matchesTarget(target)) throw Error("Slider did not apply the requested zoom range")
    } finally {
      clearTimeout(timeout)
      range.change.disconnect(resolve)
    }
  }

  const idle = []
  let previous = await frame()
  for (let i = 0; i < 60; i++) {
    const now = await frame()
    idle.push(now - previous)
    previous = now
  }

  // A missing page can skip range_parts or draw one or more fallback pages.
  // Count only tiles drawn at the selected resolution.
  let available, current
  const parts = view.range_parts
  view.range_parts = function (key) {
    const tiles = parts.call(this, key)
    if (tiles[0]?.[1].factor === this.selected_range_factor) available++
    return tiles
  }
  const draw = view.draw
  view.draw = function () {
    available = 0
    const started = performance.now()
    draw.call(this)
    const paint_ms = performance.now() - started
    if (current) {
      const delay = performance.now() - current.time
      const required =
        view.visible_x_pages("venn", view.selected_range_factor).length *
        view.visible_channel_pages().length
      const matches = matchesTarget(current)
      current.paints.push({
        matches,
        complete:
          matches &&
          required > 0 &&
          available === required &&
          view.selected_range_factor === view.choose_factor(model.range_factors),
        delay,
        start: range.start,
        end: range.end,
        required,
        available,
        paint_ms,
        lod: view.selected_range_factor,
      })
    }
  }

  const scenarios = {}
  async function zoom(name, anchor, levels) {
    const steps = []
    const width = slider.end - slider.start
    let time = await frame()
    for (const level of levels) {
      const span = width * (range.min_interval / width) ** level
      const start = slider.start + anchor * (width - span)
      current = {time, start, end: start + span, paints: []}
      steps.push(current)
      await applyTarget(current)
      time = await frame()
      current.frame_ms = time - current.time
      if (model.error) throw Error(model.error)
    }
    // Include late paints for the final target, but exclude settling from frame pacing.
    while (true) {
      const last = current.paints.at(-1)
      if (model.error) throw Error(model.error)
      if (model.ready && last?.complete) break
      if (performance.now() - time > 30000)
        throw Error(name + " failed to settle " + JSON.stringify(current))
      await frame()
    }
    current = null
    scenarios[name] = steps
  }
  const ramp = Array.from({length: 90}, (_, i) => (i + 1) / 90)
  await zoom("center in", 0.5, ramp)
  await zoom(
    "center out",
    0.5,
    ramp.map((x) => 1 - x),
  )
  await zoom(
    "off-center bursts",
    0.8,
    Array.from({length: 60}, (_, i) => (i % 12 < 6 ? (i % 12) + 1 : 11 - (i % 12)) / 6),
  )
  return {idle, scenarios, viewport: [innerWidth, innerHeight], pixelRatio: devicePixelRatio}
}

const done = arguments[arguments.length - 1]
benchmark().then(done, (error) => done({error: String(error) + " " + error.stack}))
