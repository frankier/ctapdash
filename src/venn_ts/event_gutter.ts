import {Renderer, RendererView} from "@bokehjs/models/renderers/renderer"
import type {Context2d} from "@bokehjs/core/util/canvas"
import * as p from "@bokehjs/core/properties"

type Mark = [number, number, number, number, number]
type EventSpan = [number, number, number, number, number, number]
type Band = [number, number, number, number, number]
type Extent = [number, number]
const rowHeight = 19

function lowerBound(length: number, before: (i: number) => boolean): number {
    let lo = 0,
        hi = length
    while (lo < hi) {
        const mid = (lo + hi) >>> 1
        if (before(mid)) lo = mid + 1
        else hi = mid
    }
    return lo
}

function sigil(name: string): string {
    switch (name.toLowerCase()) {
        case "boundary":
            return "∕∕"
        case "blink":
            return "◉"
        case "go":
        case "nogo":
        case "primer":
        case "target":
        case "fixation cross":
            return "▴"
        case "response":
        case "cor_rsp":
        case "slow_rsp":
            return "◆"
        default:
            return "•"
    }
}

function eventLabel(ctx: CanvasRenderingContext2D, names: string[], width: number): string {
    let label = ""
    for (const [i, name] of names.entries()) {
        const candidate = label ? `${label}, ${name}` : name
        const suffix = i + 1 < names.length ? "…" : ""
        if (ctx.measureText(candidate + suffix).width > width) break
        label = candidate
        if (!suffix) return label
    }
    if (label) return label + "…"
    const glyph = sigil(names[0])
    if (names.length > 1) {
        const counted = `${glyph} ${names.length}`
        if (ctx.measureText(counted).width <= width) return counted
    }
    return ctx.measureText(glyph).width <= width ? glyph : ""
}

export class EventGutterView extends RendererView {
    declare model: EventGutter
    private host = document.createElement("div")
    private spacer = document.createElement("div")
    private surface = document.createElement("canvas")
    private guide = document.createElement("div")
    private lastPaint = ""
    private rows = new Map<number, Mark[][]>()
    private bars: [number, number, number][] = []
    private barEnds: number[] = []
    private eventSpans = new Map<string, EventSpan[]>()
    private durationEnds: number[] = []
    private hovered: Extent | null = null
    private hoverBand: Band | null = null

    override initialize(): void {
        super.initialize()
        this.host.className = "event-gutter"
        this.host.style.cssText =
            "position:absolute;left:0;overflow:auto;scrollbar-width:thin;z-index:4;background:white"
        this.surface.style.cssText = "position:sticky;top:0;display:block"
        this.guide.className = "event-hover-guide"
        this.guide.style.cssText =
            "position:absolute;display:none;width:1px;pointer-events:none;z-index:4"
        this.host.append(this.surface, this.spacer)
        this.host.onscroll = () => {
            this.clearHover()
            this.draw()
        }
        this.surface.onpointermove = (e) => this.interact(e, false)
        this.surface.onclick = (e) => this.interact(e, true)
        this.host.onpointerleave = () => {
            if (this.hoverBand != null) this.lastPaint = ""
            this.clearHover()
            this.draw()
        }
    }

    override connect_signals(): void {
        super.connect_signals()
        const indexDurations = () => {
            this.eventSpans.clear()
            const lastBar = new Map<number, [number, number, number]>()
            this.bars = []
            let end = -Infinity
            this.durationEnds = this.model.durations.map((span) => {
                const [a, b, lane, side, index] = span
                const key = `${side}:${index}`
                if (!this.eventSpans.has(key)) this.eventSpans.set(key, [])
                this.eventSpans.get(key)!.push(span)
                const previous = lastBar.get(lane)
                if (previous != null && a <= previous[1]) previous[1] = Math.max(previous[1], b)
                else {
                    const bar: [number, number, number] = [a, b, lane]
                    this.bars.push(bar)
                    lastBar.set(lane, bar)
                }
                return (end = Math.max(end, b))
            })
            end = -Infinity
            this.barEnds = this.bars.map((bar) => (end = Math.max(end, bar[1])))
        }
        const indexMarks = () => {
            this.rows.clear()
            for (const mark of this.model.marks) {
                const lane = mark[1]
                if (!this.rows.has(lane)) this.rows.set(lane, [])
                const groups = this.rows.get(lane)!,
                    last = groups.at(-1)
                if (last != null && last[0][0] === mark[0]) last.push(mark)
                else groups.push([mark])
            }
        }
        indexMarks()
        this.connect(this.model.properties.marks.change, indexMarks)
        indexDurations()
        this.connect(this.model.properties.durations.change, indexDurations)
        for (const prop of [this.model.properties.preview, this.model.properties.pinned])
            this.connect(prop.change, () => this.updateGuide())
        const invalidate = () => {
            this.lastPaint = ""
            this.host.hidden = !this.model.visible
            this.clearHover()
            this.request_paint()
        }
        const {bands, lanes, types, visible, epoch, marks, durations} = this.model.properties
        for (const prop of [bands, lanes, types, visible, epoch, marks, durations])
            this.connect(prop.change, invalidate)
        this.connect(this.coordinates.x_source.change, () => this.clearHover())
    }

    override remove(): void {
        this.host.remove()
        this.guide.remove()
        super.remove()
    }

    private clearHover(): void {
        this.hoverBand = null
        this.hovered = null
        this.updateGuide()
        this.surface.title = ""
    }

    private interact(e: MouseEvent, click: boolean): void {
        const rect = this.surface.getBoundingClientRect()
        const x = e.clientX - rect.left
        const lane = Math.floor((e.clientY - rect.top + this.host.scrollTop) / rowHeight)
        const scale = this.coordinates.x_scale
        const time = scale.invert(x)
        const previous = this.hoverBand
        this.clearHover()
        this.hoverBand =
            this.model.bands.find(([a, b, l]) => lane == l && a <= time && time < b) ?? null
        if (previous != this.hoverBand) {
            this.lastPaint = ""
            this.draw()
        }
        if (this.hoverBand != null) {
            const [, , , side, epoch] = this.hoverBand
            this.surface.title = `Step ${"ABC"[side]}, epoch ${epoch + 1}`
            if (click) this.model.picked_epoch = [side, epoch]
            return
        }
        const frame = this.plot_view.frame.bbox
        if (x < frame.left || x > frame.right) return
        const groups = this.rows.get(lane) ?? []
        const screen = scale.s_compute
        const next = lowerBound(groups.length, (i) => Math.floor(screen(groups[i][0][0])) <= x)
        const marks: Mark[] = []
        // Preserve the choice of near-coincident onsets when clicking a tick.
        if (click) {
            for (
                let i = lowerBound(groups.length, (i) => screen(groups[i][0][0]) < x - 2);
                i < groups.length && screen(groups[i][0][0]) <= x + 2;
                i++
            )
                marks.push(...groups[i])
        }
        if (!marks.length && next > 0) marks.push(...groups[next - 1])
        let span: EventSpan | undefined
        const localY = e.clientY - rect.top + this.host.scrollTop - lane * rowHeight
        if (localY >= 15 && localY < 19) {
            const spans = this.model.durations
            // The strip may contain overlapping events or an onset left of the viewport.
            for (
                let i = lowerBound(spans.length, (i) => this.durationEnds[i] <= time);
                i < spans.length && spans[i][0] <= time;
                i++
            ) {
                const candidate = spans[i]
                if (candidate[2] != lane || candidate[1] <= time) continue
                if (span == null) marks.length = 0
                span = candidate
                marks.push([candidate[0], lane, candidate[3], candidate[4], candidate[5]])
            }
        }
        if (!marks.length) return
        const nearest = marks.reduce((a, b) =>
            Math.abs(a[0] - time) <= Math.abs(b[0] - time) ? a : b,
        )
        const extent = (mark: Mark): Extent => {
            const piece = this.eventSpans
                .get(`${mark[2]}:${mark[3]}`)
                ?.find(([a, b]) => a <= mark[0] && mark[0] < b)
            return piece ? [piece[0], piece[1]] : [mark[0], mark[0]]
        }
        this.hovered = span ? [span[0], span[1]] : extent(nearest)
        this.updateGuide()
        this.surface.title = marks
            .map((m) => `${"ABC"[m[2]]} · ${this.model.types[m[4]]}`)
            .join("\n")
        if (click) this.model.picked = marks.map((m) => [m[2], m[3], ...extent(m)])
    }

    private updateGuide(): void {
        const extent =
            this.hovered ?? (this.model.preview.length ? this.model.preview : this.model.pinned)
        if (!extent.length) {
            this.guide.style.display = "none"
            return
        }
        const scale = this.coordinates.x_scale
        const frame = this.plot_view.frame.bbox
        let left = scale.compute(extent[0]),
            width = 1,
            background = "rgba(0,0,0,0.5)"
        if (scale.compute(extent[1]) - left > 1) {
            left = frame.left
            width = frame.width
            const a = Math.max(0, scale.compute(extent[0]) - left)
            const b = Math.min(width, scale.compute(extent[1]) - left)
            background = `linear-gradient(to right,rgba(255,255,255,0.5) ${a}px,rgba(0,0,0,0.3) ${a}px,rgba(0,0,0,0.3) ${b}px,rgba(255,255,255,0.5) ${b}px)`
        }
        // An EEGLAB cut may precede the first sample by half a sample.
        if (
            extent[0] < this.model.domain_start &&
            this.coordinates.x_source.start <= this.model.domain_start
        )
            left = frame.left
        Object.assign(this.guide.style, {
            display: left + width < frame.left || left > frame.right ? "none" : "block",
            background,
            width: `${width}px`,
            left: `${left}px`,
            top: `${frame.top}px`,
            height: `${frame.height}px`,
        })
    }

    protected override _paint(_ctx: Context2d): void {
        this.draw()
    }

    private draw(): void {
        if (!this.host.isConnected) this.plot_view.shadow_el.append(this.host, this.guide)
        this.host.hidden = !this.model.visible
        this.updateGuide()
        if (this.host.hidden) return
        const frame = this.plot_view.frame.bbox
        const total = this.model.lanes.length * rowHeight
        const h = Math.min(114, total)
        const range = this.coordinates.x_source
        const geometry = [
            frame.left,
            frame.right,
            frame.top,
            range.start,
            range.end,
            this.host.scrollTop,
            window.devicePixelRatio,
        ].join(",")
        if (this.lastPaint == geometry) return
        this.lastPaint = geometry
        Object.assign(this.host.style, {
            top: `${Math.max(0, frame.top - 28 - h)}px`,
            width: `${frame.right}px`,
            height: `${h}px`,
        })
        this.spacer.style.height = `${total - h}px`
        const w = this.host.clientWidth
        const ratio = window.devicePixelRatio || 1
        if (
            this.surface.width != Math.round(w * ratio) ||
            this.surface.height != Math.round(h * ratio)
        ) {
            this.surface.width = Math.round(w * ratio)
            this.surface.height = Math.round(h * ratio)
            this.surface.style.width = `${w}px`
            this.surface.style.height = `${h}px`
        }
        const ctx = this.surface.getContext("2d")!
        ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
        ctx.clearRect(0, 0, w, h)
        ctx.translate(0, -this.host.scrollTop)
        ctx.font = "11px sans-serif"
        ctx.textBaseline = "middle"
        const scale = this.coordinates.x_scale,
            screen = scale.s_compute
        const visible = (lane: number) =>
            (lane + 1) * rowHeight > this.host.scrollTop &&
            lane * rowHeight < this.host.scrollTop + h
        for (const [lane, label] of this.model.lanes.entries()) {
            if (!visible(lane)) continue
            ctx.fillStyle = "#374151"
            ctx.fillText(label, 2, lane * rowHeight + 9, Math.max(1, frame.left - 4))
        }
        ctx.save()
        ctx.beginPath()
        ctx.rect(frame.left, this.host.scrollTop, frame.width, h)
        ctx.clip()
        for (const band of this.model.bands) {
            const [a, b, lane, side, epoch] = band
            if (!visible(lane)) continue
            const left = screen(a),
                right = screen(b)
            if (right < frame.left || left > frame.right) continue
            ctx.fillStyle =
                this.model.epoch[0] == side && this.model.epoch[1] == epoch
                    ? "#888"
                    : this.hoverBand == band
                      ? "#aaa"
                      : epoch % 2
                        ? "#e5e7eb"
                        : "#fff"
            ctx.fillRect(left, lane * rowHeight + 2, right - left, 14)
            ctx.strokeStyle = "#aaa"
            ctx.strokeRect(left, lane * rowHeight + 2, right - left, 14)
            if (right - left > 32) {
                ctx.fillStyle = "#222"
                ctx.fillText(String(epoch + 1), left + 3, lane * rowHeight + 9)
            }
        }
        // Marks are sorted once when the comparison changes. Skip offscreen
        // events by binary search; zooming and panning do not contact Python.
        const low = scale.invert(frame.left),
            high = scale.invert(frame.right)
        ctx.fillStyle = "#94a3b8"
        const spans = this.bars
        for (
            let i = lowerBound(spans.length, (i) => this.barEnds[i] <= low);
            i < spans.length && spans[i][0] <= high;
            i++
        ) {
            const [a, b, lane] = spans[i]
            if (visible(lane))
                ctx.fillRect(screen(a), lane * rowHeight + 16, screen(b) - screen(a), 2)
        }
        for (const [lane, groups] of this.rows) {
            if (!visible(lane)) continue
            const lo =
                low <= this.model.domain_start
                    ? 0
                    : lowerBound(groups.length, (i) => groups[i][0][0] < low)
            const y = lane * rowHeight
            ctx.fillStyle = "#374151"
            for (let i = lo; i < groups.length && groups[i][0][0] <= high; i++) {
                const group = groups[i]
                const x = Math.max(frame.left, screen(group[0][0]))
                const next =
                    i + 1 < groups.length
                        ? Math.min(frame.right, screen(groups[i + 1][0][0]))
                        : frame.right
                ctx.fillRect(x, y + 2, 1, 14)
                const space = next - x - 4
                if (space >= 3) {
                    const text = eventLabel(
                        ctx,
                        group.map((m) => this.model.types[m[4]]),
                        space,
                    )
                    if (text) {
                        ctx.fillText(text, x + 2, y + 9)
                    }
                }
            }
        }
        ctx.restore()
    }
}

export namespace EventGutter {
    export type Attrs = p.AttrsOf<Props>
    export type Props = Renderer.Props & {
        domain_start: p.Property<number>
        marks: p.Property<Mark[]>
        durations: p.Property<EventSpan[]>
        bands: p.Property<Band[]>
        lanes: p.Property<string[]>
        types: p.Property<string[]>
        picked: p.Property<[number, number, number, number][]>
        preview: p.Property<number[]>
        pinned: p.Property<number[]>
        picked_epoch: p.Property<number[]>
        epoch: p.Property<number[]>
    }
}
export interface EventGutter extends EventGutter.Attrs {}
export class EventGutter extends Renderer {
    static __module__ = "venn_ts.event_gutter"
    declare properties: EventGutter.Props
    static {
        this.prototype.default_view = EventGutterView
        this.define<EventGutter.Props>(({List, Tuple, Float, Int, Str}) => ({
            domain_start: [Float, 0],
            marks: [List(Tuple(Float, Int, Int, Int, Int)), []],
            durations: [List(Tuple(Float, Float, Int, Int, Int, Int)), []],
            bands: [List(Tuple(Float, Float, Int, Int, Int)), []],
            lanes: [List(Str), []],
            types: [List(Str), []],
            picked: [List(Tuple(Int, Int, Float, Float)), []],
            preview: [List(Float), []],
            pinned: [List(Float), []],
            picked_epoch: [List(Int), []],
            epoch: [List(Int), []],
        }))
    }
}
