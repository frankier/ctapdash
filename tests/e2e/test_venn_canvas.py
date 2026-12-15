"""Live WebGL composition and Bokeh's separate Save/Copy path."""

from base64 import b64decode
from io import BytesIO

import numpy as np
from PIL import Image
from playwright.sync_api import expect

from tests.e2e.test_domains import MODELS, open_viewer, ready, state

PLOT = f"Bokeh.index.find_one({MODELS}.find(m => m.name === 'comparison-plot' && Bokeh.index.find_one(m)))"


def trace_pixels(png):
    # Guides, labels and background are grayscale. Only the Venn traces use color.
    image = np.asarray(Image.open(BytesIO(png)).convert("RGB"))
    return np.count_nonzero(np.ptp(image, axis=2) > 80)


def test_dedicated_canvas_zoom_resize_and_export(e2e_browser, dashboard_url):
    page = e2e_browser.new_page(device_scale_factor=2)
    open_viewer(page, dashboard_url)
    surface = page.locator("canvas.venn-webgl")
    expect(surface).to_be_visible()
    expect(surface).to_have_css("pointer-events", "none")
    assert trace_pixels(surface.screenshot()) > 100

    before = state(page)["range"]
    box = surface.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, -120)
    page.wait_for_function(
        f"span => {{ const r = {PLOT}.model.x_range; return r.end - r.start < span }}",
        arg=before[1] - before[0],
    )
    ready(page)
    page.set_viewport_size({"width": 1050, "height": 780})
    page.wait_for_function(
        f"""oldWidth => {{
            const plot = {PLOT}, frame = plot.frame.bbox
            const canvas = plot.canvas_view.overlays.el.previousElementSibling
            return canvas.matches('canvas.venn-webgl') && frame.width !== oldWidth &&
                canvas.width === Math.round(frame.width * 2) &&
                canvas.height === Math.round(frame.height * 2) &&
                canvas.offsetLeft === Math.round(frame.left) &&
                canvas.offsetTop === Math.round(frame.top)
        }}""",
        arg=box["width"],
    )
    assert trace_pixels(surface.screenshot()) > 100

    def exported_pixels():
        url = page.evaluate(f"() => {PLOT}.export().canvas.toDataURL()")
        return trace_pixels(b64decode(url.split(",")[1]))

    assert exported_pixels() > 100
    page.evaluate(
        f"() => {PLOT}.model.renderers.find(m => 'venn_visible' in m).venn_visible = false"
    )
    expect(surface).to_be_hidden()
    assert exported_pixels() == 0
    page.close()


def test_webgl_context_restore(page, dashboard_url):
    open_viewer(page, dashboard_url)
    surface = page.locator("canvas.venn-webgl")
    expect(surface).to_be_visible()
    surface.evaluate("""canvas => new Promise(resolve => {
        const ext = canvas.getContext("webgl").getExtension("WEBGL_lose_context")
        canvas.addEventListener("webglcontextlost", () => setTimeout(() => ext.restoreContext(), 0), {once: true})
        canvas.addEventListener("webglcontextrestored", () => resolve(), {once: true})
        ext.loseContext()
    })""")
    ready(page)
    assert trace_pixels(surface.screenshot()) > 100


def test_zoom_reuses_channel_geometry_and_batches_draws(page, dashboard_url):
    open_viewer(page, dashboard_url)
    surface = page.locator("canvas.venn-webgl")
    expect(surface).to_be_visible()
    # Both channels fit in a single tile. A new range only changes uniforms.
    surface.evaluate("""canvas => {
        const gl = canvas.getContext("webgl")
        const draw = gl.drawArrays.bind(gl), upload = gl.bufferData.bind(gl)
        window.draws = []
        window.uploads = 0
        gl.drawArrays = (mode, first, count) => {
            window.draws.push(count)
            draw(mode, first, count)
        }
        gl.bufferData = (...args) => {
            window.uploads++
            upload(...args)
        }
    }""")
    box = surface.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, -120)
    page.wait_for_function("() => window.draws.length > 0")
    assert set(page.evaluate("window.draws")) == {12}
    assert page.evaluate("window.uploads") == 0
