"""Browser smoke coverage of every page and each rendered content family."""

from io import BytesIO
import re

import numpy as np
import pytest
from PIL import Image
from playwright.sync_api import expect


PARTICIPANT = "1001P_dummy_intake"
QUERY = f"?source=dummy&participant={PARTICIPANT}"


def visit(page, dashboard_url, path):
    response = page.goto(dashboard_url + path)
    assert response.status == 200


def test_home_dataset_and_participant_selection(page, dashboard_url):
    visit(page, dashboard_url, "/")
    page.locator("#source-select").select_option("dummy")
    expect(page.get_by_role("heading", name="Dataset Overview")).to_be_visible()
    page.get_by_role("link", name="Participant", exact=True).click()
    expect(page.locator("#participant-select")).to_be_visible()
    page.locator("#participant-select").select_option(PARTICIPANT)
    expect(page.get_by_role("columnheader", name="Total", exact=True)).to_be_visible()
    expect(page.get_by_role("cell", name="3_fine_clean", exact=True)).to_be_visible()
    expect(page.locator("#channel-statistics-table table")).to_be_visible(timeout=30000)
    page.locator("#statistics-step").select_option("2")
    expect(
        page.locator("#channel-statistics-table").get_by_role(
            "columnheader", name="Step set", exact=True
        )
    ).to_have_count(0)
    expect(
        page.locator("#channel-statistics-table td[aria-label]").first
    ).to_be_visible()


def test_explicit_config_hides_setup(page, dashboard_url):
    visit(page, dashboard_url, "/setup")
    expect(page.locator("#source-select")).to_be_visible()
    expect(page.locator("#source-settings-button")).to_have_count(0)
    assert (
        page.request.post(
            dashboard_url + "/setup/remove", data={"name": "dummy"}
        ).status
        == 403
    )


def test_managed_setup_and_dialog_refresh(page, managed_dashboard):
    url, source, directory = managed_dashboard
    visit(page, url, "/")
    expect(page.get_by_role("heading", name="Data sources")).to_be_visible()
    expect(page.get_by_text("No sources configured yet.")).to_be_visible()

    page.get_by_role("textbox", name="Directory").fill(str(source))
    page.get_by_role("button", name="Add source").click()
    expect(page.get_by_role("table")).to_contain_text(str(source))
    config_files = list(directory.rglob("config.toml"))
    assert len(config_files) == 1
    config_path = config_files[0]
    page.get_by_role("link", name="Open dashboard").click()
    expect(page.locator("#source-select option")).to_have_count(2)
    page.locator("#source-select").select_option("TAPPED")
    expect(page.get_by_role("heading", name="Dataset Overview")).to_be_visible()

    page.get_by_role("link", name="Manage data sources").click()
    dialog = page.get_by_role("dialog", name="Manage data sources")
    expect(dialog).to_be_visible()
    second = directory / "second-source"
    (second / "1_load").mkdir(parents=True)
    dialog.get_by_role("textbox", name="Directory").fill(str(second))
    dialog.get_by_role("button", name="Add source").click()
    expect(dialog.get_by_role("table")).to_contain_text(str(second))
    dialog.get_by_role("button", name="Done").click()
    expect(page.locator("#source-select option")).to_have_count(3)
    expect(page.get_by_role("heading", name="Dataset Overview")).to_be_visible()

    page.get_by_role("link", name="Manage data sources").click()
    expect(dialog).to_be_visible()
    dialog.get_by_role("button", name="Remove").first.click()
    expect(dialog.locator("tbody tr")).to_have_count(1)
    dialog.get_by_role("button", name="Done").click()
    expect(page.locator("#source-select option")).to_have_count(2)
    expect(page).to_have_url(url + "/")

    page.get_by_role("link", name="Manage data sources").click()
    expect(dialog).to_be_visible()
    dialog.get_by_role("button", name="Remove").click()
    expect(dialog.get_by_text("No sources configured yet.")).to_be_visible()
    dialog.get_by_role("button", name="Done").click()
    expect(page.get_by_role("heading", name="Data sources")).to_be_visible()
    assert config_path.read_text() == "[sources]\n"


def test_statistics_fragment(page, dashboard_url):
    visit(page, dashboard_url, "/participant/statistics" + QUERY)
    expect(page.get_by_role("table")).to_be_visible()
    expect(page.get_by_role("rowheader", name="Mean", exact=True)).to_have_count(3)


@pytest.mark.parametrize(
    "participant,step", [(PARTICIPANT, "1"), ("1002P_dummy_intake", "3")]
)
def test_classic_eeg(page, dashboard_url, participant, step):
    visit(
        page,
        dashboard_url,
        f"/participant/overview?source=dummy&participant={participant}",
    )
    page.get_by_role("link", name="Classic EEG viewer").click()
    expect(page.locator("#step-select")).to_be_visible()
    page.locator("#step-select").select_option(step)
    expect(page.locator("canvas").first).to_be_visible(timeout=30000)
    expect(page.locator("#yaxis-select")).to_be_visible()


def test_step_without_participant_recording(page, dashboard_url):
    query = "?source=dummy&participant=1002P_dummy_intake"
    visit(page, dashboard_url, "/participant/overview" + query)
    expect(page.locator("#channel-statistics-table table")).to_be_visible()
    page.locator("#statistics-step").select_option("1")
    expect(page.locator("#channel-statistics-table")).to_contain_text(
        "No usable recordings"
    )

    page.get_by_role("link", name="Classic EEG viewer").click()
    with page.expect_navigation() as navigation:
        page.locator("#step-select").select_option("1")
    assert navigation.value.status == 200
    expect(
        page.get_by_role("status").filter(has_text="No recording is available")
    ).to_be_visible()
    expect(page.locator("#step-select")).to_have_value("1")

    page.locator("#step-select").select_option("3")
    expect(page.locator("canvas").first).to_be_visible(timeout=30000)
    assert (
        page.request.get(
            dashboard_url + "/participant/step-sets" + query + "&step_set=99"
        ).status
        == 404
    )


def wait_for_venn_tiles(page):
    page.wait_for_function(
        """() => window.Bokeh?.documents.some(doc =>
            [...doc.all_models].some(m => m.type === "venn_ts.renderer.VennTimeSeriesRenderer"
                && m.ready && !m.error && Bokeh.index.find_one(m)?.gpu_tiles.size > 0))""",
        timeout=60000,
    )


def test_venndiff_eeg(page, dashboard_url):
    visit(page, dashboard_url, "/participant/overview" + QUERY)
    autoload = []
    autoload_url = re.compile(r"/venn-time-series/autoload\.js\?")
    page.route(autoload_url, lambda route: autoload.append(route))
    with page.expect_request(autoload_url):
        page.locator("#viewer").get_by_role("link", name="Venndiff EEG viewer").click()
    preparing = page.get_by_role("status").filter(has_text="Preparing EEG overview...")
    expect(preparing).to_be_visible()
    expect(page.get_by_role("link", name="Classic EEG viewer")).to_be_visible()
    autoload.pop().continue_()
    expect(page.locator(".bokeh-host canvas").first).to_be_visible(timeout=60000)
    expect(preparing).to_be_hidden()
    step_selectors = page.locator("select:visible").filter(
        has=page.locator('option[value="1"]')
    )
    expect(step_selectors).to_have_count(2)
    expect(step_selectors.nth(0)).to_have_value("1")
    expect(step_selectors.nth(1)).to_have_value("2")
    wait_for_venn_tiles(page)


@pytest.mark.parametrize(
    "path,figure",
    [
        ("/participant/step-sets" + QUERY + "&step_set=1", ".mpl-figure-root"),
        ("/participant/venn-time-series" + QUERY, ".bokeh-host > div > .bk-Column"),
    ],
    ids=["classic", "venndiff"],
)
def test_eeg_viewer_fills_viewport_or_scrolls_page(page, dashboard_url, path, figure):
    page.set_viewport_size({"width": 1280, "height": 420})
    visit(page, dashboard_url, path)
    expect(page.locator(f"{figure} canvas").first).to_be_visible(timeout=60000)
    page.wait_for_function(
        """selector => {
            const bounds = document.querySelector(selector).getBoundingClientRect()
            return bounds.height >= 500 && bounds.bottom > innerHeight
        }""",
        arg=figure,
    )
    page.wait_for_function(
        """selector => {
            // The figure can still resize after its first canvas becomes visible.
            scrollTo(0, document.scrollingElement.scrollHeight)
            return scrollY > 0 &&
                document.querySelector(selector).getBoundingClientRect().bottom <= innerHeight + 1
        }""",
        arg=figure,
    )

    page.set_viewport_size({"width": 1280, "height": 900})
    page.wait_for_function(
        """selector =>
            Math.abs(document.querySelector(selector).getBoundingClientRect().bottom - innerHeight) <= 1 &&
            document.scrollingElement.scrollHeight === innerHeight""",
        arg=figure,
    )


def test_venndiff_deepest_zoom_stays_on_screen(page, dashboard_url):
    visit(page, dashboard_url, "/participant/overview" + QUERY)
    page.locator("#viewer").get_by_role("link", name="Venndiff EEG viewer").click()
    expect(page.locator(".bokeh-host canvas").first).to_be_visible(timeout=60000)
    wait_for_venn_tiles(page)

    def model_state(expression):
        return page.evaluate(f"""() => {{
            const models = Bokeh.documents.flatMap(doc => [...doc.all_models])
            {expression}
        }}""")

    # Dummy data runs at 100 Hz: the floor keeps 16 pixels per sample on a
    # 1200 px nominal frame, i.e. a 0.75 s span.
    state = model_state("""
        const figure = models.find(m => m.x_range && m.x_range.min_interval > 0)
        return {min_interval: figure.x_range.min_interval,
                span: figure.x_range.end - figure.x_range.start}
    """)
    assert state["min_interval"] == pytest.approx(0.75)
    assert state["span"] > state["min_interval"]

    # Range.min_interval only constrains tool-driven updates, so the
    # scrollbar clamps itself: dragging it below the floor leaves the x
    # span at the floor instead of collapsing into the blank regime.
    page.evaluate("""() => {
        const scrollbar = Bokeh.documents.flatMap(doc => [...doc.all_models])
            .find(m => m.type === "RangeSlider" && m.orientation === "horizontal")
        scrollbar.value = [2.0, 2.2]
    }""")
    page.wait_for_timeout(100)
    span = model_state("""
        const figure = models.find(m => m.x_range && m.x_range.min_interval > 0)
        return figure.x_range.end - figure.x_range.start
    """)
    assert span == pytest.approx(0.75, rel=0.05)

    # At the floor the Venn layer alone still paints: with the line layer
    # off, every column shows the previous entry's degenerate value as a
    # step mark.  Both dummy steps carry identical values, so the marks use
    # the active palette's overlap color; compare against a Venn-off baseline to
    # cancel axes and grid.
    page.evaluate("""() => {
        const models = Bokeh.documents.flatMap(doc => [...doc.all_models])
        const figure = models.find(m => m.x_range && m.x_range.min_interval > 0)
        const renderer = models.find(
            m => m.type === "venn_ts.renderer.VennTimeSeriesRenderer")
        figure.y_range.setv({start: figure.y_range.bounds[0],
                             end: figure.y_range.bounds[1]})
        figure.x_range.setv({start: 2.12, end: 2.87})
        renderer.lines_visible = false
    }""")
    page.wait_for_function(
        """() => Bokeh.documents.some(doc =>
        [...doc.all_models].some(model =>
            model.type === "venn_ts.renderer.VennTimeSeriesRenderer" && model.ready &&
            model.venn_visible && !model.lines_visible && model.error === ""))""",
        timeout=60000,
    )
    page.wait_for_timeout(250)
    box = page.locator(".bk-Figure canvas.bk-layer").first.bounding_box()

    overlap_color = model_state("""
        const renderer = models.find(
            m => m.type === "venn_ts.renderer.VennTimeSeriesRenderer")
        return renderer.palette[3]
    """)
    overlap_rgb = np.array([int(overlap_color[i : i + 2], 16) for i in (1, 3, 5)])

    def overlap_pixel_count():
        shot = page.screenshot(clip=box)
        image = np.asarray(Image.open(BytesIO(shot)).convert("RGB"))
        return int((np.abs(image.astype(int) - overlap_rgb) < 30).all(axis=-1).sum())

    with_venn = overlap_pixel_count()
    page.evaluate("""() => {
        const renderer = Bokeh.documents.flatMap(doc => [...doc.all_models])
            .find(m => m.type === "venn_ts.renderer.VennTimeSeriesRenderer")
        renderer.venn_visible = false
    }""")
    page.wait_for_timeout(250)
    without_venn = overlap_pixel_count()
    assert with_venn - without_venn > 100


@pytest.mark.parametrize(
    "function,step,step_set,step_label,count",
    [
        ("CTAP_peek_data", "set1_fun1", "1_load", "Step 1", 2),
        ("CTAP_peek_data", "set3_fun5", "3_fine_clean", "Step 5", 1),
        (
            "CTAP_blink2event",
            "set3_fun1-blinkERP",
            "3_fine_clean",
            "Step 1 (blinkERP)",
            1,
        ),
    ],
)
def test_quality_control_images(
    page, dashboard_url, function, step, step_set, step_label, count
):
    visit(page, dashboard_url, "/participant/overview" + QUERY)
    page.get_by_role("link", name="Quality control", exact=True).click()
    page.get_by_label("Function:").select_option(function)
    step_select = page.get_by_label("Step:", exact=True)
    step_select.select_option(step)
    expect(page).to_have_url(re.compile(rf"[?&]step={re.escape(step)}(?:&|$)"))
    expect(step_select).to_have_value(step)
    expect(
        step_select.locator(f'optgroup[label="{step_set}"] option[value="{step}"]')
    ).to_have_text(step_label)
    plot = page.get_by_label("Plot:").input_value()
    visit(
        page,
        dashboard_url,
        "/participant/quality-control"
        + QUERY
        + f"&function={function}&step={step}&plot={plot}",
    )
    images = page.locator("#peek-content img")
    expect(images).to_have_count(count)
    for image in images.all():
        expect(image).to_be_visible()
        expect(image).to_have_js_property("complete", True)
        assert image.evaluate("img => img.naturalWidth") > 0


def test_logs(page, dashboard_url):
    visit(page, dashboard_url, "/participant/overview" + QUERY)
    page.get_by_role("link", name="Logs", exact=True).click()
    page.locator("#log-select").select_option(f"logs/CTAP_load_data/{PARTICIPANT}.log")
    expect(page.locator("#log-content pre")).to_contain_text("Processing completed.")
    expect(page.get_by_role("tab", name="Table")).to_have_count(0)
    raw = page.locator("#log-content pre").locator("..")
    assert raw.evaluate("element => element.scrollWidth > element.clientWidth")

    page.locator("#log-select").select_option(f"logs/log_stats/{PARTICIPANT}_stats.dat")
    expect(page.get_by_role("tab", name="Table")).to_have_attribute(
        "aria-selected", "true"
    )
    expect(page.locator("#log-table-tab")).to_have_attribute("href", "#log-table")
    expect(page.locator("#log-original-tab")).to_have_attribute("href", "#log-original")
    assert page.locator("#log-view-tabs").evaluate(
        """bar => {
            const navigation = document.querySelector('#viewer > div:first-child');
            const selected = navigation.querySelector('div:last-child');
            const barBounds = bar.getBoundingClientRect();
            const navBounds = navigation.getBoundingClientRect();
            return barBounds.x === navBounds.x && barBounds.width === navBounds.width
                && getComputedStyle(bar).backgroundColor === getComputedStyle(navigation).backgroundColor
                && getComputedStyle(bar.querySelector('#log-table-tab').parentElement).backgroundColor
                    === getComputedStyle(selected).backgroundColor;
        }"""
    )
    expect(page.locator("#log-table .tabulator-col-title")).to_have_text(
        ["Row", "range", "M"]
    )
    table_rows = page.locator("#log-table .tabulator-row")
    first_page_size = table_rows.count()
    assert 1 < first_page_size < 45
    expect(page.locator("#log-table")).to_contain_text("A1")
    expect(page.locator("#log-table")).to_contain_text("114.57")
    expect(page.locator("#log-table .tabulator-page-counter")).to_contain_text(
        f"{first_page_size} of 45"
    )
    assert page.locator("#log-table").evaluate(
        """table => Math.abs(table.getBoundingClientRect().bottom - window.innerHeight) <= 1
            && document.documentElement.scrollHeight <= window.innerHeight + 1"""
    )
    page.set_viewport_size({"width": 900, "height": 600})
    # The fit is recalculated from a resize handler, so the table redraws
    # asynchronously.
    page.wait_for_function(
        "rows => document.querySelectorAll('#log-table .tabulator-row').length < rows",
        arg=first_page_size,
    )
    smaller_page_size = table_rows.count()
    assert 1 <= smaller_page_size < first_page_size
    assert page.locator("#log-table").evaluate(
        """table => Math.abs(table.getBoundingClientRect().bottom - window.innerHeight) <= 1
            && document.documentElement.scrollHeight <= window.innerHeight + 1"""
    )
    page.locator('#log-table .tabulator-page[data-page="next"]').click()
    expect(page.locator("#log-table")).to_contain_text(f"A{smaller_page_size + 1}")
    frozen_height = page.locator("#log-table").evaluate("table => table.offsetHeight")
    frozen_page_size = table_rows.count()
    page.set_viewport_size({"width": 1100, "height": 800})
    assert (
        page.locator("#log-table").evaluate("table => table.offsetHeight")
        == frozen_height
    )
    assert table_rows.count() == frozen_page_size
    page.locator('#log-table .tabulator-page[data-page="first"]').click()
    assert table_rows.count() > smaller_page_size
    assert page.locator("#log-table").evaluate(
        """table => Math.abs(table.getBoundingClientRect().bottom - window.innerHeight) <= 1
            && document.documentElement.scrollHeight <= window.innerHeight + 1"""
    )
    page.get_by_role("tab", name="Original").click()
    expect(page.locator("#log-content pre")).to_be_visible()
    expect(page.locator("#log-content pre")).to_contain_text("A2\t56.19\t-0.008")
    expect(page.locator("#log-table")).to_be_hidden()
    page.set_viewport_size({"width": 1024, "height": 700})
    page.get_by_role("tab", name="Table").click()
    expect(page.locator("#log-table")).to_be_visible()
    assert page.locator("#log-table").evaluate(
        """table => Math.abs(table.getBoundingClientRect().bottom - window.innerHeight) <= 1
            && document.documentElement.scrollHeight <= window.innerHeight + 1"""
    )

    page.locator("#log-select").select_option(
        f"logs/log_stats/{PARTICIPANT}_malformed.dat"
    )
    expect(page.get_by_role("tab", name="Table")).to_have_count(0)
    expect(page.locator("#log-content pre")).to_contain_text("A1\t114.57")


def test_cache_progress_across_navigation(page, dashboard_url):
    from ctapdash.webapp import templates

    status = {
        "state": "scanning",
        "completed": 0,
        "total": 0,
        "dataset": "dummy",
        "operation": None,
        "failed": 0,
        "error": None,
    }
    template = templates.env.get_template("_cache_progress.html")
    sockets = []

    def connect(socket):
        sockets.append(socket)
        socket.send(template.render(status=status))

    page.route_web_socket("**/cache-status", connect)
    visit(page, dashboard_url, "/setup")
    indicator = page.locator("#cache-progress")
    expect(indicator).to_be_hidden()
    # Wait for the extension's socket before pushing an update.
    page.wait_for_function("document.querySelector('[ws-connect]') != null")
    assert sockets
    status.update(state="warming", completed=2, total=5, operation="transpose")
    sockets[-1].send(template.render(status=status))
    expect(indicator).to_be_visible()
    expect(indicator).to_contain_text("2/5")
    expect(page.locator("#cache-progress-bar")).to_have_attribute("value", "2")
    visit(page, dashboard_url, "/")
    expect(indicator).to_be_visible()
    connections = len(sockets)
    page.locator("#source-select").select_option("dummy")
    expect(page.get_by_role("heading", name="Dataset Overview")).to_be_visible()
    expect(indicator).to_have_count(1)
    expect(indicator).to_contain_text("2/5")
    assert len(sockets) == connections + 1  # Dataset selection is a full navigation.
    visit(page, dashboard_url, "/participant/overview" + QUERY)
    expect(indicator).to_be_visible()
    expect(page.locator("#channel-statistics-table table")).to_be_visible()
    connections = len(sockets)
    page.locator("#statistics-step").select_option("2")
    expect(
        page.locator("#channel-statistics-table").get_by_role(
            "columnheader", name="Step set", exact=True
        )
    ).to_have_count(0)
    expect(indicator).to_have_count(1)
    assert len(sockets) == connections  # A fragment update retains the connection.
    bar = page.locator("#cache-progress-bar")
    for width in (1280, 320):
        page.set_viewport_size({"width": width, "height": 720})
        status.update(completed=9, total=100, dataset="dummy", operation="transpose")
        sockets[-1].send(template.render(status=status))
        expect(bar).to_have_attribute("value", "9")
        card_box = indicator.bounding_box()
        bar_box = bar.bounding_box()
        assert card_box["width"] == min(384, width - 32)
        assert card_box["x"] + card_box["width"] == width - 16

        status.update(
            completed=10, dataset="long dataset " * 10, operation="statistics"
        )
        sockets[-1].send(template.render(status=status))
        expect(bar).to_have_attribute("value", "10")
        assert indicator.bounding_box() == card_box
        assert bar.bounding_box() == bar_box

    for state in ("failed", "idle", "scanning"):
        status.update(state=state)
        sockets[-1].send(template.render(status=status))
        expect(indicator).to_be_hidden()
    status.update(state="warming")
    sockets[-1].send(template.render(status=status))
    expect(indicator).to_be_visible()
    sockets[-1].close(code=1000)
    expect(indicator).to_be_hidden()


def test_real_cache_websocket_snapshot(dashboard_url):
    from websockets.sync.client import connect

    url = dashboard_url.replace("http://", "ws://") + "/cache-status"
    with connect(url, proxy=None) as connection:
        markup = connection.recv(timeout=10)
        assert 'id="cache-progress"' in markup
        assert 'hx-swap-oob="true"' in markup
        assert "hidden" in markup or "Warming caches" in markup


@pytest.mark.parametrize("dashboard_url", ["cold_overview"], indirect=True)
def test_venndiff_cold_start(page, dashboard_url):
    url, release = dashboard_url
    visit(page, url, "/participant/venn-time-series" + QUERY)
    page.evaluate("window.originalPage = true")
    try:
        expect(
            page.get_by_text("Preparing EEG overview...", exact=True).last
        ).to_be_visible()
        expect(page.get_by_text("Hide controls", exact=False).first).to_be_visible(
            timeout=10000
        )
        expect(page.locator(".bokeh-host canvas").first).to_be_visible()
        page.evaluate("""() => {
            const plot = Bokeh.documents[0].get_model_by_name("preparing-plot")
            window.preparingView = Bokeh.index.find_one(plot)
        }""")
        expect(page.get_by_role("button", name="Select channels")).to_be_disabled()
    finally:
        release.touch()
    wait_for_venn_tiles(page)
    assert page.evaluate("window.originalPage")
    expect(page.get_by_text("Preparing EEG overview...", exact=True)).to_be_hidden()

    assert page.evaluate("""() => {
        const plot = Bokeh.documents[0].get_model_by_name("comparison-plot")
        return window.preparingView === Bokeh.index.find_one(plot)
    }""")
    expect(page.get_by_role("button", name="Select channels")).to_be_enabled()


@pytest.mark.parametrize("dashboard_url", ["failed_overview"], indirect=True)
def test_venndiff_failed_overview(page, dashboard_url):
    url, release = dashboard_url
    visit(page, url, "/participant/venn-time-series" + QUERY)
    try:
        expect(page.locator(".bokeh-host canvas").first).to_be_visible(timeout=10000)
    finally:
        release.write_text("fail")
    expect(
        page.get_by_text("No usable step sets are available for this participant.")
    ).to_be_visible(timeout=30000)
    expect(page.get_by_text("Preparing EEG overview...", exact=True)).to_be_hidden()


@pytest.mark.parametrize("dashboard_url", ["single"], indirect=True)
def test_single_instance_participant_table(page, dashboard_url):
    with page.expect_request("**/overview/participants?source=dummy") as request:
        visit(page, dashboard_url, "/overview?source=dummy")
    assert request.value.headers["hx-request"] == "true"
    table = page.locator("#overview-participants table")
    expect(table.get_by_role("cell", name="1_clean")).to_be_visible()
    expect(table.get_by_role("columnheader", name="Instance")).to_have_count(0)
    pending = table.get_by_role("row").filter(has_text="pending")
    expect(pending.get_by_role("link", name="pending")).to_be_visible()
    expect(pending).to_contain_text("No recordings")


@pytest.mark.parametrize("dashboard_url", ["branches"], indirect=True)
def test_quality_control_branch_shares_filter_bar(page, dashboard_url):
    visit(
        page,
        dashboard_url,
        "/participant/quality-control?source=dummy&participant=case&instance=fast/blink",
    )
    filters = page.get_by_role("group", name="Quality control filters")
    branch = filters.get_by_label("Pipeline branch:")
    expect(filters.get_by_label("Function:")).to_be_visible()
    expect(branch).to_have_value("fast/blink")
    branch.select_option("slow/blink")
    expect(page).to_have_url(re.compile("instance=slow%2Fblink"))
    expect(branch).to_have_value("slow/blink")


@pytest.mark.parametrize("dashboard_url", ["branches"], indirect=True)
def test_study_navigation_and_bookmarked_branch(page, dashboard_url):
    visit(page, dashboard_url, "/overview?source=dummy")
    expect(page.get_by_text("3 pipelines, 4 instances")).to_be_visible()
    expect(page.get_by_role("heading", name="Pipeline tree")).to_be_visible()
    expect(page.get_by_role("img", name="Output directory present")).to_have_count(2)
    expect(page.get_by_role("img", name="Output directory missing")).to_have_count(2)
    expect(
        page.get_by_text("1_clean (1 func, checkpointed)", exact=True)
    ).to_have_count(4)
    table = page.locator("#overview-participants table")
    expect(table.get_by_role("columnheader", name="Instance")).to_be_visible()
    for key, samples in [("fast/blink", "512"), ("slow/blink", "640")]:
        row = table.get_by_role("row").filter(has_text=key)
        for value in ("1", "1_clean", samples):
            expect(
                row.get_by_role("cell", name=value, exact=True).first
            ).to_be_visible()
    expect(table.get_by_role("cell", name="2304", exact=True)).to_be_visible()
    page.get_by_role("link", name="case", exact=True).click()
    labels = ["fast/blink/1_clean", "slow/blink/1_clean"]
    for label, samples in zip(labels, ["512", "640"], strict=True):
        row = page.get_by_role("row").filter(has=page.get_by_role("link", name=label))
        expect(row.get_by_role("cell", name=samples, exact=True)).to_be_visible()
    expect(page.locator("#channel-statistics-table table")).to_be_visible(timeout=30000)
    page.locator("#statistics-step").select_option(labels[1])
    expect(page.locator("#channel-statistics-table table")).to_be_visible(timeout=30000)
    page.get_by_role("link", name=labels[0], exact=True).click()
    expect(page.locator("#step-select")).to_have_value(labels[0])
    page.get_by_role("link", name="Venndiff EEG viewer").click()
    wait_for_venn_tiles(page)
    for index, slot in enumerate(["step-a", "step-b"]):
        selected, options = page.evaluate(
            """name => {
            const s = Bokeh.documents[0].get_model_by_name(name);
            return [s.value,s.options];
        }""",
            slot,
        )
        assert selected == labels[index]
        assert options == labels
    visit(
        page,
        dashboard_url,
        "/participant/log?source=dummy&participant=case&log=slow/blink/tppd/logs/CTAP_peek_data/case.log",
    )
    expect(page.get_by_text("slow branch log")).to_be_visible()
