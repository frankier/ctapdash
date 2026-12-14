from ctapdash.io.paths import ObservationData, StudyObservation


def _comparison_channel_geometry(extrema, mode):
    """Map source amplitudes into stacked channel-lane coordinates.

    The first recording supplies the nominal range. This makes excursions
    introduced by a later processing step visible according to ``mode``.
    """
    if mode not in {"overplot", "stretch", "normalize"}:
        raise ValueError(f"Unknown plotting mode: {mode}")

    prepared = []
    for bounds in extrema:
        a_min, a_max = bounds[:2]
        nominal_min, nominal_max = float(a_min), float(a_max)
        if nominal_min == nominal_max:
            padding = abs(nominal_min) * 0.05 or 1.0
            nominal_min -= padding
            nominal_max += padding
        actual_min = min(nominal_min, *map(float, bounds[::2]))
        actual_max = max(nominal_max, *map(float, bounds[1::2]))
        prepared.append((nominal_min, nominal_max, actual_min, actual_max))

    geometry = [None] * len(prepared)
    if mode == "stretch":
        cursor = 0.0
        # Put the first selector item at the top of the chart.
        for index in reversed(range(len(prepared))):
            nominal_min, nominal_max, actual_min, actual_max = prepared[index]
            scale = 0.8 / (nominal_max - nominal_min)
            nominal_mid = (nominal_min + nominal_max) / 2
            low = min(-0.4, (actual_min - nominal_mid) * scale)
            high = max(0.4, (actual_max - nominal_mid) * scale)
            offset = cursor + 0.05 - low - nominal_mid * scale
            geometry[index] = {
                "scale": scale,
                "offset": offset,
                "center": nominal_mid * scale + offset,
                "actual_min": actual_min,
                "actual_max": actual_max,
                "outside": actual_min < nominal_min or actual_max > nominal_max,
            }
            cursor += high - low + 0.1
        y_range = (0.0, max(cursor, 1.0))
    else:
        for index, (nominal_min, nominal_max, actual_min, actual_max) in enumerate(
            prepared
        ):
            center = len(prepared) - index - 0.5
            source_min, source_max = (
                (actual_min, actual_max)
                if mode == "normalize"
                else (nominal_min, nominal_max)
            )
            scale = 0.8 / (source_max - source_min)
            geometry[index] = {
                "scale": scale,
                "offset": center - ((source_min + source_max) / 2) * scale,
                "center": center,
                "actual_min": actual_min,
                "actual_max": actual_max,
                "outside": actual_min < nominal_min or actual_max > nominal_max,
            }
        y_range = (0.0, max(float(len(prepared)), 1.0))
    return geometry, y_range


#: Nominal plot-frame width in device pixels used for the deepest-zoom floor.
NOMINAL_FRAME_WIDTH = 1200
#: Deepest zoom keeps each sample within this many pixels.
MAX_PIXELS_PER_SAMPLE = 16


def min_zoom_span(sample_interval: float, time_end: float, data_span: float):
    """Smallest x span the UI may zoom in to.

    Zooming stops at the first of two walls: each sample spans at most
    ``MAX_PIXELS_PER_SAMPLE`` pixels, and each pixel must advance the x
    position by at least one float32 ULP at the worst-case time magnitude so
    the shader's pixel-to-time mapping cannot collapse.  The floor never
    exceeds the data span, so short recordings stay fully zoomable.
    """
    import numpy as np

    if sample_interval <= 0 or data_span <= 0:
        return 0.0
    per_sample = NOMINAL_FRAME_WIDTH * sample_interval / MAX_PIXELS_PER_SAMPLE
    per_ulp = NOMINAL_FRAME_WIDTH * float(np.spacing(np.float32(abs(time_end))))
    return min(max(per_sample, per_ulp), data_span)


def circle(color):
    return f"""
    <span style="
        display:inline-block;
        margin:5px;
        width:14px;
        height:14px;
        border-radius:50%;
        vertical-align:middle;
        background:{color}"></span>
    """.strip()


SIDEBAR_WIDTH_FULL = 200


_NO_USABLE_STEPS = "No usable step sets are available for this participant."


def _build_comparison(doc, dataset, steps):
    """Mount the comparison frame and return its status and data-loading callback."""
    from base64 import b64encode
    from hashlib import sha256

    from bokeh.layouts import column, row
    from bokeh.models import (
        Button,
        CheckboxButtonGroup,
        CustomAction,
        CustomJS,
        Dialog,
        Div,
        FixedTicker,
        Select,
        Toggle,
        Tooltip,
        WheelZoomTool,
    )
    from bokeh.plotting import figure
    from markupsafe import escape
    from bokeh.models.dom import HTML

    from venn_ts.navigation import navigation_frame, navigation_layout
    from venn_ts.domain import ComparisonDomain
    from venn_ts.domain_axis import configure_domain_axis, update_epoch_markers
    from workingtitle.bokeh.widgets import HelpIcon, checkbox, control_group, enabled
    from workingtitle.bokeh.ranges import fit_viewport
    from workingtitle.bokeh.workspace import FrameFullscreen, Sidebar
    from venn_ts.range_series import (
        RecordingTileSource,
    )
    from venn_ts.renderer import TileCoordinator, VennTimeSeriesRenderer

    steps_by_number = {str(key): path for key, path in steps}
    step_values = [str(number) for number, _path in steps]
    from venn_ts.palettes import PALETTES, PaletteSelector, hull_color

    step_selectors = [
        Select(
            title="",
            options=step_values,
            value=step_values[min(i, len(step_values) - 1)],
            name=f"step-{'abc'[i]}",
            width_policy="max",
            margin=(2, 0, 0, 0),
        )
        for i in range(3)
    ]
    step_count = [2]
    swatches = [
        Div(margin=(0, 0, 0, 0), styles={"align-content": "center"}) for _ in range(3)
    ]
    step_rows = [
        row(swatch, selector, visible=i < 2, width_policy="max")
        for i, (swatch, selector) in enumerate(zip(swatches, step_selectors))
    ]
    remove_step = Button(
        label="−",
        name="remove-step",
        width=45,
        html_attributes={"title": "Remove step set"},
    )
    add_step = Button(
        label="+",
        name="add-step",
        width=45,
        html_attributes={"title": "Add step set"},
        styles={"margin-right": "0"},
    )
    palette_select = PaletteSelector(
        name="palette-selector",
    )
    palette_help = HelpIcon(
        accessible_label="Palette help",
        tooltip=Tooltip(
            content="Use the palette selector to choose a set of primary colors then assign them to step sets. The Venn diagram shows the colors which their intersections will be plotted with.",
            position="bottom",
            stylesheets=[
                """
                .bk-tooltip-content {
                    width: 280px;
                }
            """
            ],
        ),
    )
    hull_toggle = checkbox("Shade contained area", checked=True, name="hull-toggle")
    original_theme = doc.theme

    def colors():
        return PALETTES[palette_select.value]

    def style_selectors():
        for i, swatch in enumerate(swatches):
            swatch.text = circle(colors()[1 << i])
        doc.theme = "contrast" if colors()[0] == "#000000" else original_theme

    style_selectors()
    plotting_mode = Select(
        title="When trace exceeds bounds...",
        options=[
            ("overplot", "...overplot"),
            ("stretch", "...stretch"),
            ("normalize", "...normalize"),
        ],
        value="overplot",
        description=Tooltip(
            content=HTML(
                html="When the EEG trace exceeds its nominal bounds:"
                + "<dl>"
                + "<dt>Overplot</dt>"
                + "<dd>Allow the EEG trace to draw into space belonging to neighbouring traces</dd>"
                + "<dt>Stretch</dt>"
                + "<dd>Stretch the amount of Y-axis space reserved for the high-range EEG trace</dd>"
                + "<dt>Normalize</dt>"
                + "<dd>Reserve the same amount of space for each trace, but plot each trace on a different scale; Scales are normalized using min-max scaling.</dd>"
                + "</dl>"
            ),
            position="right",
            stylesheets=[
                """
            .bk-tooltip-content {
                width: 280px;
            }
            dt {
                font-style: italic;
            }
            dd {
                padding-left: 1em;
            }
            """
            ],
        ),
        width_policy="max",
        min_width=0,
        stylesheets=[
            """
        .bk-input-group {
            white-space: wrap;
        }
        """
        ],
    )
    domain_mode = Select(
        title="Combine time axes using...",
        options=[("union", "...union"), ("intersection", "...intersection")],
        value="union",
        name="domain-mode",
        description=Tooltip(
            content=HTML(
                html="How to combine the time axis from different EEG traces to form the X-axis:"
                + "<dl>"
                + "<dt>Union</dt>"
                + "<dd>Use a contiguous time axis which includes all traces. Epoched data may overlap the same timespan more than once so pickers to page through multiple options are put into the top gutter.</dd>"
                + "<dt>Intersection</dt>"
                + "<dd>Create a &mdash; possibly discontinuous &mdash; timespan where every point includes all timespans. Discontinuities such as a skip forward or skip backwards on the x-axis are shown in the top gutter.</dd>"
                + "</dl>",
            ),
            stylesheets=[
                """
                .bk-tooltip-content {
                    width: 280px;
                }
                dt {
                    font-style: italic;
                }
                dd {
                    padding-left: 1em;
                }
            """
            ],
            position="right",
        ),
    )
    epoch_toggle = checkbox(
        "Show epoch starts",
        name="epoch-starts-toggle",
    )
    epoch_preferences = {"union": False, "intersection": True}
    epoch_markers = []
    epoch_choices = {}
    current_pair = [None]
    reset_domain_view = [False]
    layers = CheckboxButtonGroup(labels=["Venn", "Lines"], active=[0])
    layers_help = HelpIcon(
        accessible_label="Layer help",
        tooltip=Tooltip(
            content="Venn uses min-max ranges guaranteed to contain all data points and colors for their intersections.\n"
            + "Lines shows a more conventional line graph.",
            position="bottom",
            stylesheets=[
                """
                .bk-tooltip-content {
                    width: 280px;
                }
            """
            ],
        ),
    )
    guides_toggle = Toggle(label="Guides", active=True, name="guides-toggle")
    active_guides = [None]
    plot_holder = column(sizing_mode="stretch_both")
    source_cache = {}
    active_coordinator = [None]
    active_renderer = [None]
    active_plot = [None]
    viewport = {"x": None, "y": None}

    def path_for(value):
        return steps_by_number[value] / (dataset.participant + ".set")

    def get_source(value):
        path = path_for(value).resolve()
        if path not in source_cache:
            source_cache[path] = RecordingTileSource(
                path, recording_data=dataset.get_recording(value)
            )
        return source_cache[path]

    import json

    from venn_ts.channel_selector import ChannelSelector

    stats = channel_metadata = None
    channel_choice = ChannelSelector(
        width=900,
        height=520,
    )
    channel_toggle = Toggle(
        label="Select channels",
        active=False,
        name="channel-dialog-toggle",
    )
    channel_dialog = Dialog(
        title="Channels",
        content="",
        visible=False,
        closable=True,
        close_action="hide",
        movable="both",
    )

    def toggle_channels(_attr, _old, visible):
        channel_dialog.visible = visible

    def sync_channel_toggle(_attr, _old, visible):
        if channel_toggle.active != visible:
            channel_toggle.active = visible

    channel_toggle.on_change("active", toggle_channels)
    channel_dialog.on_change("visible", sync_channel_toggle)
    markers_group = control_group(
        title="Markers",  # Text displayed on the border frame
        child=column(
            row(palette_select, palette_help),
            Div(
                text="Pipeline branches and step sets"
                if isinstance(dataset, StudyObservation)
                else "Step sets",
                styles={"margin-top": "10px", "margin-bottom": "2px"},
            ),
            *step_rows,
            row(remove_step, add_step, styles={"margin-left": "auto"}),
            hull_toggle,
            row(layers, layers_help, spacing=4),
            width_policy="max",
        ),
        width_policy="max",
        margin=(5, 0),
    )
    y_axis_group = control_group(
        title="Y-axis",
        child=column(
            channel_toggle,
            plotting_mode,
            guides_toggle,
            width_policy="max",
        ),
        margin=(5, 0),
        width_policy="max",
    )
    x_axis_group = control_group(
        title="X-axis",
        child=column(domain_mode),
        margin=(5, 0),
        width_policy="max",
    )
    from venn_ts.event_controls import EventControls, EventInspector

    event_inspector = EventInspector(plot_holder)
    event_controls = EventControls(event_inspector)
    epochs_group = control_group(
        "Epochs", column(epoch_toggle, event_controls.selector), visible=False
    )
    controls_sidebar = column(
        markers_group,
        y_axis_group,
        x_axis_group,
        epochs_group,
        event_controls.group,
        width_policy="max",
        margin=(0, 0, 0, 5),
        styles={"overflow-y": "auto", "flex": "1 1 0", "min-height": "0"},
    )
    sidebar = Sidebar.create(
        controls_sidebar,
        widths=(SIDEBAR_WIDTH_FULL, 40),
        labels=("« Hide controls", "»"),
        button_widths=(110, 30),
        toggle_options=dict(name="sidebar-toggle"),
        shell_options=dict(
            sizing_mode="stretch_height",
            margin=(10, 0, 0, 5),
            styles={"overflow": "hidden"},
        ),
    )
    plot_panel = event_inspector.layout
    viewer_frame = column(
        row(sidebar.shell, plot_panel, sizing_mode="stretch_both"),
        sizing_mode="stretch_both",
    )
    fullscreen = FrameFullscreen(viewer_frame, document=doc, dialogs=[channel_dialog])
    sidebar.remember_in_browser(fullscreen)

    def set_guides(_attr, _old, _new):
        if active_guides[0] is None:
            return
        renderer, axis, guide_labels = active_guides[0]
        renderer.visible = guides_toggle.active
        labels = dict(guide_labels) if guides_toggle.active else {}
        # Channel names take precedence when zero coincides with a guide.
        labels.update(axis.channel_labels)
        axis.ticker.ticks = sorted(labels)
        axis.major_label_overrides = labels

    guides_toggle.on_change("active", set_guides)

    def style_axes(plot, channels, geometry):
        from venn_ts.channel_axis import ChannelAxis

        old_axis = plot.yaxis[0]
        plot.left.remove(old_axis)
        axis = ChannelAxis(
            channel_labels={
                item["offset"]: channel for channel, item in zip(channels, geometry)
            },
            ticker=FixedTicker(),
            avoid_overlap=True,
        )
        plot.add_layout(axis, "left")
        guide_positions = [
            item["center"] + delta for item in geometry for delta in (-0.4, 0.4)
        ]
        guide_labels = {
            position: f"{(position - item['offset']) / item['scale']:.3g}"
            for item in geometry
            for position in (item["center"] - 0.4, item["center"] + 0.4)
        }
        guides = plot.hspan(
            y=guide_positions,
            line_color="#dddddd",
            line_width=1,
            level="underlay",
        )
        active_guides[0] = (guides, axis, guide_labels)
        set_guides(None, None, None)
        plot.yaxis.axis_label = None
        plot.ygrid.grid_line_color = None
        plot.xaxis.axis_label = "Time (s)"
        plot.toolbar.logo = None
        xwheel = WheelZoomTool(dimensions="width")
        plot.add_tools(xwheel, WheelZoomTool(dimensions="height"))
        plot.toolbar.active_scroll = xwheel

    def install_toolbar_sizing(plot):
        resize = CustomJS(
            name="toolbar-button-resizer",
            args={"toolbar": plot.toolbar},
            code="""
                const apply_size = (attempt = 0) => {
                    const toolbar_view = Bokeh.index.find_one(toolbar)
                    if (toolbar_view == null) {
                        if (attempt == 0)
                            requestAnimationFrame(() => apply_size(1))
                        return
                    }
                    if (toolbar_view._ctap_buttons_sized)
                        return
                    toolbar_view._ctap_buttons_sized = true
                    for (const button_view of toolbar_view.tool_button_views) {
                        const style = button_view.el.style
                        style.setProperty("--button-width", "40px", "important")
                        style.setProperty("--button-height", "40px", "important")
                        style.setProperty("width", "40px", "important")
                        style.setProperty("height", "40px", "important")
                    }
                }
                apply_size()
            """,
        )
        # This fires once as each initial or rebuilt plot completes layout.
        # The callback guard prevents later responsive layouts from reapplying it.
        plot.js_on_change("inner_width", resize)

    def channel_count_action(plot_range, bounds, channel_count, delta):
        label = f"{delta:+d} channel"
        sign_path = "M3 12h7M6.5 8.5v7" if delta > 0 else "M3 12h7"
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
            <g fill="none" stroke="#747679" stroke-width="2.5"
               stroke-linecap="round" stroke-linejoin="round">
                <path d="{sign_path}"/>
                <path d="M14 9l3-3v13M14 19h6"/>
            </g>
        </svg>"""
        icon = "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()
        return CustomAction(
            description=label,
            icon=icon,
            callback=CustomJS(
                args={"plot_range": plot_range},
                code=f"""
                    const lower = {bounds[0]}
                    const upper = {bounds[1]}
                    const channel_size = (upper - lower) / {channel_count}
                    const current_span = plot_range.end - plot_range.start
                    const target_span = Math.max(
                        channel_size,
                        Math.min(upper - lower, current_span + ({delta}) * channel_size),
                    )
                    let start = (plot_range.start + plot_range.end - target_span) / 2
                    let end = start + target_span
                    if (start < lower) {{
                        start = lower
                        end = lower + target_span
                    }}
                    if (end > upper) {{
                        end = upper
                        start = upper - target_span
                    }}
                    plot_range.start = start
                    plot_range.end = end
                """,
            ),
        )

    def set_layers(_attr, _old, _new):
        renderer = active_renderer[0]
        if renderer is not None:
            renderer.venn_visible = 0 in layers.active
            renderer.lines_visible = 1 in layers.active

    def rebuild(_attr, _old, _new):
        nonlocal initial_plot, initial_layout
        if stats is None:
            return
        event_controls.detach()
        previous_plot = active_plot[0]
        if previous_plot is not None:
            viewport["x"] = (previous_plot.x_range.start, previous_plot.x_range.end)
            viewport["y"] = (previous_plot.y_range.start, previous_plot.y_range.end)
        if active_coordinator[0] is not None:
            active_coordinator[0].close()
            active_coordinator[0] = None
        active_guides[0] = None
        epoch_markers.clear()
        if reset_domain_view[0]:
            viewport["x"] = None
            reset_domain_view[0] = False
        if active_renderer[0] is not None:
            active_renderer[0].status = "Loading..."
        try:
            selected_steps = [
                widget.value for widget in step_selectors[: step_count[0]]
            ]
            sources = tuple(get_source(step) for step in selected_steps)
            pair = tuple(selected_steps)
            if current_pair[0] != pair:
                epoch_choices.clear()
                current_pair[0] = pair
            epochs_group.visible = any(source.is_epoched for source in sources)
            domain = ComparisonDomain(sources, domain_mode.value, epoch_choices)
            common = domain.sample_count
            common_channels = [
                channel
                for channel in sources[0].channels
                if all(channel in source.channel_index for source in sources)
            ]
            channel_choice.available = common_channels
            channel_choice.bads_json = json.dumps(
                {
                    step: channel_metadata["bads"].get(step, [])
                    for step in dict.fromkeys(selected_steps)
                }
            )
            selected_names = set(channel_choice.value)
            channels = [
                channel for channel in common_channels if channel in selected_names
            ]
            if not channels:
                active_renderer[0] = None
                active_plot[0] = None
                plot_holder.children = [Div(text="Select at least one channel.")]
                return

            step_extrema = [
                _stats_extrema(stats, dataset.participant, step, channels)
                for step in selected_steps
            ]
            extrema = [
                tuple(value for bounds in channel for value in bounds)
                for channel in zip(*step_extrema)
            ]
            geometry, y_range = _comparison_channel_geometry(
                extrema, plotting_mode.value
            )
            scales = [item["scale"] for item in geometry]
            offsets = [item["offset"] for item in geometry]
            channel_y_mins = [
                item["actual_min"] * item["scale"] + item["offset"] for item in geometry
            ]
            channel_y_maxs = [
                item["actual_max"] * item["scale"] + item["offset"] for item in geometry
            ]
            range_factors = sorted(
                set.intersection(*(set(source.range_factors) for source in sources))
            )
            line_factors = sorted(
                set.intersection(*(set(source.line_factors) for source in sources))
            )
            version = sha256(
                f"{[source.dataset_version for source in sources]}|{channels}|{domain.mode}|{domain.segments}".encode()
            ).hexdigest()[:20]
            renderer = VennTimeSeriesRenderer(
                level="glyph",
                step_count=len(sources),
                palette=colors(),
                hull_visible=enabled(hull_toggle),
                hull_color=hull_color(colors()[0]),
                dataset_version=version,
                sample_count=common,
                time_start=domain.start,
                time_end=domain.end,
                sample_interval=domain.interval,
                segment_starts=[s.display_start for s in domain.segments],
                segment_counts=[s.count for s in domain.segments],
                segment_sample_starts=[domain.sample_start(s) for s in domain.segments],
                segment_revisions=[0] * len(domain.segments),
                source_factors=range_factors,
                page_counts=domain.page_counts(range_factors, 2048),
                range_factors=range_factors,
                range_page_counts=domain.page_counts(range_factors, 2048),
                line_factors=line_factors,
                line_page_counts=domain.page_counts(line_factors, 2048),
                epoch_pagers=json.dumps(
                    [
                        dict(
                            segment=i,
                            side=side,
                            count=len(segment.choices(side)),
                            index=segment.selection(side),
                            start=segment.display_start,
                            end=segment.display_start + segment.count * domain.interval,
                        )
                        for i, segment in enumerate(domain.segments)
                        for side in range(len(sources))
                        if domain.mode == "union" and len(segment.choices(side)) > 1
                    ]
                ),
                channel_names=channels,
                channel_tile_size=8,
                amplitude_scales=scales,
                amplitude_offsets=offsets,
                channel_y_mins=channel_y_mins,
                channel_y_maxs=channel_y_maxs,
                venn_visible=0 in layers.active,
                lines_visible=1 in layers.active,
            )
            visible_channel_count = min(16, len(channels))
            if visible_channel_count == len(channels):
                initial_y_range = y_range
            else:
                # Channel order is top-to-bottom, while Bokeh y coordinates
                # increase bottom-to-top. Put the first selected channels in
                # the initial fixed-height viewport.
                initial_y_range = (
                    (
                        geometry[visible_channel_count - 1]["center"]
                        + geometry[visible_channel_count]["center"]
                    )
                    / 2,
                    y_range[1],
                )
            x_bounds = (renderer.time_start, renderer.time_end)
            x_floor = min_zoom_span(
                renderer.sample_interval,
                renderer.time_end,
                renderer.time_end - renderer.time_start,
            )
            initial_x_range = fit_viewport(
                viewport["x"] or x_bounds, x_bounds, min_interval=x_floor
            )
            initial_y_range = fit_viewport(viewport["y"] or initial_y_range, y_range)
            first_render = initial_plot is not None
            plot = initial_plot or new_plot()
            initial_plot = None
            plot.axis.visible = True
            plot.grid.visible = True
            plot.x_range.update(
                start=initial_x_range[0],
                end=initial_x_range[1],
                bounds=x_bounds,
                min_interval=x_floor or None,
                reset_start=initial_x_range[0],
                reset_end=initial_x_range[1],
            )
            plot.y_range.update(
                start=initial_y_range[0],
                end=initial_y_range[1],
                bounds=y_range,
                reset_start=initial_y_range[0],
                reset_end=initial_y_range[1],
            )
            plot.background_fill_color = colors()[0]
            plot.renderers.append(renderer)
            event_controls.attach(plot, domain, selected_steps)
            line_renderers = [
                plot.multi_line(
                    xs="xs",
                    ys="ys",
                    source=source,
                    line_color=colors()[1 << i],
                    line_width=1,
                    line_alpha=1,
                    name=f"step set {step}",
                )
                for i, (step, source) in enumerate(
                    zip(
                        selected_steps,
                        (
                            renderer.line_source_a,
                            renderer.line_source_b,
                            renderer.line_source_c,
                        ),
                    )
                )
            ]
            style_axes(plot, channels, geometry)
            epoch_markers.extend(
                configure_domain_axis(plot, domain, epoch_visible=enabled(epoch_toggle))
            )
            update_epoch_markers(
                plot, domain, enabled(epoch_toggle), epoch_markers, colors()
            )
            plot.add_tools(
                channel_count_action(plot.y_range, y_range, len(channels), -1),
                channel_count_action(plot.y_range, y_range, len(channels), 1),
            )
            coordinator = TileCoordinator(
                doc, renderer, sources, channels, domain=domain
            )

            def select_epoch(_attr, _old, selection):
                if len(selection) != 3:
                    return
                segment, side, index = selection
                if (
                    0 <= segment < len(domain.segments)
                    and 0 <= side < len(sources)
                    and 0 <= index < len(domain.segments[segment].choices(side))
                ):
                    epoch_choices[(segment, side)] = index
                    coordinator.select_epoch(segment, side, index)
                    event_controls.refresh()
                    pagers = json.loads(renderer.epoch_pagers)
                    for pager in pagers:
                        if pager["segment"] == segment and pager["side"] == side:
                            pager["index"] = index
                    renderer.epoch_pagers = json.dumps(pagers, separators=(",", ":"))
                    update_epoch_markers(
                        plot, domain, enabled(epoch_toggle), epoch_markers, colors()
                    )

            renderer.on_change("epoch_selection", select_epoch)

            plot.name = "comparison-plot"
            plot_frame = navigation_frame(
                plot,
                x_bounds,
                y_range,
                min_interval=x_floor or None,
                layout=initial_layout if first_render else None,
            )
            initial_layout = None
            minimap = plot_frame.select_one({"name": "time-minimap"})
            configure_domain_axis(minimap, domain, epochs=False)
            if not first_render:
                plot.add_tools(fullscreen.action())
            active_renderer[0] = renderer
            active_coordinator[0] = coordinator
            active_plot[0] = plot
            plot_holder.children = [plot_frame]
        except Exception as error:
            active_renderer[0] = None
            active_plot[0] = None
            plot_holder.children = [
                Div(
                    text=f"<strong>Unable to build comparison:</strong> {escape(str(error))}"
                )
            ]

    def set_epochs(_attr, _old, active):
        epoch_preferences[domain_mode.value] = bool(active)
        for marker in epoch_markers:
            marker.visible = bool(active)

    def set_domain(_attr, _old, mode):
        epoch_toggle.active = [0] if epoch_preferences[mode] else []
        epoch_choices.clear()
        reset_domain_view[0] = True
        rebuild(None, None, None)

    # Show feedback immediately in the existing strip while Python rebuilds.
    for widget in (*step_selectors, channel_choice, plotting_mode, domain_mode):
        widget.js_on_change(
            "value",
            CustomJS(
                args=dict(holder=plot_holder),
                code="""
            for (const model of holder.references()) {
                if (model.type === "venn_ts.renderer.VennTimeSeriesRenderer")
                    model.status = "Loading..."
            }
        """,
            ),
        )

    epoch_toggle.on_change("active", set_epochs)
    domain_mode.on_change("value", set_domain)
    layers.on_change("active", set_layers)
    for widget in (*step_selectors, channel_choice, plotting_mode):
        widget.on_change("value", rebuild)

    def change_count(delta):
        step_count[0] = max(1, min(3, step_count[0] + delta))
        for i, step_row in enumerate(step_rows):
            step_row.visible = i < step_count[0]
        remove_step.disabled = step_count[0] == 1
        add_step.disabled = step_count[0] == 3
        rebuild(None, None, None)

    def change_palette(_attr, _old, _new):
        style_selectors()
        rebuild(None, None, None)

    def change_hull(_attr, _old, active):
        if active_renderer[0] is not None:
            active_renderer[0].hull_visible = bool(active)

    remove_step.on_click(lambda: change_count(-1))
    add_step.on_click(lambda: change_count(1))
    palette_select.on_change("value", change_palette)
    hull_toggle.on_change("active", change_hull)

    selection_controls = [*step_selectors, add_step, remove_step, channel_toggle]
    for control in selection_controls:
        control.disabled = True
    loading = Div(text="Preparing EEG overview...", name="overview-status")

    def new_plot():
        plot = figure(
            x_range=(0, 1),
            y_range=(0, 1),
            min_height=180,
            sizing_mode="stretch_both",
            tools="box_zoom,reset,save",
            active_drag="box_zoom",
            output_backend="webgl",
            min_border_top=29,
        )
        plot.toolbar.logo = None
        install_toolbar_sizing(plot)
        return plot

    initial_plot = new_plot()
    initial_plot.name = "preparing-plot"
    initial_plot.add_tools(fullscreen.action())
    initial_plot.axis.visible = False
    initial_plot.grid.visible = False
    initial_layout = navigation_layout(initial_plot)
    plot_holder.children = [loading, initial_layout]
    doc.add_root(viewer_frame)
    doc.title = "Step set time series comparison"

    def close_session(_context):
        if active_coordinator[0] is not None:
            active_coordinator[0].close()

    doc.on_session_destroyed(close_session)

    def populate(comparison_stats, metadata):
        nonlocal stats, channel_metadata
        usable_steps = dataset.get_step_sets(usable=True)
        if not usable_steps:
            loading.text = _NO_USABLE_STEPS
            return
        values = [str(number) for number, _ in usable_steps]
        for i, selector in enumerate(step_selectors):
            selector.update(options=values, value=values[min(i, len(values) - 1)])
        channel_metadata = metadata
        channel_choice.update(
            metadata_json=json.dumps(metadata),
            value=[channel["name"] for channel in metadata["channels"]],
        )
        channel_dialog.content = channel_choice
        doc.add_root(channel_dialog)
        stats = comparison_stats
        for control in selection_controls:
            control.disabled = False
        rebuild(None, None, None)

    return loading, populate


def _stats_extrema(stats, participant, step, channels):
    """Select whole-recording bounds in the viewer's channel order."""
    import numpy as np

    matches = np.flatnonzero(
        (stats["participant"].values == participant)
        & (stats["step"].values.astype(str) == str(step))
    )
    if len(matches) != 1:
        raise ValueError(
            f"Expected one stats recording for {participant}, step {step}; found {len(matches)}"
        )
    recording = stats.isel(recording=int(matches[0])).sel(channel=channels)
    extrema = np.column_stack((recording["min"].values, recording["max"].values))
    if not np.all(np.isfinite(extrema)) or np.any(extrema[:, 0] > extrema[:, 1]):
        raise ValueError(f"Invalid min/max stats for {participant}, step {step}")
    return extrema


def venn_time_series_bokeh(doc):
    """Show the frame immediately and populate it as soon as the caches are ready."""
    import asyncio
    from functools import partial

    from bokeh.document import without_document_lock
    from bokeh.models import Div
    from markupsafe import escape

    from ctapdash.channels import participant_channel_metadata
    from ctapdash.io.cache import REGISTERED, CacheJobError
    from ctapdash.io.stats_cache import DATASET_STATS, participant_stats

    dataset = ObservationData.from_bokeh_doc(doc)
    steps = dataset.get_step_sets()
    if not steps:
        doc.add_root(Div(text=_NO_USABLE_STEPS))
        return

    def owner(directory):
        root = directory.parent
        warmer = REGISTERED.get(str(root))
        if warmer is None:
            return None, None
        return warmer, (
            root,
            directory / (dataset.participant + ".set"),
        )

    def next_pending_overview():
        for _, directory in dataset.get_step_sets(usable=True)[:2]:
            warmer, file = owner(directory)
            if warmer is not None and not warmer.ready("rangepyramid", file):
                return warmer, file
        return None

    loading, populate = _build_comparison(doc, dataset, steps)

    def finish(comparison_stats, metadata):
        try:
            populate(comparison_stats, metadata)
        except Exception as error:
            loading.text = (
                f"<strong>Unable to load comparison:</strong> {escape(str(error))}"
            )

    waiter = None
    destroyed = False

    def close_session(_context):
        nonlocal destroyed
        destroyed = True
        if waiter is not None:
            waiter.get_loop().call_soon_threadsafe(waiter.cancel)

    doc.on_session_destroyed(close_session)

    # The browser needs the document lock to pull the frame while caches warm.
    @without_document_lock
    async def initialize():
        nonlocal waiter
        if destroyed:
            return
        waiter = asyncio.current_task()
        try:
            for _, directory in steps:
                warmer, file = owner(directory)
                if warmer is not None and DATASET_STATS.get_cached(file[0]) is None:
                    try:
                        await warmer.hurry("transpose", file)
                    except CacheJobError:
                        pass
            comparison_stats = (
                None
                if isinstance(dataset, StudyObservation)
                else DATASET_STATS.get_cached(dataset.source_path)
            )
            if comparison_stats is None and dataset.get_step_sets(usable=True):
                comparison_stats = await participant_stats(dataset)
            while pending := next_pending_overview():
                warmer, file = pending
                try:
                    await warmer.hurry("rangepyramid", file)
                except CacheJobError:
                    # Failed steps are excluded on the next selection pass.
                    pass
            if dataset.get_step_sets(usable=True):
                metadata = await asyncio.to_thread(
                    participant_channel_metadata, dataset
                )
                publish = partial(finish, comparison_stats, metadata)
            else:
                publish = partial(loading.update, text=_NO_USABLE_STEPS)
        except Exception as error:
            publish = partial(
                loading.update,
                text=f"<strong>Unable to load comparison:</strong> {escape(str(error))}",
            )
        finally:
            waiter = None
        if not destroyed:
            doc.add_next_tick_callback(publish)

    doc.add_next_tick_callback(initialize)
