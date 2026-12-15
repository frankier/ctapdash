from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import csv
from urllib.parse import urlencode
from starlette.responses import RedirectResponse
from ctapdash.io.manifest import analysis_directories, read_study
from importlib.resources import files
import importlib.util
from io import StringIO
from pathlib import Path
from ctapdash.io.cache import CacheWarmer, CacheJobError, REGISTERED
from ctapdash.io.paths import ObservationData, DatasetPaths, StudyObservation
from ctapdash.io.recording import RecordingData

from mne import BaseEpochs
from mne.io import BaseRaw

from bokeh.server.asgi import BokehASGI
from workingtitle.bokeh.embed import bokeh_document
from starlette_htmx.middleware import HtmxMiddleware
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.routing import Route, Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates
from ctapdash.config import SETTINGS
from ctapdash.io.eeglab import read_eeglab
from ctapdash.io.stats_cache import participant_stats
from ctapdash.middleware import GlobalRequestMiddleware
from mplbed import mplbed_starlette, safe_html
from pydantic import BaseModel
from workingtitle.pydanticstarlette import (
    json_list_of,
    query_params,
    require_found,
)

from starlette.websockets import WebSocketDisconnect
import anyio


# importlib.resources works both from a normal install and from inside a
# PyInstaller onedir bundle, where the frozen loader reports a real directory.
_PKG = files("ctapdash")
TEMPLATES_DIR = str(_PKG / "templates")
STATIC_DIR = str(_PKG / "static")

# This is a guard against a Panel bug with BokehASGI if we accidentally end up with Panel installed.
# Can probably be removed at some point.
if importlib.util.find_spec("panel") is not None:
    import panel.io.resources as panel_resources

    panel_resources.RESOURCE_MODE = "cdn"


def sources_context(request):
    ctx = {
        "sources": SETTINGS.sources,
        "managed_config": SETTINGS.managed,
    }
    source = request.query_params.get("source", "")
    ctx["source"] = source
    if not source:
        return ctx
    if source not in SETTINGS.sources:
        raise HTTPException(400, "Unknown source")
    instance = request.query_params.get("instance")
    query = {"source": source}
    ctx["study_qs"] = "?" + urlencode(query)
    try:
        study = read_study(SETTINGS.sources[source])
    except (ValueError, OSError) as exc:
        ctx["manifest_error"] = str(exc)
        return ctx
    ctx["study"] = study
    if instance is not None:
        if not study or instance not in study.instances:
            raise HTTPException(400, "Unknown pipeline instance")
        query["instance"] = instance
        ctx["instance"] = instance
    ctx["source_qs"] = "?" + urlencode(query)
    dataset = ObservationData.from_request(request)
    ctx.update(dataset.get_all_step_sets())
    if study and instance is not None:
        ctx["participants"] = StudyObservation(study, None, source).get_all_step_sets()[
            "participants"
        ]
    if isinstance(dataset, StudyObservation) and dataset.participant is not None:
        ctx["step_sets"] = dataset.get_step_sets()
    ctx["output_missing"] = not dataset.source_path.is_dir()
    if dataset.participant is not None:
        ctx["participant"] = dataset.participant
        ctx["participant_qs"] = "?" + urlencode(
            {"source": source, "participant": dataset.participant}
        )
        ctx["source_participant_qs"] = "?" + urlencode(
            {**query, "participant": dataset.participant}
        )
    return ctx


GITHUB_NEW_ISSUE_URL = "https://github.com/frankier/ctapdash/issues/new"

safe_templates = Jinja2Templates(directory=TEMPLATES_DIR)
safe_templates.env.globals["report_url"] = GITHUB_NEW_ISSUE_URL

templates = Jinja2Templates(
    directory=TEMPLATES_DIR, context_processors=[sources_context]
)


class QualityControlParams(BaseModel):
    function: str | None = None
    step: str | None = None
    plot: str | None = None


class StepSetsFragmentParams(BaseModel):
    """Select the step set for the Classic EEG viewer."""

    step_set: str = ""
    yaxis: str = "overdraw"


class StatisticsParams(BaseModel):
    """Select a step set or all step sets, with an optional channel filter."""

    step_set: str = "all"
    channels: json_list_of(str, message="must be a JSON list of names") | None = None


class LogParams(BaseModel):
    """The log viewer: which log file to show (checked against the dataset)."""

    log: str | None = None


def _eeg_counts(instance):
    if isinstance(instance, BaseEpochs):
        sfreq = instance.info["sfreq"]
        n_times = len(instance.times)
        samples = len(instance) * n_times
        onsets = instance.events[:, 0]
        return {
            "epoch_duration": instance.times[-1] - instance.times[0],
            # Time the epochs occupy in total: exceeds the spanned time when
            # epochs overlap.
            "samples_duration": samples / sfreq,
            # First epoch onset to last epoch offset: exceeds the occupied time
            # when the epochs are not contiguous.
            "spanned_duration": (onsets.max() - onsets.min() + n_times) / sfreq,
            "epochs": len(instance),
            "channels": len(instance.ch_names),
            "samples": samples,
            "total": samples * len(instance.ch_names),
        }
    if isinstance(instance, BaseRaw):
        return {
            "samples_duration": instance.times[-1] - instance.times[0],
            "spanned_duration": None,
            "epoch_duration": None,
            "epochs": 1,
            "channels": len(instance.ch_names),
            "samples": len(instance.times),
            "total": len(instance.times) * len(instance.ch_names),
        }
    raise TypeError(f"Expected MNE Raw or Epochs, got {type(instance).__name__}")


def _recording_problems(step_sets, participant):
    return {
        number: str(error)
        for number, directory in step_sets
        if (warmer := REGISTERED.get(str(directory.parent))) is not None
        if (
            error := warmer.problem(
                (directory.parent, directory / (participant + ".set"))
            )
        )
        is not None
    }


def _participant_step_set_rows(root_path, step_sets, participant):
    rows = []
    problems = _recording_problems(step_sets, participant)
    for step_set_number, step_set_path in step_sets:
        row = {
            "number": step_set_number,
            "directory": str(step_set_path.relative_to(root_path)),
        }
        if step_set_number in problems:
            row["error"] = problems[step_set_number]
        else:
            path = step_set_path / (participant + ".set")
            try:
                instance = RecordingData(
                    DatasetPaths(step_set_path.parent).recording(path)
                ).read_metadata()
                row.update(_eeg_counts(instance))
            except CacheJobError as error:
                row["error"] = str(error)
        rows.append(row)
    return rows


@query_params()
async def index(request):
    return templates.TemplateResponse(
        request,
        "index.html",
        context={
            "sources": SETTINGS.sources,
        },
    )


def participant_context(request, default_participant=None):
    dataset = ObservationData.from_request(
        request, default_participant=default_participant
    )
    result = {
        "source": dataset.source,
    }
    if dataset.participant is not None:
        step_sets = dataset.get_step_sets()
        result.update(
            {
                "participant": dataset.participant,
                "step_sets": step_sets,
            }
        )
    return result


@query_params()
async def dataset_overview(request):
    source = request.query_params.get("source")
    if not source:
        raise HTTPException(400, "Source must be specified in the request.")
    if source in SETTINGS.sources:
        if "instance" in request.query_params:
            return RedirectResponse(
                request.url.remove_query_params("instance"), status_code=303
            )
        try:
            study = read_study(SETTINGS.sources[source])
        except ValueError, OSError:
            return templates.TemplateResponse(request, "study_overview.html")
        if study is not None:
            return templates.TemplateResponse(request, "study_overview.html")
    return templates.TemplateResponse(
        request, "dataset_overview.html", context={"view": "dataset-overview"}
    )


@query_params()
async def overview_participants(request):
    dataset = ObservationData.from_request(request)
    instances = (
        dataset.branches if isinstance(dataset, StudyObservation) else {None: dataset}
    )
    participant_step_sets = {}
    for participant, _ in dataset.get_all_step_sets()["participants"]:
        rows = []
        for key, branch in instances.items():
            observation = branch.with_participant(participant)
            step_sets = observation.get_step_sets()
            if not step_sets:
                continue
            await _wait_metadata(request, observation, step_sets)
            branch_rows = await run_in_threadpool(
                _participant_step_set_rows, branch.source_path, step_sets, participant
            )
            rows.extend(dict(row, instance=key) for row in branch_rows)
        participant_step_sets[participant] = rows
    return safe_templates.TemplateResponse(
        request,
        "overview_participants.html",
        context={
            "source_qs": "?" + urlencode({"source": dataset.source}),
            "show_instance": len(instances) > 1,
            "participant_step_sets": participant_step_sets,
        },
    )


@query_params()
async def participant_select(request):
    context = participant_context(request)
    context["view"] = "participant-select"
    return templates.TemplateResponse(
        request,
        "participant_select.html",
        context=context,
    )


@query_params(StepSetsFragmentParams)
async def participant_step_sets_fragment(request, params):
    context = participant_context(request)
    context["view"] = "steps"
    yaxis = params.yaxis
    context = {**context, "yaxis": yaxis, "yaxis_options": []}
    participant = context["participant"]
    step_sets = context["step_sets"]
    step_set = int(params.step_set) if params.step_set.isdecimal() else params.step_set
    if step_set != "":
        step_sets_by_number = dict(step_sets)
        dataset = ObservationData.from_request(request)
        context["current_step_set"] = step_set
        step_set_dir = step_sets_by_number.get(step_set)
        if step_set_dir is None and step_set not in dict(
            dataset.get_all_step_sets()["step_sets"]
        ):
            raise HTTPException(status_code=404, detail="Step set not found")
        path = (
            step_set_dir / (participant + ".set") if step_set_dir is not None else None
        )
        if path is None or not path.is_file():
            context["no_recording"] = True
            return templates.TemplateResponse(
                request, "participant_step_sets.html", context=context
            )
        await _wait_metadata(request, dataset, [(step_set, step_set_dir)])
        problems = _recording_problems(
            [(step_set, step_set_dir)],
            participant,
        )
        if problems:
            context["recording_problems"] = problems
            return templates.TemplateResponse(
                request, "participant_step_sets.html", context=context
            )
        scalings = "auto" if yaxis == "normalize" else None
        yaxis_options = ["overdraw", "normalize"]
        try:
            eeg = read_eeglab(path, mmap=False, use_cache=False)
            if isinstance(eeg, BaseEpochs):
                fig = eeg.plot(show=False, scalings=scalings)
            else:
                yaxis_options.append("clamp")
                clipping = "clamp" if yaxis == "clip" else None
                fig = eeg.plot(show=False, scalings=scalings, clipping=clipping)
        except Exception as error:
            context["recording_problems"] = {
                step_set: f"{step_set_dir.name}/{path.name}: {error}"
            }
            return templates.TemplateResponse(
                request, "participant_step_sets.html", context=context
            )
        context["yaxis_options"] = yaxis_options
        context["eeg_fig"] = safe_html.figure_html(
            fig,
            on_close="msg_discrete",
            prevent_default_navigation=True,
            fit="container",
        )
    return templates.TemplateResponse(
        request,
        "participant_step_sets.html",
        context=context,
    )


@query_params()
async def venn_time_series(request):
    """Serve the multichannel step set comparison viewer."""
    context = participant_context(request)
    dataset = ObservationData.from_request(request)
    context["recording_problems"] = _recording_problems(
        context["step_sets"], dataset.participant
    )
    context["view"] = "venn_time_series"
    context["venn_time_series"] = bokeh_document(
        request,
        "/venn-time-series",
        relative_urls=True,
        arguments={
            "source": context["source"],
            **(
                {"instance": request.query_params["instance"]}
                if "instance" in request.query_params
                else {}
            ),
            "participant": context["participant"],
        },
    )
    return templates.TemplateResponse(
        request,
        "venn_time_series.html",
        context=context,
    )


def trim(img):
    """Crop away the uniform border, as ImageMagick's trim() did.

    The reference colour is the top-left pixel, matching ImageMagick. Unlike
    ImageMagick there is no fuzz tolerance, which is fine for CTAP's flat-
    background QC plots.
    """
    from PIL import Image, ImageChops

    if img.mode in ("RGBA", "LA"):
        bbox = img.getchannel("A").getbbox()
        if bbox:
            return img.crop(bbox)
    rgb = img.convert("RGB")
    background = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
    bbox = ImageChops.difference(rgb, background).getbbox()
    return img.crop(bbox) if bbox else img


def encode_qc(source_path, path):
    from PIL import Image
    import base64
    import io

    filename = source_path / "quality_control" / path
    with Image.open(filename) as img:
        img.load()
        out = io.BytesIO()
        trim(img).save(out, format="PNG")
        return base64.b64encode(out.getvalue()).decode("utf-8")


def map_encode_qc(source_path, val):
    if isinstance(val, Path):
        return encode_qc(source_path, val)
    elif isinstance(val, list):
        return [map_encode_qc(source_path, v) for v in val]
    elif isinstance(val, tuple):
        return tuple(map_encode_qc(source_path, v) for v in val)
    elif isinstance(val, dict):
        return {k: map_encode_qc(source_path, v) for k, v in val.items()}
    else:
        return val


@query_params(QualityControlParams)
async def participant_quality_control_fragment(request, params):
    from ctapdash.io.paths import qc_step_options, qc_to_tree

    dataset = ObservationData.from_request(request)
    if isinstance(dataset, StudyObservation):
        keys = [key for key, branch in dataset.branches.items() if branch.get_qc()]
        if not keys:
            return templates.TemplateResponse(
                request, "participant_quality_control.html", context={"view": "peeks"}
            )
        return RedirectResponse(
            request.url.include_query_params(instance=keys[0]), status_code=303
        )
    tree = qc_to_tree(dataset.get_qc())
    function = params.function
    steps = tree.get(function, {})
    step = params.step if params.step is not None else next(iter(steps), None)
    groups, images = steps.get(step, ({}, {}))
    plot = params.plot
    if plot is None:
        plot = next(iter(images or groups), None)
    step_options = {}
    if steps:
        step_options = await run_in_threadpool(
            qc_step_options, dataset.source_path, function, steps
        )
    context = {
        "view": "peeks",
        "functions": tree,
        "selected_function": function,
        "step_options": step_options,
        "selected_step": step,
        "plot_groups": groups,
        "plot_images": images,
        "selected_plot": plot,
    }
    if function:
        if plot in groups:
            context.update(
                {
                    "qc_type": "eeg",
                    "eeg": map_encode_qc(dataset.source_path, groups[plot]),
                }
            )
        elif plot in images:
            path = images[plot]
            context.update(
                {
                    "qc_type": "image",
                    "path": str(path),
                    "encoded_string": encode_qc(dataset.source_path, path),
                }
            )
        elif params.step is not None and params.plot is not None:
            raise HTTPException(status_code=404)
    return templates.TemplateResponse(
        request, "participant_quality_control.html", context=context
    )


async def _wait_metadata(request, dataset, step_sets):
    for _number, directory in step_sets:
        try:
            await request.app.state.cache_hurrier.hurry(
                "metadata",
                (directory.parent, directory / (dataset.participant + ".set")),
            )
        except CacheJobError:
            # The overview keeps the failed recording and displays its problem.
            pass


async def cache_status(websocket):
    await websocket.accept()
    template = templates.env.get_template("_cache_progress.html")
    warmer = websocket.app.state.cache_hurrier
    async with anyio.create_task_group() as group:

        async def send_progress():
            try:
                async for status in warmer.statuses():
                    await websocket.send_text(template.render(status=status))
            except WebSocketDisconnect, OSError:
                pass
            finally:
                group.cancel_scope.cancel()

        group.start_soon(send_progress)
        try:
            # Detect disconnects even when there are no new progress events.
            async for _message in websocket.iter_text():
                pass
        finally:
            group.cancel_scope.cancel()


@query_params()
async def participant_overview_fragment(request):
    dataset = ObservationData.from_request(request)
    logs = dataset.get_logs()
    if isinstance(dataset, StudyObservation):
        qc = [
            (key, path)
            for key, branch in dataset.branches.items()
            for path in branch.get_qc()
        ]
    else:
        qc = [(None, path) for path in dataset.get_qc()]
    step_sets = dataset.get_step_sets()
    await _wait_metadata(request, dataset, step_sets)
    from ctapdash.channels import participant_channel_metadata

    channel_metadata = await run_in_threadpool(participant_channel_metadata, dataset)
    step_set_rows = await run_in_threadpool(
        _participant_step_set_rows, dataset.source_path, step_sets, dataset.participant
    )
    return templates.TemplateResponse(
        request,
        "participant_overview.html",
        context={
            "view": "overview",
            "logs": logs,
            "qc": qc,
            "step_sets": step_sets,
            "step_set_rows": step_set_rows,
            "channel_metadata": channel_metadata,
        },
    )


@query_params(StatisticsParams)
async def participant_statistics_fragment(request, params):
    from ctapdash.plotting.stats_heatmap import participant_descriptive_heatmap

    dataset = ObservationData.from_request(request)
    step_sets = dataset.get_step_sets()
    selected_step_sets = step_sets
    if params.step_set != "all":
        step_sets_by_number = dict(step_sets)
        key = int(params.step_set) if params.step_set.isdecimal() else params.step_set
        if key in step_sets_by_number:
            selected_step_sets = [(key, step_sets_by_number[key])]
        elif key in dict(dataset.get_all_step_sets()["step_sets"]):
            selected_step_sets = []
        else:
            raise HTTPException(status_code=404, detail="Step set not found")
    descriptive_heatmap = None
    if selected_step_sets:
        stats = await participant_stats(dataset)
        if stats.sizes["recording"]:
            descriptive_heatmap = await run_in_threadpool(
                participant_descriptive_heatmap,
                selected_step_sets,
                dataset.participant,
                stats,
                params.channels,
            )
    return templates.TemplateResponse(
        request,
        "participant_statistics.html",
        context={
            "descriptive_heatmap": descriptive_heatmap,
            "show_step_set": params.step_set == "all",
            "recording_problems": _recording_problems(
                selected_step_sets, dataset.participant
            ),
        },
    )


def parse_dat_table(content: str):
    """Return a tab-separated table, or None if its structure is unclear."""
    try:
        rows = list(csv.reader(StringIO(content), delimiter="\t", strict=True))
    except csv.Error:
        return None
    if not rows or len(rows[0]) < 2 or any(not heading.strip() for heading in rows[0]):
        return None
    if any(len(row) != len(rows[0]) for row in rows[1:]):
        return None
    return {"columns": rows[0], "rows": rows[1:]}


@query_params(LogParams)
async def participant_log(request, params):
    dataset = ObservationData.from_request(request)
    logs = dataset.get_logs()
    ctx = {
        "view": "logs",
        "logs": logs,
    }
    if params.log is not None:
        log = require_found(params.log, logs, "Log")
        log_path = dataset.source_path / log
        with open(log_path) as f:
            content = f.read()
        ctx.update(
            {
                "current_log_file": log,
                "content": content,
                "table_data": parse_dat_table(content)
                if log_path.suffix.lower() == ".dat"
                else None,
            }
        )
    return templates.TemplateResponse(request, "participant_log.html", context=ctx)


async def bad_request(request: Request, exc: HTTPException):
    return safe_templates.TemplateResponse(request, "400.html", status_code=400)


async def not_found(request: Request, exc: HTTPException):
    return safe_templates.TemplateResponse(request, "404.html", status_code=404)


async def server_error(request: Request, exc: Exception):
    import traceback
    from textwrap import dedent
    from urllib.parse import urlencode

    show_stacktrace = SETTINGS.managed
    if show_stacktrace:
        stacktrace = "".join(
            traceback.format_exception(
                type(exc),
                exc,
                exc.__traceback__,
            )
        )
        report_url = GITHUB_NEW_ISSUE_URL + "?"
        report_url += urlencode(
            (
                ("title", "Runtime error with stacktrace: " + type(exc).__name__),
                ("assignee", "frankier"),
                (
                    "body",
                    dedent("""\
                ## Steps to reproduce

                What were you doing when the error occurred?

                ## Stacktrace
                ```
                PASTE THE STACKTRACE HERE
                ```
                """),
                ),
            )
        )
    else:
        stacktrace = ""
        report_url = ""
    return safe_templates.TemplateResponse(
        request,
        "500.html",
        context={
            "stacktrace": stacktrace,
            "report_url": report_url,
        },
        status_code=500,
    )


exception_handlers = {400: bad_request, 404: not_found, 500: server_error}


def create_app(debug=False, session=None):
    from ctapdash.setup_ui import RequireConfigMiddleware, setup_routes
    from venn_ts import venn_time_series_bokeh

    bokeh_application = BokehASGI(
        {
            "/venn-time-series": venn_time_series_bokeh,
        }
    )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[None, None]:
        async with CacheWarmer() as hurrier:
            for path in analysis_directories(SETTINGS.sources.values()):
                hurrier.add_dataset(path)
            app.state.cache_hurrier = hurrier
            # Mounted Starlette applications don't receive lifespan events. Start and
            # stop Bokeh from the parent application's lifespan instead.
            await bokeh_application.core.start()
            try:
                yield
            finally:
                await bokeh_application.core.stop()

    app = Starlette(
        debug=debug,
        routes=[
            Route("/", index, name="index"),
            WebSocketRoute("/cache-status", cache_status, name="cache_status"),
            Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
            Route("/overview", dataset_overview, name="dataset_overview"),
            Route(
                "/overview/participants",
                overview_participants,
                name="overview_participants",
            ),
            Route("/participant", participant_select, name="participant_select"),
            Route(
                "/participant/overview",
                participant_overview_fragment,
                name="participant_overview",
            ),
            Route(
                "/participant/statistics",
                participant_statistics_fragment,
                name="participant_statistics",
            ),
            Route(
                "/participant/step-sets",
                participant_step_sets_fragment,
                name="participant_step_sets",
            ),
            Route(
                "/participant/venn-time-series",
                venn_time_series,
                name="venn_time_series",
            ),
            Route(
                "/participant/quality-control",
                participant_quality_control_fragment,
                name="participant_quality_control",
            ),
            Route("/participant/log", participant_log, name="participant_log"),
            *setup_routes(),
            Mount("/bokeh", bokeh_application, name="bokeh"),
        ],
        middleware=[
            Middleware(RequireConfigMiddleware),
            Middleware(HtmxMiddleware),
            Middleware(GlobalRequestMiddleware),
        ],
        exception_handlers=exception_handlers,
        lifespan=lifespan,
    )
    # Installs MplbedMiddleware (which does its own /webagg routing), registers
    # the mplbed_head context processor, and selects the webaggext backend.
    mplbed_starlette.setup(app, templates=templates, prefix="/webagg")
    # The setup UI reaches native file dialogs through this launch-scoped
    # object; it is None in browser/server mode and in tests.
    app.state.desktop = session
    return app
