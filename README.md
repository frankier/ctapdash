# CTAP Dashboard

A dashboard for viewing the outputs of [CTAP](https://version.helsinki.fi/hipercog/Methods/ctap) pipelines.

## Installing

Download the build for your platform from the
[latest release](../../releases/latest), unpack it, and run `ctapdash`
(`CTAP Dashboard.app` on macOS).

The builds are not code-signed, so:

- **macOS**: Gatekeeper will refuse to open a downloaded app. Clear the
  quarantine flag once, after moving it to `/Applications`:
  ```bash
  xattr -dr com.apple.quarantine "/Applications/CTAP Dashboard.app"
  ```
- **Windows**: SmartScreen shows "Windows protected your PC". Choose
  _More info_ → _Run anyway_.
  Keep `ctapdash.exe.config` beside `ctapdash.exe`: it lets the native window
  load its bundled .NET assemblies after extraction from a downloaded ZIP.
  For older builds reporting `Failed to resolve Python.Runtime.Loader.Initialize`,
  right-click the downloaded ZIP, choose _Properties_ → _Unblock_ → _Apply_,
  then extract it again into a fresh directory.

On Windows and macOS the dashboard opens in its own window. On Linux it starts
a local server and opens your usual browser, because the native window there
would need a system WebKitGTK installation.

## Configuration

Without a configuration path, the dashboard saves CTAP output directories to
`ctapdash/config.toml` in your platform's user configuration directory. The
setup page appears when no directories have been added. After that, use the
gear beside the dataset selector to add or remove directories. Changes save
automatically and the dashboard refreshes when you close the dialog.

Passing `--config` or setting `CTAPDASH_SETTINGS` loads that TOML file in
read-only mode. Edit the file outside the dashboard to change its sources.

---

# Advanced usage

## Command line usage

You can also write a configuration file manually, e.g. `conf.toml`:

```toml
[sources]
source_name = "/path/to/TAPPED"
```

Then either pass it on the command line:

```bash
ctapdash --config /path/to/conf.toml
```

or set `CTAPDASH_SETTINGS=/path/to/conf.toml` in the environment.

| Option         | Effect                                                      |
| -------------- | ----------------------------------------------------------- |
| `--host HOST`  | Bind address (default `127.0.0.1`)                          |
| `--port N`     | Serve on a fixed port instead of a free one                 |
| `--mode MODE`  | `auto` (default), `native`, `browser`, or `server`          |
| `--reload`     | Restart on source changes (requires watchfiles; not frozen) |
| `--debug`      | Show tracebacks in the browser, implies `--reload`          |
| `--smoke-test` | Start up, self-check, and exit                              |

Freshness is checked at registration using `.set` mtimes. External `.fdt` changes
and removed recordings are not detected. Re-add an existing source in the dialog to
check it again after editing `.set` files; there is no filesystem watcher.

`ctapdash-warm --config conf.toml` warms only the metadata pickle caches.

## Developing

```bash
uv sync
npm ci
uv run python -m ctapdash.build
uv run ctapdash --config conf.toml
```

`--debug` implies `--reload`, so `uv run ctapdash --config conf.toml --debug`
restarts the server whenever you edit a source file. Python changes restart the
server directly; edits to declared frontend inputs (JS, CSS, templates) and to
the TypeScript sources of the Bokeh extension restart the server and recompile
their bundles first, so `src/venn_ts` is picked up without a manual
`ctapdash.build` run. Reloading serves in the browser: uvicorn's reloader runs
the application in a subprocess, which cannot own the main thread as the native
window needs. `--smoke-test` turns reload off.

`uv run uvicorn ctapdash.asgi:create_app_from_env --factory` also works if you want a
plain ASGI server. Build browser assets first when starting through ASGI directly.
Node.js and npm are needed during development and packaging. `ctapdash.build`
bundles `src/js` with esbuild, compiles `src/css` with the Tailwind CLI, and
invokes `venn_ts.build` for the Bokeh extension. The libraries the pages need
(htmx and its extensions, Alpine, Tabulator, Tailwind) are npm dependencies
compiled into `static/generated/index.js` and `static/generated/index.css`;
nothing is fetched at runtime. Normal CLI startup rebuilds changed sources;
frozen builds ship the compiled assets and skip compilation. `npm run watch`
rebuilds on change and `npm run check` type-checks the components.

### Building a release locally

```bash
uv run pyinstaller ctapdash.spec --noconfirm --clean
./dist/ctapdash/ctapdash --smoke-test
```

`--smoke-test` starts the server, requests the pages and static trees, and
forces the lazily-imported MNE and matplotlib code paths. It is the check that
catches PyInstaller problems, since those are runtime import failures rather
than build failures. It works unfrozen too (`uv run ctapdash --smoke-test`),
so you can compare the two directly when something breaks only in the bundle.

CI builds all four targets on every push and attaches them to a GitHub
Release on tags matching `v*`.

### Tests and dummy data

```bash
uv sync --group test
uv run playwright install chromium
uv run pytest
```

The Playwright tests in `tests/e2e` launch the real dashboard with a temporary
TOML configuration and synthetic CTAP output. They cover every page, including
loaded EEG plots, channel statistics, QC images, and logs. Run just the browser
checks with `uv run pytest tests/e2e` (add `--headed` to watch them).

To generate the same small dataset for manual use:

```bash
uv run python -m tests.dummy_data /tmp/ctap-dummy
uv run ctapdash --config /tmp/ctap-dummy/conf.toml
```

No reference participant files are required or copied. The generated `TAPPED`
directory mirrors the numbered step sets, logs, and quality-control
layout of CTAP output.

To browse a branched study, place its ctapinputs v1 design or resolved job at
`TAPPED/ctap-job.json` and configure `TAPPED/` as a single source. The study
overview shows the pipeline tree and a single participant list across its
branches. Select a participant to browse their recordings. The overview table,
Classic EEG viewer, channel statistics and Venndiff identify recordings by
branch and step set. Venndiff can overlay recordings from different branches in one comparison. Logs and QC also retain their branch of origin.

For example, `ctapinputs design runctap_study.m -o TAPPED/ctap-job.json` exports
a design without the original recordings. Planned branches with missing output
directories still show their configured calls. You can also configure an
individual analysis directory directly. Runs without a manifest use directory
and log discovery.

### VennDiff zoom benchmark

In GitHub Actions, choose **VennDiff zoom benchmark → Run workflow**. The
manual workflow runs Firefox and Chrome on Linux, Edge on Windows and Safari
on macOS. Each job writes a summary table and uploads a JSON trace with the
browser version, viewport, idle intervals, zoom targets and renderer paints.

To run locally with Chrome installed, use

```bash
ZOOM_BROWSER=chrome uv run --locked --group test --group benchmark python -m pytest -qs tests/e2e/benchmark_zoom.py
```

The trace goes to `profiles/zoom-chrome.json`. Other choices are `edge`,
`firefox` (requires a display or `xvfb-run`) and `safari` (enable Remote
Automation). Selenium manages the browser drivers.

The benchmark moves the time scrollbar once per animation frame on a seeded
16-channel, ten-minute recording. It zooms into the center down to the
minimum span, returns to the overview, then rapidly reverses direction around
the 80% mark. These scenarios share the viewer's tile cache.

- **Painted** counts targets with a matching Venn layer paint before the next
  update. **Complete** also requires every visible tile at the requested
  resolution. The final target gets up to 30 seconds to finish.
- **Lag** measures time to the first matching paint for painted targets.
  **Longest update gap** includes skipped targets. **Final complete** measures
  time from the last input to its first complete paint.
- **Frame** and **Worst** report the 95th percentile and maximum animation
  frame interval during input. **Jitter** measures absolute changes between
  consecutive intervals. **Est. dropped** sums missed refreshes by rounding
  each interval to the nearest multiple of the median of 60 idle intervals.

Paint timing ends when the renderer submits its WebGL work. These metrics
cannot verify physical display presentation. Compare repeated runs on the
same browser and runner type. CI checks that the viewer finishes each zoom
and reports the timings without enforcing performance thresholds.
