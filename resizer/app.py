from __future__ import annotations

import asyncio
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    Log,
    ProgressBar,
    Select,
    Static,
    Switch,
)

from resizer.core import (
    DEFAULT_NAME_PATTERN,
    Mode,
    _process_one_worker,
    ensure_safe_paths,
    scan_images,
    write_manifest,
)


@dataclass
class RunConfig:
    input_root: Path
    output_root: Path
    mode: Mode
    overwrite: bool
    name_pattern: str
    workers: int


class BatchProgress(Message):
    def __init__(self, completed: int, total: int, result: dict) -> None:
        super().__init__()
        self.completed = completed
        self.total = total
        self.result = result


class BatchFinished(Message):
    def __init__(self, rows: list[dict], manifest_path: Path, cancelled: bool) -> None:
        super().__init__()
        self.rows = rows
        self.manifest_path = manifest_path
        self.cancelled = cancelled


class BatchError(Message):
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message


class ResizerApp(App[None]):
    TITLE = "Batch Image Resizer"
    SUB_TITLE = "Resize images to 224x224"
    CSS = """
    Screen {
        layout: vertical;
    }
    #form {
        height: auto;
        padding: 1 2;
        border: solid $primary;
        margin: 1 2;
    }
    .row {
        height: auto;
        margin-bottom: 1;
        align: left middle;
    }
    .label {
        width: 18;
        padding-top: 1;
    }
    .field {
        width: 1fr;
    }
    #mode {
        width: 30;
    }
    #buttons {
        height: auto;
        margin-top: 1;
    }
    #buttons Button {
        margin-right: 2;
    }
    #status {
        height: auto;
        padding: 0 2;
        margin: 0 2;
    }
    #progress {
        margin: 0 2 1 2;
    }
    #log {
        height: 1fr;
        min-height: 10;
        margin: 0 2 1 2;
        border: solid $secondary;
    }
    #summary {
        height: auto;
        padding: 0 2 1 2;
        color: $text;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit"),
        Binding("ctrl+l", "clear_log", "Clear log"),
    ]

    running: reactive[bool] = reactive(False)
    cancel_requested: bool = False

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="form"):
            with Horizontal(classes="row"):
                yield Label("Input folder:", classes="label")
                yield Input(placeholder="e.g. C:/images or ./input", id="input_path", classes="field")
            with Horizontal(classes="row"):
                yield Label("Output folder:", classes="label")
                yield Input(value="./dist", placeholder="./dist", id="output_path", classes="field")
            with Horizontal(classes="row"):
                yield Label("Mode:", classes="label")
                yield Select(
                    [("Pad (keep aspect, black borders)", "pad"), ("Crop (center crop)", "crop"), ("Stretch", "stretch")],
                    value="pad",
                    id="mode",
                    allow_blank=False,
                )
            with Horizontal(classes="row"):
                yield Label("Name pattern:", classes="label")
                yield Input(
                    value=DEFAULT_NAME_PATTERN,
                    placeholder=DEFAULT_NAME_PATTERN,
                    id="name_pattern",
                    classes="field",
                )
            with Horizontal(classes="row"):
                yield Label("", classes="label")
                yield Static(
                    "Tokens: {slug} {hash8} {stem} {mode} {w} {h}  ('.png' added automatically)",
                    id="name_pattern_hint",
                )
            with Horizontal(classes="row"):
                yield Label("Overwrite:", classes="label")
                yield Switch(value=False, id="overwrite")
                yield Label("  (replace existing outputs of same mode)", id="overwrite_hint")
            with Horizontal(id="buttons"):
                yield Button("Start", id="start", variant="primary")
                yield Button("Cancel", id="cancel", variant="error", disabled=True)
        yield Static("Ready.", id="status")
        yield ProgressBar(total=100, show_eta=False, id="progress")
        yield Log(id="log", highlight=True)
        yield Static("Done: 0 | Skipped: 0 | Failed: 0 | Total: 0", id="summary")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#input_path", Input).focus()

    def action_clear_log(self) -> None:
        self.query_one("#log", Log).clear()

    def _set_running(self, running: bool) -> None:
        self.running = running
        self.query_one("#start", Button).disabled = running
        self.query_one("#cancel", Button).disabled = not running
        self.query_one("#input_path", Input).disabled = running
        self.query_one("#output_path", Input).disabled = running
        self.query_one("#mode", Select).disabled = running
        self.query_one("#name_pattern", Input).disabled = running
        self.query_one("#overwrite", Switch).disabled = running

    def _log(self, message: str) -> None:
        self.query_one("#log", Log).write_line(message)

    def _set_status(self, message: str) -> None:
        self.query_one("#status", Static).update(message)

    def _set_summary(self, done: int, skipped: int, failed: int, total: int) -> None:
        self.query_one("#summary", Static).update(
            f"Done: {done} | Skipped: {skipped} | Failed: {failed} | Total: {total}"
        )

    def _validate_and_build_config(self) -> RunConfig:
        input_raw = self.query_one("#input_path", Input).value.strip()
        output_raw = self.query_one("#output_path", Input).value.strip() or "./dist"
        mode = self.query_one("#mode", Select).value
        name_pattern = self.query_one("#name_pattern", Input).value.strip() or DEFAULT_NAME_PATTERN
        overwrite = bool(self.query_one("#overwrite", Switch).value)

        if not input_raw:
            raise ValueError("Input folder path is required.")

        input_root = Path(input_raw).expanduser()
        # Resolve relative to CWD as given.
        if not input_root.is_absolute():
            input_root = (Path.cwd() / input_root)
        input_root = input_root.resolve()

        output_root = Path(output_raw).expanduser()
        if not output_root.is_absolute():
            output_root = (Path.cwd() / output_root)
        output_root = output_root.resolve()

        if mode not in ("pad", "crop", "stretch"):
            raise ValueError("Invalid mode selected.")

        # Basic guard: filename pattern must not create path separators.
        if "/" in name_pattern or "\\" in name_pattern:
            raise ValueError("Name pattern must be a filename (no path separators).")

        ensure_safe_paths(input_root, output_root)

        workers = max(1, min(8, (os.cpu_count() or 2)))
        return RunConfig(
            input_root=input_root,
            output_root=output_root,
            mode=mode,  # type: ignore[arg-type]
            overwrite=overwrite,
            name_pattern=name_pattern,
            workers=workers,
        )

    @on(Button.Pressed, "#start")
    def handle_start(self) -> None:
        if self.running:
            return
        try:
            config = self._validate_and_build_config()
        except Exception as e:
            self._log(f"[ERROR] {e}")
            self._set_status(f"Validation error: {e}")
            return

        self.cancel_requested = False
        self._counts = {"processed": 0, "skipped": 0, "failed": 0}
        self._set_running(True)
        self.query_one("#progress", ProgressBar).update(total=100, progress=0)
        self._set_summary(0, 0, 0, 0)
        self._log(f"Scanning: {config.input_root}")
        self._log(f"Output:   {config.output_root}")
        self._log(
            f"Mode: {config.mode} | Overwrite: {config.overwrite} | Name: {config.name_pattern}.png | Workers: {config.workers}"
        )
        self._set_status("Scanning images...")
        self.run_batch(config)

    @on(Button.Pressed, "#cancel")
    def handle_cancel(self) -> None:
        if not self.running:
            return
        self.cancel_requested = True
        self._log("Cancel requested. Waiting for in-flight tasks to finish...")
        self._set_status("Cancelling...")

    @work(thread=True, exclusive=True, group="batch")
    def run_batch(self, config: RunConfig) -> None:
        """Background worker that coordinates ProcessPoolExecutor."""
        try:
            images = scan_images(config.input_root, config.output_root)
        except Exception as e:
            self.post_message(BatchError(f"Scan failed: {type(e).__name__}: {e}"))
            return

        total = len(images)
        if total == 0:
            self.post_message(BatchError("No supported images found in the input folder."))
            return

        self.call_from_thread(self._log, f"Found {total} image(s). Starting...")
        self.call_from_thread(self._set_status, f"Processing 0/{total}...")

        rows: list[dict] = []
        completed = 0
        cancelled = False

        # Use ProcessPoolExecutor for actual image processing.
        # We submit in chunks to allow responsive cancellation.
        max_workers = config.workers
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                pending = set()
                it = iter(images)

                def submit_next() -> bool:
                    try:
                        src = next(it)
                    except StopIteration:
                        return False
                    args = (
                        str(src),
                        str(config.input_root),
                        str(config.output_root),
                        config.mode,
                        config.overwrite,
                        None,
                        config.name_pattern,
                    )
                    pending.add(executor.submit(_process_one_worker, args))
                    return True

                # Prime the queue
                for _ in range(max_workers * 2):
                    if not submit_next():
                        break

                while pending:
                    # Check cancellation before waiting for more results.
                    if self.cancel_requested:
                        cancelled = True
                        # Don't submit new tasks; wait for in-flight ones.
                        for fut in pending:
                            try:
                                res = fut.result()
                                rows.append(res)
                                completed += 1
                                self.post_message(BatchProgress(completed, total, res))
                            except Exception as e:
                                completed += 1
                                err = {
                                    "source": "?",
                                    "output": "?",
                                    "original_width": None,
                                    "original_height": None,
                                    "mode": config.mode,
                                    "status": "failed",
                                    "error": f"{type(e).__name__}: {e}",
                                }
                                rows.append(err)
                                self.post_message(BatchProgress(completed, total, err))
                        pending.clear()
                        break

                    done_set = []
                    # Wait for at least one to complete.
                    # as_completed with timeout loop to stay responsive to cancel.
                    from concurrent.futures import wait, FIRST_COMPLETED, TimeoutError as FutTimeout

                    finished, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    if not finished:
                        continue
                    for fut in finished:
                        pending.discard(fut)
                        try:
                            res = fut.result()
                        except Exception as e:
                            res = {
                                "source": "?",
                                "output": "?",
                                "original_width": None,
                                "original_height": None,
                                "mode": config.mode,
                                "status": "failed",
                                "error": f"{type(e).__name__}: {e}",
                            }
                        rows.append(res)
                        completed += 1
                        self.post_message(BatchProgress(completed, total, res))
                        if not self.cancel_requested:
                            submit_next()

        except Exception as e:
            self.post_message(BatchError(f"Processing failed: {type(e).__name__}: {e}"))
            return

        manifest_path = config.output_root / "manifest.csv"
        # Sort rows for stable manifest (by source then output)
        rows_sorted = sorted(rows, key=lambda r: (str(r.get("source", "")), str(r.get("output", ""))))
        try:
            write_manifest(rows_sorted, manifest_path)
        except Exception as e:
            self.post_message(BatchError(f"Failed to write manifest: {type(e).__name__}: {e}"))
            return

        self.post_message(BatchFinished(rows_sorted, manifest_path, cancelled))

    @on(BatchProgress)
    def handle_progress(self, msg: BatchProgress) -> None:
        total = msg.total or 1
        pct = int((msg.completed / total) * 100)
        self.query_one("#progress", ProgressBar).update(total=100, progress=pct)
        self._set_status(f"Processing {msg.completed}/{msg.total}...")

        r = msg.result
        status = r.get("status", "?")
        src = r.get("source", "?")
        err = r.get("error", "")
        if status == "processed":
            self._log(f"[OK] {src} -> {r.get('output','')}")
        elif status == "skipped":
            self._log(f"[SKIP] {src} ({err})")
        else:
            self._log(f"[FAIL] {src} ({err})")

        # Update summary incrementally from counts in UI state by recomputing from log? Easier to track.
        # We'll compute from stored counters.
        if not hasattr(self, "_counts"):
            self._counts = {"processed": 0, "skipped": 0, "failed": 0}
        if status in self._counts:
            self._counts[status] += 1
        else:
            self._counts["failed"] += 1
        self._set_summary(
            self._counts.get("processed", 0),
            self._counts.get("skipped", 0),
            self._counts.get("failed", 0),
            msg.total,
        )

    @on(BatchError)
    def handle_error(self, msg: BatchError) -> None:
        self._log(f"[ERROR] {msg.message}")
        self._set_status(msg.message)
        self._set_running(False)
        self._counts = {"processed": 0, "skipped": 0, "failed": 0}

    @on(BatchFinished)
    def handle_finished(self, msg: BatchFinished) -> None:
        done = sum(1 for r in msg.rows if r.get("status") == "processed")
        skipped = sum(1 for r in msg.rows if r.get("status") == "skipped")
        failed = sum(1 for r in msg.rows if r.get("status") == "failed")
        total = len(msg.rows)
        self._set_summary(done, skipped, failed, total)
        self.query_one("#progress", ProgressBar).update(total=100, progress=100 if total else 0)

        if msg.cancelled:
            self._set_status(f"Cancelled. Manifest written: {msg.manifest_path}")
            self._log(f"Cancelled. Partial manifest written to: {msg.manifest_path}")
        else:
            self._set_status(f"Finished. Manifest written: {msg.manifest_path}")
            self._log(f"Finished. Manifest written to: {msg.manifest_path}")
        self._log(f"Summary -> Done: {done}, Skipped: {skipped}, Failed: {failed}, Total: {total}")

        self._set_running(False)
        self.cancel_requested = False
        self._counts = {"processed": 0, "skipped": 0, "failed": 0}


def main() -> None:
    app = ResizerApp()
    app.run()


if __name__ == "__main__":
    main()
