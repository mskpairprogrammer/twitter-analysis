---
name: no-regressions
description: Use before changing how existing code behaves in this repo (a new mode, option, branch, code path, refactor, or moving work to another process/thread), so the change doesn't silently break something that already worked. Covers finding the earlier fixes on the same code, keeping their guarantees on every new path, and checking them in the real app before saying it's done.
---

# Don't break what already works

A change usually breaks old behavior in one way: it adds a **new path** (a mode, a setting, a branch, a background
process) and the old fix only lives on the **old path**. The old tests still pass because they only exercise the
old path. Example from this repo: opening the app window in the user's own Chrome profile skipped the earlier
"always open maximized" fix. That fix ran on a daemon thread, and the new path made the launcher exit within a
second, killing the thread. Every test passed; the window opened small.

Work through these steps for any change to existing behavior. Keep it proportionate: a one-line text fix needs
step 1 only; a new mode or code path needs all of them.

## 1. Find what this code already promises

Before editing, list the guarantees the code you're touching already gives:

- `git log --oneline -L <start>,<end>:<file>` or `git log -S "<function or flag>" --oneline` shows the earlier
  fixes on those lines. Read their commit messages: each one is a promise ("opens maximized", "survives the page
  being left", "never edits the user's own Chrome profile").
- Read the comments in and around the function: in this repo they record *why* (for example "Belt and braces:
  if the browser still restores a smaller saved size…").
- `grep` the tests for the function name: each test name is a promise too.
- Check the user's memory and recent conversation for features they asked for on this code.

Write the list down (in your reply or your plan), one line per promise.

## 2. Check each promise on every path

For every new branch, mode or setting value your change adds, go through the list from step 1 and ask: does this
path still keep that promise? Typical traps:

- **Process and thread lifetime**: work on a daemon thread dies when the process exits. If the new path makes the
  process exit sooner (a browser hand-off, an early `return`, a detached worker), anything left on a background
  thread is lost. Do it before returning, or join the thread.
- **Work moved to another process** (`trade_ideas.core.bg_jobs`, detached workers): patches, caches, session state
  and in-memory locks don't follow it. Settings are re-read there; Streamlit `st.*` calls don't work there.
- **A guard that only one branch has**: retries, timeouts, locks, file-busy handling (Windows `PermissionError` when
  another process reads a file you replace), the `[youtube] sync_window`-style limits.
- **A setting with a new value**: every old caller still gets the old behavior by default.
- **Streamlit reruns**: work inside a page script can be cut off by any click; long work belongs in a background job
  (`trade_ideas.ui.bg_ui`).

If a promise doesn't hold on the new path, either carry it over or tell the user plainly which old behavior the
new path drops and why.

## 3. Test the new path, not only the old one

- Add a test that runs the **new** path and checks the old promise there (for example: "in own-profile mode the
  window is still maximized, and before `launch()` returns").
- Run the existing tests for everything you touched: `.venv/Scripts/python.exe -m unittest tests.<module> ...`
  (this repo uses unittest, not pytest; a full run is
  `.venv/Scripts/python.exe -m unittest $(ls tests/test_*.py | sed 's#tests/#tests.#; s#\.py$##')`).
  Known pre-existing failures: `test_version_seven_database_gains_review_cache` and two `test_admin` tests; the
  `*_outlives_*` worker tests can fail when the PC is busy (rerun them alone).
- Tests mock the OS, the browser and the network, so they can't see timing, window, process or file-lock problems.

## 4. Check it for real when the behavior is visible

When the change touches something the user sees or something the OS does (windows, launch, background workers,
file locks, scheduled runs, network retries), check it in the real environment before calling it done:

- Window state: enumerate windows with `ctypes` (`EnumWindows`, `IsZoomed`) instead of assuming.
- Pages: render with `streamlit.testing.v1.AppTest` against the real database for exceptions, or drive a separate
  server on port 8599 (`--server.fileWatcherType none`, restart it after each edit) with Playwright.
- Background jobs: start one for real and read its status file (`<db>.job-<name>.json`).
- Don't disturb the user's running app or data to test; say what you couldn't check.

## 5. Report it honestly

In the final message, say which earlier behaviors you checked on the new path and how (test, real check), and name
anything you couldn't verify. If the change does break an earlier behavior, say so first, not at the end.
