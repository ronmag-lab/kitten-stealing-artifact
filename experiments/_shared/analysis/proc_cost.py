"""
proc_cost.py
============
What the chain actually costs the machine, measured across the whole Chrome
process tree instead of the main thread.

WHY NOT CDP. `Performance.getMetrics` reported `TaskDuration` of 0.0149 s for a
chain that took 15 s of wall clock. It is not wrong -- it only sees the
renderer's main thread, and an SVG filter chain rasterizes on the compositor,
raster and GPU processes. A main-thread metric therefore reads near-zero
however expensive the chain is. That is a real and reportable property of this
attack (it is nearly free on the thread a page's own JavaScript competes with),
but it cannot be the cost column.

WHAT THIS MEASURES. Every process in the browser's tree -- renderer, GPU,
compositor helpers -- sampled while the chain runs:

  cpu_seconds     summed user+system CPU consumed during the chain, MINUS the
                  idle draw measured on the same page with the chain suppressed.
                  Without that subtraction the number is mostly Chrome idling.
  peak_rss_mb     peak resident memory across the tree during the chain.
  rss_delta_mb    peak minus the pre-chain baseline.

Sampling runs in a thread because the chain is measured inside a blocking
`page.evaluate`, so nothing on the main Python thread can observe it.

CAVEAT TO CARRY INTO THE PAPER. CPU-seconds across a process tree is a
machine-level quantity: it includes whatever else Chrome does in that window,
which is why the idle baseline is subtracted and why the number is reported with
its baseline rather than alone.
"""
import threading
import time

import psutil


BROWSER_NAMES = ('chrome', 'chromium', 'msedge')


def tree_pids(root_pid, browser_only=True):
    """The browser processes under `root_pid`.

    Playwright launches Chrome under a Node driver, so the browser processes are
    grandchildren of this interpreter rather than direct children.

    `browser_only` is on by default and matters: this interpreter holds torch,
    which is 2-3 GB resident, so counting it made `peak_rss_mb` read 3765 MB and
    say nothing about the chain. Filtering by process name leaves the renderer,
    GPU and raster processes -- the ones that actually run the filter graph.
    """
    try:
        root = psutil.Process(root_pid)
    except psutil.NoSuchProcess:
        return []
    procs = [root]
    try:
        procs += root.children(recursive=True)
    except psutil.Error:
        pass
    if not browser_only:
        return procs
    out = []
    for p in procs:
        try:
            if any(b in p.name().lower() for b in BROWSER_NAMES):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def _cpu_and_rss(procs):
    cpu = rss = 0.0
    for p in procs:
        try:
            t = p.cpu_times()
            cpu += t.user + t.system
            rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return cpu, rss / (1024.0 * 1024.0)


class Sampler:
    """Sample a process tree in the background while something else blocks."""

    def __init__(self, root_pid, interval=0.2):
        self.root_pid = root_pid
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.start_cpu = None
        self.end_cpu = None
        self.start_rss = None
        self.peak_rss = 0.0
        self.samples = 0

    def _run(self):
        while not self._stop.is_set():
            procs = tree_pids(self.root_pid)
            cpu, rss = _cpu_and_rss(procs)
            self.end_cpu = cpu
            self.peak_rss = max(self.peak_rss, rss)
            self.samples += 1
            self._stop.wait(self.interval)

    def __enter__(self):
        procs = tree_pids(self.root_pid)
        self.start_cpu, self.start_rss = _cpu_and_rss(procs)
        self.end_cpu, self.peak_rss = self.start_cpu, self.start_rss
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        # One final read: the chain often ends between samples.
        cpu, rss = _cpu_and_rss(tree_pids(self.root_pid))
        self.end_cpu = max(self.end_cpu or 0.0, cpu)
        self.peak_rss = max(self.peak_rss, rss)
        self.elapsed = time.time() - self.t0
        return False

    @property
    def cpu_seconds(self):
        return max(0.0, (self.end_cpu or 0.0) - (self.start_cpu or 0.0))


class TimelineSampler:
    """Like Sampler, but records a timestamped timeline so cost can be WINDOWED after the fact.

    The RAF measurement runs a fixed 20s window, but the render finishes in ~3s; charging CPU over
    the whole 20s washes the real work out (idle subtraction eats it). This records
    (elapsed_ms, cpu_cumulative_s, rss_mb) every `interval` while the window runs, so once the RAF
    trace gives inference_end the caller can integrate cost over ONLY t0 -> inference_end.

    cpu_cumulative_s is the summed user+system CPU of the browser process tree (renderer + GPU +
    raster), which is where an SVG-filter chain actually runs -- the CDP main-thread metric reads
    ~0 for it. peak RSS is windowed the same way.
    """

    def __init__(self, root_pid, interval=0.1):
        self.root_pid = root_pid
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.samples = []          # (elapsed_ms, cpu_cumulative_s, rss_mb)

    def _run(self):
        while not self._stop.is_set():
            cpu, rss = _cpu_and_rss(tree_pids(self.root_pid))
            self.samples.append(((time.time() - self.t0) * 1000.0, cpu, rss))
            self._stop.wait(self.interval)

    def __enter__(self):
        self.t0 = time.time()
        cpu, rss = _cpu_and_rss(tree_pids(self.root_pid))
        self.samples = [(0.0, cpu, rss)]
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        cpu, rss = _cpu_and_rss(tree_pids(self.root_pid))
        self.samples.append(((time.time() - self.t0) * 1000.0, cpu, rss))
        return False

    def window_cost(self, end_ms, baseline_rate=0.0):
        """CPU-seconds and peak RSS over [0, end_ms]. `baseline_rate` (cpu-s/s, chain off) is
        subtracted over that same window so the number is the chain, not Chrome idling."""
        if not self.samples:
            return {'cpu_seconds': 0.0, 'cpu_seconds_gross': 0.0, 'peak_rss_mb': 0.0,
                    'rss_delta_mb': 0.0, 'cost_window_ms': 0.0, 'cost_samples': 0}
        start_cpu = self.samples[0][1]
        start_rss = self.samples[0][2]
        within = [s for s in self.samples if s[0] <= end_ms] or [self.samples[0]]
        end_cpu = within[-1][1]
        peak_rss = max(s[2] for s in within)
        win_ms = within[-1][0]
        gross = max(0.0, end_cpu - start_cpu)
        idle = baseline_rate * (win_ms / 1000.0)
        return {
            'cpu_seconds': round(max(0.0, gross - idle), 4),
            'cpu_seconds_gross': round(gross, 4),
            'peak_rss_mb': round(peak_rss, 1),
            'rss_delta_mb': round(peak_rss - start_rss, 1),
            'cost_window_ms': round(win_ms, 1),
            'cost_samples': len(within),
        }


def idle_rate(root_pid, seconds=2.0, interval=0.2):
    """CPU-seconds per wall second with the chain suppressed.

    Subtracting this is what separates the chain's cost from Chrome's ordinary
    background draw on the same page.
    """
    with Sampler(root_pid, interval) as s:
        time.sleep(seconds)
    return s.cpu_seconds / max(s.elapsed, 1e-6)


def columns(sampler, baseline_rate=0.0):
    """Flat fields for a result CSV row."""
    gross = sampler.cpu_seconds
    idle = baseline_rate * sampler.elapsed
    return {
        'cpu_seconds': round(max(0.0, gross - idle), 4),
        'cpu_seconds_gross': round(gross, 4),
        'cpu_idle_subtracted': round(idle, 4),
        'peak_rss_mb': round(sampler.peak_rss, 1),
        'rss_delta_mb': round(sampler.peak_rss - (sampler.start_rss or 0.0), 1),
        'cost_window_s': round(sampler.elapsed, 3),
        'cost_samples': sampler.samples,
    }
