"""
timing.py
=========
Inference time: how long the browser takes to evaluate the compiled network
once, from the moment the attacker switches it on.

PROTOCOL
  1. load the attack page and wait for the target iframe to fire `load`, so the
     content being stolen is present before anything is timed;
  2. wait 5 s, unmeasured, so nothing left over from page load is in flight;
  3. t0 = performance.now();
  4. switch the ENTIRE chain on in one synchronous statement;
  5. drive requestAnimationFrame, recording every frame delta, until 5
     consecutive frames come in at the idle frame period;
  6. inference time = timestamp of the FIRST of those 5 idle frames, minus t0.
     The other four only confirm the render is done.

HOW THE CHAIN IS SWITCHED ON. The three page shapes activate differently: cup
and cats/dogs add classes on DOMContentLoaded, while the face CSS pages carry
static `#w0{filter:url(#..)}` rules that are live at parse time. Rather than
rewrite each page's JS, a stylesheet suppressing every filter is injected before
first paint, and step 4 removes it. One DOM mutation releases the whole chain at
once, which is what the protocol asks for, and it works on any page shape.

TWO THINGS THIS GETS WRONG IF DONE CARELESSLY:

* Headless has no vsync. Frame deltas collapse toward zero, every frame looks
  "idle", and the 5-consecutive-frames rule fires immediately on a render that
  has not finished. Timing runs MUST be headed -- `require_headed()` refuses
  otherwise.
* 16.6 ms is not a constant. The idle period is measured on the same page with
  the chain suppressed, and the threshold is derived from that measurement, so a
  120 Hz or a throttled display shows up in the data instead of corrupting it.

The full frame-delta trace is returned, not just the scalar. If a chain settles
inside a single frame the scalar is floored at one frame period, and the trace
is the only thing that reveals it.
"""

# Injected before first paint; step 4 removes it.
SUPPRESS_ID = '__chain_off'
SUPPRESS_JS = f"""
(() => {{
  const s = document.createElement('style');
  s.id = '{SUPPRESS_ID}';
  s.textContent = '*{{filter:none!important;-webkit-filter:none!important;' +
                  'backdrop-filter:none!important}}';
  const put = () => (document.head || document.documentElement).appendChild(s);
  if (document.head || document.documentElement) put();
  else document.addEventListener('readystatechange', put, {{once: true}});
}})();
"""

_FRAME_PERIOD_JS = """(n) => new Promise(resolve => {
  const d = [];
  let prev = null;
  const tick = (now) => {
    if (prev !== null) d.push(now - prev);
    prev = now;
    if (d.length >= n) resolve(d); else requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})"""

# Steps 3-6. Returns the whole trace so the scalar can be audited.
_MEASURE_JS = """(cfg) => new Promise(resolve => {
  const off = document.getElementById(cfg.suppressId);
  if (!off) { resolve({error: 'suppressor missing -- chain was never off'}); return; }

  const deltas = [];
  let prev = null, idle = 0, firstIdle = null;

  const tick = (now) => {
    if (prev !== null) {
      const d = now - prev;
      deltas.push(d);
      if (d <= cfg.idleThreshold) {
        if (idle === 0) firstIdle = now;
        idle += 1;
      } else {
        idle = 0;
        firstIdle = null;
      }
    }
    prev = now;
    if (idle >= cfg.idleRun || deltas.length >= cfg.maxFrames) {
      resolve({
        t0: t0,
        deltas: deltas,
        frames: deltas.length,
        settledAt: firstIdle,
        inference_ms: (firstIdle === null) ? null : (firstIdle - t0),
        converged: idle >= cfg.idleRun,
      });
      return;
    }
    requestAnimationFrame(tick);
  };

  // t0 and the release are adjacent and synchronous: nothing runs between the
  // clock reading and the chain becoming live. `keepCss` releases only part of
  // the chain, which is how the prefix-scaling check runs on the same page.
  const t0 = performance.now();
  if (cfg.keepCss) { off.textContent = cfg.keepCss; } else { off.remove(); }
  requestAnimationFrame(tick);
})"""


def require_headed(browser_or_flag):
    """Refuse to produce a timing number from a headless browser."""
    headless = (browser_or_flag if isinstance(browser_or_flag, bool)
                else getattr(browser_or_flag, '_headless', True))
    if headless:
        raise SystemExit(
            'inference timing must run headed: headless Chromium has no vsync, '
            'so every frame delta looks idle and the settle criterion fires on '
            'an unfinished render. Re-run without --headless.')


def install_suppressor(context_or_page):
    """Make every filter inert before the page paints for the first time."""
    context_or_page.add_init_script(SUPPRESS_JS)


def measure_frame_period(page, n=60):
    """The display's idle frame period, measured on this page, chain off.

    Returns (median_ms, samples). Never assume 16.6.
    """
    d = page.evaluate(_FRAME_PERIOD_JS, n)
    s = sorted(d)
    median = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
    return median, d


def suppress_css(selectors):
    """A rule that keeps only `selectors` inert -- the rest of the chain runs.

    Must name `backdrop-filter` as well as `filter`. Chrome 150+ disables
    `filter: url()` over cross-origin content, so the pages now carry the chain
    as `backdrop-filter` on sibling layers; a rule that only says `filter:none`
    suppresses nothing there, and the prefix scan would silently time the full
    chain at every prefix length.
    """
    if not selectors:
        return None
    return (','.join(selectors)
            + '{filter:none!important;-webkit-filter:none!important;'
              'backdrop-filter:none!important;'
              '-webkit-backdrop-filter:none!important}')


def measure_inference(page, frame_period_ms, *, tolerance=1.15,
                      idle_run=5, max_frames=3000, keep_suppressed=None):
    """Steps 3-6. Returns the result dict, with the frame-delta trace.

    `keep_suppressed` is a CSS rule (see `suppress_css`) leaving part of the
    chain switched off, used by the prefix-scaling check.
    """
    cfg = {
        'suppressId': SUPPRESS_ID,
        'idleThreshold': frame_period_ms * tolerance,
        'idleRun': idle_run,
        'maxFrames': max_frames,
        'keepCss': keep_suppressed,
    }
    r = page.evaluate(_MEASURE_JS, cfg)
    if 'error' in r:
        raise AssertionError(r['error'])
    r['frame_period_ms'] = frame_period_ms
    r['idle_threshold_ms'] = cfg['idleThreshold']
    d = r['deltas']
    r['slow_frames'] = sum(1 for x in d if x > cfg['idleThreshold'])
    r['max_frame_ms'] = max(d) if d else None
    r['sum_slow_ms'] = sum(x for x in d if x > cfg['idleThreshold'])
    return r


def summary_columns(r):
    """Flat fields for a result CSV row; the trace is stored separately."""
    return {
        'inference_ms': None if r['inference_ms'] is None else round(r['inference_ms'], 2),
        'converged': 'YES' if r['converged'] else 'NO',
        'frames_observed': r['frames'],
        'slow_frames': r['slow_frames'],
        'max_frame_ms': None if r['max_frame_ms'] is None else round(r['max_frame_ms'], 2),
        'sum_slow_ms': round(r['sum_slow_ms'], 2),
        'frame_period_ms': round(r['frame_period_ms'], 3),
        'idle_threshold_ms': round(r['idle_threshold_ms'], 3),
    }


_RAF_WINDOW_JS = """(cfg) => new Promise(resolve => {
  const deltas = [];
  let prev = null, t0 = null;
  function tick(now) {
    if (t0 === null) { t0 = now; (0, eval)(cfg.release); }   // release adjacent to the clock
    else { deltas.push([+(now - t0).toFixed(1), +(now - prev).toFixed(2)]); }
    prev = now;
    if (t0 !== null && (now - t0) >= cfg.windowMs) { resolve({deltas: deltas}); return; }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})"""


def record_raf_window(page, release_js, window_ms=20000):
    """Switch the chain on and record EVERY requestAnimationFrame delta for a FIXED window.

    Ron's protocol: do not stop early (the old 5-idle-frames stop rule fired at random points
    around the render and gave 1.4s vs 3.2s on the same probe). Record the whole window, then
    find where the frame rate settles back to the display's idle period -- the moment of the LAST
    slow frame is when inference finished; everything after it is steady 60fps.

    `release_js` is a JS statement that switches the chain on (e.g. set #lyr backdrop-filter to the
    chain). Returns the raw trace [[t_ms, delta_ms], ...]. Headed only (headless has no vsync, so
    every delta looks idle -- see require_headed)."""
    return page.evaluate(_RAF_WINDOW_JS, {'release': release_js, 'windowMs': window_ms})['deltas']


def raf_inference_end(deltas, idle_threshold):
    """Decode the trace: inference finished at the LAST frame slower than idle_threshold.

    After that frame the render is done and the page holds steady at the idle frame period.
    Returns the end time plus diagnostics; `steady_tail` confirms the window actually settled."""
    slow = [(t, d) for t, d in deltas if d > idle_threshold]
    end = slow[-1][0] if slow else 0.0
    tail = [d for t, d in deltas if t > end]          # frames after the last stall
    return {
        'inference_end_ms': round(end, 1),
        'n_slow_frames': len(slow),
        'sum_slow_ms': round(sum(d for _t, d in slow), 1),
        'max_frame_ms': round(max((d for _t, d in deltas), default=0.0), 1),
        'frames': len(deltas),
        'steady_tail_frames': len(tail),
        'steady_tail_ok': len(tail) >= 5 and all(d <= idle_threshold for d in tail),
    }


def measure_render_settle(page, read_tile, *, t0_release, poll_ms=80, stable_polls=5,
                          max_ms=60000, min_change=1.0):
    """Inference time by RENDERED-OUTPUT stability, the thread-agnostic replacement for the
    RAF frame-delta method on backdrop/compositor chains.

    RAF counts main-thread frames, but a `backdrop-filter` chain rasterizes on the
    compositor/GPU/raster threads, so the main thread can idle (frames come in at the display
    period, `measure_inference` "converges") while the render is still in flight. Measured: the
    same face probe timed 1.4 s then 3.2 s on consecutive runs, and a fixed 3.5 s settle already
    yields the correct decision -- so the RAF number is not the render time.

    This instead switches the chain on (`t0_release()` -- one synchronous statement, adjacent to
    the clock read) and then polls the RENDERED tile until it stops changing:

      settle time = time of the FIRST of `stable_polls` consecutive reads that differ from the
      previous read by < `min_change`, minus t0.

    `read_tile()` must return a scalar summarising the whole tile (e.g. its mean over a
    whole-frame screenshot slice -- never a clipped backdrop read). The caller owns the readback
    so this stays model-agnostic.

    Returns a dict with the scalar and the full (t_ms, value) trace, so a floor-at-one-poll or a
    never-settled case is visible rather than hidden.
    """
    import time as _time
    t0 = _time.perf_counter()
    t0_release()
    trace = []
    prev = None
    stable = 0
    first_stable_t = None
    settled_ms = None
    while True:
        v = read_tile()
        t_ms = (_time.perf_counter() - t0) * 1000.0
        trace.append((round(t_ms, 1), round(float(v), 4)))
        if prev is not None and abs(v - prev) < min_change:
            if stable == 0:
                first_stable_t = t_ms
            stable += 1
            if stable >= stable_polls:
                settled_ms = first_stable_t
                break
        else:
            stable = 0
            first_stable_t = None
        prev = v
        if t_ms > max_ms:
            break
        _time.sleep(poll_ms / 1000.0)
    return {
        'settle_ms': None if settled_ms is None else round(settled_ms, 1),
        'converged': settled_ms is not None,
        'polls': len(trace),
        'poll_ms': poll_ms,
        'stable_polls': stable_polls,
        'trace': trace,
    }


def settle_columns(r):
    """Flat fields for a result CSV row; the (t,value) trace is stored separately."""
    return {
        'inference_ms': r['settle_ms'],
        'converged': 'YES' if r['converged'] else 'NO',
        'polls': r['polls'],
        'poll_ms': r['poll_ms'],
    }


def machine_info(page):
    """The timing number is meaningless without the machine it came from."""
    import platform
    ua = page.evaluate('() => navigator.userAgent')
    return {
        'user_agent': ua,
        'platform': platform.platform(),
        'processor': platform.processor(),
        'device_pixel_ratio': page.evaluate('() => window.devicePixelRatio'),
        'screen': page.evaluate('() => screen.width + "x" + screen.height'),
    }


def cdp_metrics(page):
    """Nodes + main-thread durations via CDP Performance.getMetrics (one shot).

    Shared by every per-probe cost measurement (`bench_xo.py`, `run_xo_face.py
    --time-n`) so `nodes`/`js_heap_mb`/`layout_ms`/`recalc_style_ms`/`script_ms`
    mean the same thing in every `*_bench.csv` -- one place, not a copy that
    drifts.
    """
    try:
        client = page.context.new_cdp_session(page)
        client.send('Performance.enable')
        m = {x['name']: x['value'] for x in client.send('Performance.getMetrics')['metrics']}
        return {
            'nodes': int(m.get('Nodes', 0)),
            'js_heap_mb': round(m.get('JSHeapUsedSize', 0) / 1048576.0, 2),
            'layout_ms': round(m.get('LayoutDuration', 0) * 1000.0, 3),
            'recalc_style_ms': round(m.get('RecalcStyleDuration', 0) * 1000.0, 3),
            'script_ms': round(m.get('ScriptDuration', 0) * 1000.0, 3),
        }
    except Exception as e:
        return {'nodes': -1, 'js_heap_mb': -1, 'layout_ms': -1,
                'recalc_style_ms': -1, 'script_ms': -1, 'cdp_error': str(e)}
