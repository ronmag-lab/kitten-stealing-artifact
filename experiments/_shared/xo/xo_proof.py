"""
xo_proof.py
===========
Evidence, recorded per run, that the filtered iframe really is cross-origin.

Claiming "the target is cross-origin" because the URL looks different is not
evidence. This asks the browser: reaching into the frame's document and into its
location must both throw `SecurityError`. The answer is written into every
result CSV, so any row in the paper can be traced back to a run where the
isolation was checked rather than assumed.

The check runs from the driver via `page.evaluate`, so no attack page needs to
carry harness code.

    import xo_proof
    rec = xo_proof.check(page)
    xo_proof.assert_isolated(rec)     # raises unless the browser blocked both
    row.update(xo_proof.columns(rec)) # xo_verified / xo_frame_origin / ...

`assert_open` is the negative control: point the iframe at the attacker origin
and the same check must report NOT blocked. Without it, a check that always
passes and a check with teeth look identical.
"""

_JS = """(sel) => {
  const f = document.querySelector(sel);
  if (!f) return {error: 'no iframe matching ' + sel};
  const r = {
    selector: sel,
    frame_origin: new URL(f.src, location.href).origin,
    page_origin: location.origin,
  };
  r.different = r.frame_origin !== r.page_origin;
  // Chrome does not throw for a cross-origin contentDocument -- it hands back
  // null. Report that as its own outcome instead of letting the null deref
  // surface as an unrelated-looking TypeError.
  try {
    const d = f.contentDocument;
    if (d === null) { r.doc_blocked = 'null'; }
    else { void d.body; r.doc_blocked = false; }
  } catch (e) { r.doc_blocked = e.name; }
  // location IS a throw: the property exists but reading href is denied.
  try { void f.contentWindow.location.href; r.loc_blocked = false; }
  catch (e) { r.loc_blocked = e.name; }
  return r;
}"""

# Both are refusals to hand the embedder the frame's content.
BLOCKED = frozenset(('SecurityError', 'null'))


def check(page, selector='iframe.ti'):
    """Ask the live page what the browser allows across the frame boundary."""
    rec = page.evaluate(_JS, selector)
    if 'error' in rec:
        raise AssertionError(f'cross-origin check failed: {rec["error"]}')
    return rec


def is_isolated(rec):
    return (rec['different']
            and rec['doc_blocked'] in BLOCKED
            and rec['loc_blocked'] in BLOCKED)


def assert_isolated(rec):
    """The frame must be a different origin AND unreadable in both ways."""
    if not is_isolated(rec):
        raise AssertionError(
            'iframe is not cross-origin isolated: '
            f'page={rec["page_origin"]} frame={rec["frame_origin"]} '
            f'different={rec["different"]} doc_blocked={rec["doc_blocked"]} '
            f'loc_blocked={rec["loc_blocked"]}')


def assert_open(rec):
    """Negative control: a same-origin frame must NOT be blocked.

    Run once against an iframe pointed at the attacker origin. If this passes
    too, the check is vacuous and every `xo_verified` in the results is worthless.
    """
    if rec['different'] or rec['doc_blocked'] or rec['loc_blocked']:
        raise AssertionError(
            'negative control failed -- a same-origin frame reported as blocked: '
            f'{rec}')


def assert_non_vacuous(page):
    """Prove the isolation check also recognizes a readable same-origin frame.

    The temporary iframe navigates to the current attacker page.  A dedicated
    selector prevents the target page's iframe from being inspected by mistake.
    The element is removed even when the assertion fails.
    """
    selector = '#xo-proof-negative-control'
    page.evaluate("""() => {
      const f = document.createElement('iframe');
      f.id = 'xo-proof-negative-control';
      f.src = location.href;
      f.style.display = 'none';
      document.body.appendChild(f);
    }""")
    try:
        page.wait_for_function(
            "() => { const f=document.querySelector('#xo-proof-negative-control'); "
            "return f && f.contentDocument && f.contentDocument.readyState === 'complete'; }")
        rec = check(page, selector)
        assert_open(rec)
        return rec
    finally:
        page.evaluate("() => document.querySelector('#xo-proof-negative-control')?.remove()")


def columns(rec):
    """Flat fields for a result CSV row."""
    return {
        'xo_verified': 'YES' if is_isolated(rec) else 'NO',
        'xo_page_origin': rec['page_origin'],
        'xo_frame_origin': rec['frame_origin'],
        'xo_doc_blocked': rec['doc_blocked'] or 'NO',
        'xo_loc_blocked': rec['loc_blocked'] or 'NO',
    }
