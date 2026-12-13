"""
origins.py
==========
Two genuinely different origins, so a filtered `<iframe>` in the attack page is
cross-origin under any reading of the same-origin policy.

  attacker  http://localhost:8800/     -- serves the attack page
  victim    http://127.0.0.1:8801/     -- serves the target image, nothing else

The two differ in BOTH host string and port. `localhost` and `127.0.0.1` are
distinct origins even on the same interface, so no reviewer has to take the port
difference on faith.

The victim origin serves exactly two things:

  /frame.html?img=NAME   a page containing one <img> and no script at all
  /imgs/NAME             the image bytes

`frame.html` is deliberately passive. A `postMessage` "I am ready" handshake
would make the victim cooperate with the attacker, which is not the threat model
the paper claims; drivers gate on the iframe's own `load` event instead, which
fires cross-origin without granting any access to the content.

Responses carry `Cross-Origin-Resource-Policy: same-origin` and no CORS headers,
so the target is not merely on another origin, it is actively non-readable.

Usage:
    from origins import serve
    with serve(attacker_dir='./cup_svg_output', victim_dir='./val_svg_batch') as o:
        page.goto(o.attacker + 'cup_css_probe.html')
        ...
        o.frame_url('img_0000_cup.png')   # -> http://127.0.0.1:8801/frame.html?img=...
"""
import contextlib
import functools
import http.server
import re
import socketserver
import threading
import urllib.parse
from pathlib import Path

ATTACKER_HOST, ATTACKER_PORT = 'localhost', 8800
VICTIM_HOST, VICTIM_PORT = '127.0.0.1', 8801

# The victim page. No <script>: the frame never talks to its embedder.
FRAME_HTML = """<!DOCTYPE html>
<html><head><meta charset="UTF-8"><style>
html,body{{margin:0;padding:0;width:100%;height:100%;background:#000;overflow:hidden}}
img{{display:block;width:100%;height:100%;object-fit:fill;image-rendering:pixelated}}
</style></head><body><img src="/imgs/{img}"></body></html>
"""

_SAFE_NAME = re.compile(r'^[A-Za-z0-9._-]+$')


class _Quiet(http.server.SimpleHTTPRequestHandler):
    """Shared base: no request logging, no keep-alive surprises."""

    def log_message(self, fmt, *args):        # noqa: A003 - stdlib signature
        pass


class _VictimHandler(_Quiet):
    """Serves only /frame.html and /imgs/<name>, both non-readable cross-origin."""

    def end_headers(self):
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        super().end_headers()

    def do_GET(self):
        parts = urllib.parse.urlsplit(self.path)
        if parts.path == '/frame.html':
            name = urllib.parse.parse_qs(parts.query).get('img', [''])[0]
            if not _SAFE_NAME.match(name):
                self.send_error(400, 'bad img')
                return
            body = FRAME_HTML.format(img=urllib.parse.quote(name)).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parts.path.startswith('/imgs/'):
            # hand the rest to SimpleHTTPRequestHandler, rooted at the image dir
            self.path = parts.path[len('/imgs'):]
            super().do_GET()
            return
        self.send_error(404)


class Origins:
    """Handles for a running attacker/victim pair."""

    def __init__(self, attacker_srv, victim_srv):
        self._srvs = (attacker_srv, victim_srv)
        self.attacker = f'http://{ATTACKER_HOST}:{attacker_srv.server_address[1]}/'
        self.victim = f'http://{VICTIM_HOST}:{victim_srv.server_address[1]}/'

    def frame_url(self, image_name):
        """The victim-origin URL an attack page should point its iframe at."""
        return f'{self.victim}frame.html?img={urllib.parse.quote(image_name)}'

    def shutdown(self):
        for s in self._srvs:
            s.shutdown()
            s.server_close()


class _Threaded(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    # NOT allow_reuse_address. On Windows, SO_REUSEADDR lets a new socket bind
    # to a port another socket is ACTIVELY LISTENING on, and which of the two
    # gets a given connection is then indeterminate -- a leftover server from
    # an interrupted run can silently "win" some requests and serve a stale
    # page from a different work dir. That is a page-contract failure that
    # looks like a driver bug (xo_proof finds no iframe.ti, window.__show is
    # undefined) while the generated HTML on disk is fine. Fail loud on bind
    # instead: see `_spawn`.


def _spawn(handler_cls, directory, host, port):
    handler = functools.partial(handler_cls, directory=str(Path(directory).resolve()))
    try:
        srv = _Threaded((host, port), handler)
    except OSError as e:
        raise SystemExit(
            f'port {port} on {host} is already in use ({e}) -- a previous run is still '
            f'alive. Check `netstat -ano | findstr ":{port}"` and kill it before retrying; '
            f'do not re-run with a port override to paper over it.') from e
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@contextlib.contextmanager
def serve(attacker_dir, victim_dir,
          attacker_port=ATTACKER_PORT, victim_port=VICTIM_PORT):
    """Run both origins for the duration of the block.

    `attacker_dir` holds the generated attack pages; `victim_dir` holds the
    target images, exposed only under /imgs/.
    """
    a = _spawn(_Quiet, attacker_dir, ATTACKER_HOST, attacker_port)
    v = _spawn(_VictimHandler, victim_dir, VICTIM_HOST, victim_port)
    o = Origins(a, v)
    try:
        yield o
    finally:
        o.shutdown()


if __name__ == '__main__':
    import argparse
    import time

    ap = argparse.ArgumentParser(description='run the two origins until Ctrl-C')
    ap.add_argument('--attacker-dir', default='.')
    ap.add_argument('--victim-dir', required=True)
    args = ap.parse_args()

    with serve(args.attacker_dir, args.victim_dir) as o:
        print(f'attacker {o.attacker}\nvictim   {o.victim}')
        print(f'example  {o.frame_url("img_0000_cup.png")}')
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
