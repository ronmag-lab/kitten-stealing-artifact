import argparse
import functools
import http.server
import socketserver
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    handler = functools.partial(Handler, directory=str(ROOT))
    base = f"http://127.0.0.1:{args.port}"
    print(f"artifact      {base}/")
    print(f"same-origin   {base}/demos/same-origin/")
    print(f"cross-origin  {base}/demos/cross-origin/")
    print(f"end-to-end    {base}/demos/e2e/")
    print("Ctrl+C to stop.")
    with Server(("127.0.0.1", args.port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
