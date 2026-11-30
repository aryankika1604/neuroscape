"""Serve the NeuroScape site as a plain static site (no model), for local viewing.

    python3 tools/serve.py            then open http://127.0.0.1:8000

Use this instead of `python3 -m http.server` for two reasons:
  * it always serves the project folder, whichever folder you start it from;
  * it tells the browser to check for newer files on every load. A plain http.server sends
    no caching rule, so a browser may keep using old JavaScript for hours after the files
    changed, and the page then runs a mix of old and new code.

Only the standard library is used. To also run the language model, start
pipeline/llm_server.py instead (not as well: one server per port).

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
import argparse
import functools
import http.server
import pathlib
import socket

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")       # always revalidate; unchanged files still answer 304
        super().end_headers()

    def log_message(self, fmt, *args):                       # only report problems
        if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
            super().log_message(fmt, *args)


def port_in_use(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.3)
                if s.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            pass
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if port_in_use(args.port):
        raise SystemExit(f"Port {args.port} is already in use (another server is running). Stop it first, or pass --port.")
    handler = functools.partial(Handler, directory=str(ROOT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"NeuroScape (recorded examples only): http://127.0.0.1:{args.port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
