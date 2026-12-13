#!/usr/bin/env python3
"""Local static site preview server (read-only static files bound strictly to 127.0.0.1)."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
EXTRA_MIME = {'.wasm': 'application/wasm', '.mjs': 'text/javascript', '.js': 'text/javascript', '.xml': 'text/xml',
              '.onnx': 'application/octet-stream', '.mesh': 'application/octet-stream', '.gz': 'application/octet-stream'}

class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **EXTRA_MIME}
    def send_head(self):
        path = '/index.html' if (p := urlsplit(self.path).path) == '/' else p
        base = Path(self.directory).resolve(); target = (base / path.lstrip('/')).resolve()
        if base not in target.parents or not target.is_file(): self.send_error(404); return None
        self.path = path; return super().send_head()
    def end_headers(self):
        for k, v in (('X-Robots-Tag', 'noindex, nofollow'), ('X-Content-Type-Options', 'nosniff'), ('Cache-Control', 'no-cache')): self.send_header(k, v)
        super().end_headers()

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8780); ap.add_argument('--directory', type=Path, default=ROOT / 'outputs/site_v2')
    args = ap.parse_args()
    if not (args.directory / 'data/site.js').is_file(): ap.error(f'{args.directory} has no built site; run web/build.py first')
    with ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=str(args.directory.resolve()))) as srv: srv.serve_forever()
