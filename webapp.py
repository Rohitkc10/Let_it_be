

from __future__ import annotations

import os
import re
import json
import glob
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler, ThreadingHTTPServer

from mtl import config as C
from mtl import predict as P

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
UPLOAD_DIR = os.path.join(C.OUT_DIR, "uploads")
PORT = 8000

_analysis_cache: dict[str, dict] = {}

_AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".ogg")
_MIME = {
    ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4", ".ogg": "audio/ogg",
}


def list_songs():
   
    songs = []
    for ext in _AUDIO_EXTS:
        for p in glob.glob(os.path.join(C.AUDIO_DIR, "**", f"*{ext}"), recursive=True):
            rel = os.path.relpath(p, C.ROOT)
            album = os.path.basename(os.path.dirname(p))
            title = os.path.splitext(os.path.basename(p))[0]
            songs.append({"path": rel, "album": album, "title": title,
                          "source": "library"})
    if os.path.isdir(UPLOAD_DIR):
        for p in sorted(glob.glob(os.path.join(UPLOAD_DIR, "*"))):
            if os.path.splitext(p)[1].lower() in _AUDIO_EXTS:
                rel = os.path.relpath(p, C.ROOT)
                songs.append({"path": rel, "album": "Uploads",
                              "title": os.path.splitext(os.path.basename(p))[0],
                              "source": "upload"})
    songs.sort(key=lambda s: (s["source"] != "library", s["album"], s["title"]))
    return songs


def _safe_resolve(rel_path: str):
    """Resolve a client-supplied relative path, refusing escapes outside ROOT."""
    abs_path = os.path.normpath(os.path.join(C.ROOT, rel_path))
    if not abs_path.startswith(C.ROOT + os.sep):
        return None
    if not os.path.isfile(abs_path):
        return None
    if os.path.splitext(abs_path)[1].lower() not in _AUDIO_EXTS:
        return None
    return abs_path


def analyze_cached(rel_path: str):
    abs_path = _safe_resolve(rel_path)
    if abs_path is None:
        return None
    key = abs_path + str(os.path.getmtime(abs_path))
    if key not in _analysis_cache:
        result = P.analyze(abs_path)
        result["audio_url"] = "/api/audio?path=" + urllib.parse.quote(rel_path)
        result["path"] = rel_path
        result["title"] = os.path.splitext(os.path.basename(abs_path))[0]
        _analysis_cache[key] = result
    return _analysis_cache[key]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    # ---- responses ----
    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream_audio(self, rel_path):
        abs_path = _safe_resolve(rel_path)
        if abs_path is None:
            self.send_error(404)
            return
        size = os.path.getsize(abs_path)
        ctype = _MIME.get(os.path.splitext(abs_path)[1].lower(), "audio/mpeg")
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            if m:
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
        length = end - start + 1
        status = 206 if rng else 200
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(abs_path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)

   
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._send_file(os.path.join(STATIC_DIR, "index.html"), "text/html")
        elif path == "/api/songs":
            self._json({"songs": list_songs(), "has_model": os.path.exists(C.CKPT_PATH)})
        elif path == "/api/analyze":
            rel = qs.get("path", [None])[0]
            if not rel:
                self._json({"error": "missing path"}, 400); return
            try:
                result = analyze_cached(rel)
            except FileNotFoundError as e:
                self._json({"error": str(e)}, 503); return
            except Exception as e:
                self._json({"error": f"analysis failed: {e}"}, 500); return
            if result is None:
                self._json({"error": "file not found"}, 404); return
            self._json(result)
        elif path == "/api/audio":
            rel = qs.get("path", [None])[0]
            if not rel:
                self.send_error(400); return
            self._stream_audio(rel)
        else:
            self.send_error(404)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        data = b""
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(65536, remaining))
            if not chunk:
                break
            data += chunk
            remaining -= len(chunk)
        return data

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/listen":
           
            sr = int(self.headers.get("X-Sample-Rate", "48000"))
            raw = self._read_body()
            if not raw:
                self._json({"error": "empty"}, 400); return
            try:
                import numpy as np
                from mtl import predict as P
                y = np.frombuffer(raw, dtype="<f4")
                self._json(P.predict_live(y, sr))
            except Exception as e:
                self._json({"error": f"listen failed: {e}"}, 500)
            return
        if parsed.path != "/api/upload":
            self.send_error(404); return
        fname = self.headers.get("X-Filename", "upload.wav")
        fname = os.path.basename(fname)  # strip any path
        if os.path.splitext(fname)[1].lower() not in _AUDIO_EXTS:
            self._json({"error": "unsupported file type"}, 400); return
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            self._json({"error": "empty body"}, 400); return
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        dest = os.path.join(UPLOAD_DIR, fname)
        with open(dest, "wb") as f:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        rel = os.path.relpath(dest, C.ROOT)
        try:
            result = analyze_cached(rel)
        except Exception as e:
            self._json({"error": f"analysis failed: {e}"}, 500); return
        self._json(result)


def main():
    if not os.path.exists(C.CKPT_PATH):
        print("WARNING: no trained checkpoint found at", C.CKPT_PATH)
        print("         Train first:  .venv/bin/python -m mtl.train")
    print(f"Serving multi-task chord UI at  http://localhost:{PORT}")
    print("Ctrl-C to stop.")
    ThreadingHTTPServer(("localhost", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
