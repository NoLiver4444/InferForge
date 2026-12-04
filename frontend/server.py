#!/usr/bin/env python3
"""Local same-origin frontend + narrow proxy for an existing InferForge C++ API.

Usage (from project root): python3 frontend/server.py
Browser: http://127.0.0.1:3000
C++ server must already listen on http://127.0.0.1:8080.
"""

import argparse
import http.client
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_BODY = 256 * 1024


class Handler(BaseHTTPRequestHandler):
    server_version = "InferForgeFrontend/1.0"

    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def error_json(self, status, msg):
        self.reply(status, json.dumps({"error": msg}, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in FILES:
            name, content_type = FILES[path]
            self.reply(200, (ROOT / name).read_bytes(), content_type)
        elif path in ("/health", "/models", "/metrics"):
            self.proxy("GET", path, None)
        else:
            self.error_json(404, "Unknown path")

    def do_POST(self):
        if urlsplit(self.path).path != "/predict":
            self.error_json(404, "Unknown path")
            return
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            self.error_json(411, "Content-Length required")
            return
        if length < 0 or length > MAX_BODY:
            self.error_json(413, "Request body too large")
            return
        if "application/json" not in self.headers.get("Content-Type", ""):
            self.error_json(415, "Content-Type must be application/json")
            return
        payload = self.rfile.read(length)
        if len(payload) != length:
            self.error_json(400, "Incomplete request body")
            return
        self.proxy("POST", "/predict", payload)

    def proxy(self, method, path, body):
        connection = http.client.HTTPConnection(
            self.server.cpp_host, self.server.cpp_port, timeout=12
        )
        try:
            headers = {"Content-Type": "application/json", "Connection": "close"}
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            data = response.read(MAX_BODY + 1)
            if len(data) > MAX_BODY:
                self.error_json(502, "C++ response exceeds size limit")
                return
            self.reply(
                response.status, data,
                response.getheader("Content-Type", "application/json; charset=utf-8")
            )
        except (OSError, TimeoutError, http.client.HTTPException) as exc:
            self.error_json(502, f"InferForge C++ server unreachable: {exc}")
        finally:
            connection.close()


def main():
    parser = argparse.ArgumentParser(description="InferForge local web frontend")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--cpp-host", default="127.0.0.1")
    parser.add_argument("--cpp-port", type=int, default=8080)
    args = parser.parse_args()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    httpd.cpp_host = args.cpp_host
    httpd.cpp_port = args.cpp_port
    print(f"InferForge UI: http://127.0.0.1:{args.port}")
    print(f"C++ API: http://{args.cpp_host}:{args.cpp_port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping frontend...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
