"""Local engineering findings API (standard library only)."""

import hmac
import json
import os
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BODY = 16384
SEVERITIES = {"critical", "high", "medium", "low"}


def connect(path):
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    return db


def initialize(path):
    with closing(connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS findings (
            id INTEGER PRIMARY KEY, severity TEXT NOT NULL,
            artifact TEXT NOT NULL, evidence TEXT NOT NULL,
            recommendation TEXT NOT NULL)""")


def validate(payload):
    fields = {"severity", "artifact", "evidence", "recommendation"}
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError("Exactly severity, artifact, evidence and recommendation are required")
    for value in payload.values():
        if not isinstance(value, str) or not value.strip() or len(value) > 2000:
            raise ValueError("Each field must be a nonempty string of at most 2000 characters")
    if payload["severity"] not in SEVERITIES:
        raise ValueError("Invalid severity")
    return tuple(payload[k].strip() for k in ("severity", "artifact", "evidence", "recommendation"))


def insert(path, payload):
    values = validate(payload)
    with closing(connect(path)) as db, db:
        cursor = db.execute(
            "INSERT INTO findings(severity,artifact,evidence,recommendation) VALUES (?,?,?,?)",
            values,
        )
        return dict(db.execute("SELECT * FROM findings WHERE id=?", (cursor.lastrowid,)).fetchone())


def list_findings(path):
    with closing(connect(path)) as db:
        return [dict(r) for r in db.execute("SELECT * FROM findings ORDER BY id DESC LIMIT 100")]


def handler(path, token):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            supplied = self.headers.get("Authorization", "").encode("utf-8")
            if not hmac.compare_digest(supplied, ("Bearer " + token).encode("utf-8")):
                self.reply(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/health":
                self.reply(200, {"status": "alive"})
            elif self.authorized():
                if route != "/v1/findings":
                    self.reply(404, {"error": "not found"})
                    return
                try:
                    self.reply(200, {"items": list_findings(path)})
                except sqlite3.Error:
                    self.reply(503, {"error": "database unavailable"})

        def do_POST(self):
            if not self.authorized():
                return
            if urlsplit(self.path).path != "/v1/findings":
                self.reply(404, {"error": "not found"})
                return
            if self.headers.get_content_type() != "application/json":
                self.reply(415, {"error": "expected application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.reply(400, {"error": "invalid content length"})
                return
            if length < 1 or length > MAX_BODY:
                self.reply(413, {"error": "body size outside allowed range"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
                self.reply(201, insert(path, payload))
            except (ValueError, UnicodeError):
                self.reply(400, {"error": "invalid finding"})
            except sqlite3.Error:
                self.reply(503, {"error": "database unavailable"})

        def setup(self):
            super().setup()
            self.connection.settimeout(5)

    return Handler


def main():
    token = os.environ.get("REVIEW_API_TOKEN", "")
    if len(token) < 24:
        raise SystemExit("Set REVIEW_API_TOKEN to a random secret of at least 24 characters")
    path = os.environ.get("REVIEW_DB", "review-lab.sqlite")
    initialize(path)
    with ThreadingHTTPServer(("127.0.0.1", 8080), handler(path, token)) as server:
        print("Listening on http://127.0.0.1:8080")
        server.serve_forever()


if __name__ == "__main__":
    main()
