import io
import json
import sqlite3
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from artifact_qa.check import review
from migration_lab.demo import downgrade, seed, snapshot, upgrade
from review_api.server import handler, initialize, insert, list_findings

ROOT = Path(__file__).resolve().parents[1]
FINDING = dict(
    severity="high", artifact="plan", evidence="missing rollback", recommendation="add rollback"
)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "test.sqlite")
        initialize(self.path)

    def test_persistence_and_validation(self):
        self.assertEqual(insert(self.path, FINDING)["id"], 1)
        self.assertEqual(list_findings(self.path)[0]["evidence"], "missing rollback")
        with self.assertRaises(ValueError):
            insert(self.path, {**FINDING, "severity": "unknown"})
        self.assertEqual(len(list_findings(self.path)), 1)

    def test_http_contract(self):
        token = "local-test-token-not-a-secret"
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(self.path, token))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1/findings"
        with self.assertRaises(HTTPError) as error:
            urlopen(url, timeout=3)
        self.assertEqual(error.exception.code, 401)
        headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
        with urlopen(
            Request(url, data=json.dumps(FINDING).encode(), headers=headers), timeout=3
        ) as response:
            self.assertEqual(response.status, 201)
        with urlopen(Request(url, headers=headers), timeout=3) as response:
            self.assertEqual(len(json.load(response)["items"]), 1)
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(url, data=b"{}", headers=headers), timeout=3)
        self.assertEqual(error.exception.code, 400)


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        seed(self.db)
        self.before = snapshot(self.db)

    def test_failed_upgrade_is_atomic(self):
        with self.assertRaises(RuntimeError):
            upgrade(self.db, inject_failure=True)
        self.assertEqual(snapshot(self.db), self.before)
        self.assertEqual(
            [r[1] for r in self.db.execute("PRAGMA table_info(customers)")], ["id", "name"]
        )

    def test_round_trip(self):
        upgrade(self.db)
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM customers WHERE display_name=name").fetchone()[0],
            2,
        )
        downgrade(self.db)
        self.assertEqual(snapshot(self.db), self.before)

    def test_unsafe_rollback_refused(self):
        upgrade(self.db)
        with self.db:
            self.db.execute("UPDATE customers SET display_name='changed' WHERE id=1")
        with self.assertRaises(RuntimeError):
            downgrade(self.db)
        self.assertEqual(
            self.db.execute("SELECT display_name FROM customers WHERE id=1").fetchone()[0],
            "changed",
        )


class ArtifactTests(unittest.TestCase):
    def test_flawed_and_corrected(self):
        with (ROOT / "artifact_qa/flawed.csv").open() as file:
            self.assertEqual(
                {f["rule"] for f in review(file)},
                {"request_total", "storage_units", "under_capacity"},
            )
        with (ROOT / "artifact_qa/capacity.csv").open() as file:
            self.assertEqual(review(file), [])

    def test_malformed(self):
        with self.assertRaises(ValueError):
            review(io.StringIO("wrong,header\n1,2\n"))


if __name__ == "__main__":
    unittest.main()
