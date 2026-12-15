from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from model_caliper.api import create_app


class WebEntryTests(TestCase):
    def test_entry_follows_current_build_without_caching_old_forms(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            web = root / "dist"
            (web / "assets").mkdir(parents=True)
            entry = web / "index.html"
            entry.write_text("old", encoding="utf-8")
            (web / "assets/app-123.js").write_text("app", encoding="utf-8")
            with patch.dict("os.environ", MODELCALIPER_WEB_DIR=str(web)):
                app = create_app(root / "test.sqlite3")
            with TestClient(app) as client:
                old = client.get("/")
                self.assertEqual(old.text, "old")
                entry.write_text("new", encoding="utf-8")
                for url in ("/", "/index.html", "/?v=2"):
                    with self.subTest(url=url):
                        response = client.get(url, headers={"If-None-Match": old.headers["etag"]})
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.text, "new")
                        self.assertEqual(response.headers["cache-control"], "no-store")
                        head = client.head(url)
                        self.assertEqual(head.headers["cache-control"], "no-store")
                        self.assertEqual(head.content, b"")
                asset = client.get("/assets/app-123.js")
                self.assertEqual(asset.text, "app")
                self.assertNotIn("no-store", asset.headers.get("cache-control", ""))
