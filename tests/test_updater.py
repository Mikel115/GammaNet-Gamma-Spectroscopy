"""New versions. Nothing here uses the network. Run with: python -m unittest discover tests"""
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

import common as C  # noqa: E402
from gammanet import updater as U  # noqa: E402


def zipped(names):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name in names:
            archive.writestr(name, "new")
    return data.getvalue()


def answer(tag, **asset):
    name = f"GammaNet-{tag}-windows-x64.zip"
    asset = {"name": name, "browser_download_url": f"{U.FILES_URL}{tag}/{name}", "digest": "sha256:" + "a" * 64,
             "size": 5, **asset}
    return json.dumps({"tag_name": tag, "assets": [asset]}).encode()


def replies(data):
    return mock.patch.object(U, "_open", side_effect=lambda *_: io.BytesIO(data))


class Versions(unittest.TestCase):
    def test_order(self):
        ordered = ["0.2.0-beta", "0.2.1-beta", "v0.3.0-beta", "0.3.0-beta.2", "0.3.0-beta.10", "0.3.0", "0.10.0", "1.0.0-rc1"]
        keys = [U.version_key(v) for v in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(U.version_key("v0.3.0"), U.version_key("0.3.0"))
        self.assertIsNone(U.version_key("nightly"))

    def test_only_newer_ones(self):
        with replies(answer("v0.3.0-beta")):
            release = U.newer_release("0.2.1-beta")
            self.assertEqual((release.version, release.sha256, release.size), ("0.3.0-beta", "a" * 64, 5))
            self.assertIsNone(U.newer_release("0.3.0-beta"))
            self.assertIsNone(U.newer_release("0.3.0"))

    def test_a_file_without_hash_or_from_elsewhere_is_not_downloaded(self):
        for asset in ({"digest": None}, {"digest": "md5:1"}, {"browser_download_url": "https://example.com/a.zip"},
                      {"name": "other.zip"}):
            with replies(answer("v9.0.0", **asset)):
                self.assertEqual(U.newer_release("0.2.1-beta").url, "")

    def test_unexpected_answers(self):
        for data in (b"[]", b"{}", b"not json", answer("nightly")):
            with replies(data), self.assertRaises(ValueError):
                U.newer_release("0.2.1-beta")


class Installing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        for name in (U.EXE, "_internal/lib.dll", "_internal/gone.dll", "my notes.txt"):
            self.write(name, "old")

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    def files(self):
        found = {}
        for folder, _, names in os.walk(self.dir):
            for name in names:
                path = os.path.join(folder, name)
                with open(path) as f:
                    found[os.path.relpath(path, self.dir).replace("\\", "/")] = f.read()
        return found

    def download(self, data, sha256=None, **kwargs):
        release = U.Release("9.0.0", "url", sha256 or hashlib.sha256(data).hexdigest(), len(data))
        with replies(data):
            return U.download(release, self.dir, **kwargs)

    GOOD = zipped([f"GammaNet/{U.EXE}", "GammaNet/_internal/lib.dll", "GammaNet/licenses/a.txt"])

    def test_replaces_the_program_and_nothing_else(self):
        exe = self.download(self.GOOD)
        U.replace_program(os.path.dirname(exe), self.dir)
        U.clean_up(self.dir)
        self.assertEqual(self.files(), {U.EXE: "new", "_internal/lib.dll": "new", "licenses/a.txt": "new",
                                        "my notes.txt": "old"})

    def test_a_failure_leaves_the_old_version(self):
        before = self.files()
        exe = self.download(self.GOOD)
        copy = U.shutil.copytree

        def full_disk(source, target):
            copy(source, target)
            raise OSError("disk full")
        with mock.patch.object(U.shutil, "copytree", side_effect=full_disk), self.assertRaises(OSError):
            U.replace_program(os.path.dirname(exe), self.dir)
        U.clean_up(self.dir)
        self.assertEqual(self.files(), before)

    @unittest.skipUnless(sys.platform == "win32", "only Windows locks open files")
    def test_a_file_in_use_leaves_the_old_version(self):
        before = self.files()
        exe = self.download(self.GOOD)
        with open(os.path.join(self.dir, "_internal", "lib.dll")), self.assertRaises(PermissionError):
            U.replace_program(os.path.dirname(exe), self.dir, tries=1)
        U.clean_up(self.dir)
        self.assertEqual(self.files(), before)

    def test_bad_downloads_leave_nothing(self):
        before = self.files()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.download(self.GOOD, sha256="0" * 64)
        for names in (["GammaNet/other.txt"], ["../evil.txt"], ["evil.txt"]):
            with self.assertRaises(ValueError):
                self.download(zipped(names))
        with self.assertRaises(U.Cancelled):
            self.download(self.GOOD, cancelled=lambda: True)
        self.assertEqual(self.files(), before)

    def test_clean_up_respects_a_download_in_progress(self):
        exe = self.download(self.GOOD)
        U.clean_up(self.dir)
        self.assertTrue(os.path.isfile(exe))

    def test_not_from_the_code(self):
        self.assertIsNone(U.program_dir())
        self.assertEqual(U.finish_install(["1", "en"]), 2)


class Strip(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(folder.name, "settings.json")),
                      mock.patch.object(C.app, "QMessageBox"),
                      mock.patch.object(U, "program_dir", return_value=folder.name)):
            patch.start()
            self.addCleanup(patch.stop)
        self.app = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)

    def wait(self, thread):
        thread.wait()
        self.app.processEvents()

    def test_from_the_notice_to_the_restart(self):
        w = self.window
        self.assertTrue(w.update_strip.isHidden())
        with replies(answer("v9.0.0", size=5_000_000)):
            w.check_updates()
            self.wait(w._update_check)
        self.assertFalse(w.update_strip.isHidden())
        self.assertIn("9.0.0", w.lbl_update.text())
        self.assertEqual(w.btn_update.text(), "Update (5 MB)")
        with mock.patch.object(U, "download", side_effect=ValueError("no")):
            w.btn_update.click()
            self.wait(w._update_download)
        self.assertEqual(w._update_state, "available")
        with mock.patch.object(U, "download", return_value="new.exe"):
            w.btn_update.click()
            self.wait(w._update_download)
        self.assertEqual(w.btn_update.text(), "Restart and update")
        with mock.patch.object(U, "start_install") as start:
            w.btn_update.click()
        start.assert_called_once_with("new.exe", "en")

    def test_without_the_file_it_opens_the_page(self):
        w = self.window
        with replies(answer("v9.0.0", digest=None)):
            w.check_updates()
            self.wait(w._update_check)
        with mock.patch.object(C.app, "open_page") as page:
            w.btn_update.click()
        page.assert_called_once_with(U.PAGE_URL, w)

    def test_without_network_only_a_manual_check_speaks(self):
        w = self.window
        for manual in (False, True):
            with mock.patch.object(U, "_open", side_effect=OSError("offline")):
                w.check_updates(manual=manual)
                self.wait(w._update_check)
            self.assertTrue(w.update_strip.isHidden())
            self.assertEqual(C.app.QMessageBox.warning.called, manual)


if __name__ == "__main__":
    unittest.main()
