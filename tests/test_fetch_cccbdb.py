# This file is part of gxtb-rs.
"""Offline regression tests for the resumable CCCBDB fetcher."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "fetch_cccbdb", Path(__file__).resolve().parents[1] / "tools/scripts/fetch_cccbdb.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class CorpusRootTests(unittest.TestCase):
    def test_root_resumes_existing_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            leaf = root / "raw" / "cccbdb"
            leaf.mkdir(parents=True)
            (leaf / "manifest.json").write_text('{"pages": {}}')
            self.assertEqual(fetch.corpus_page_root(root), leaf.resolve())
            self.assertTrue((fetch.corpus_page_root(root) / "manifest.json").is_file())

    def test_leaf_is_rejected_before_nested_directories_or_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf = Path(tmp) / "raw" / "cccbdb"
            leaf.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "corpus root"):
                fetch.corpus_page_root(leaf)
            self.assertFalse((leaf / "raw").exists())


if __name__ == "__main__":
    unittest.main()
