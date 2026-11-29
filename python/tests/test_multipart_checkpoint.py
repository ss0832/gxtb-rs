# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Integrity checks of the multipart checkpoint assembler, without native dependencies."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("assemble_nn_model", ROOT / "tools/scripts/assemble_nn_model.py")
ASSEMBLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ASSEMBLER)


class MultipartAssemblerTests(unittest.TestCase):
    def test_corruption_and_path_escape_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b"GXNN-test-data"
            (root / "part").write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            manifest = {"format": "GXNN-concatenated-parts-v1", "bytes": len(data), "sha256": digest, "parts": [{"file": "part", "bytes": len(data), "sha256": digest}]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            ASSEMBLER.verify_parts(path)
            (root / "part").write_bytes(b"GXNN-test-datb")
            with self.assertRaisesRegex(ValueError, "integrity failure"):
                ASSEMBLER.verify_parts(path)
            manifest["parts"][0]["file"] = "../part"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "plain filenames"):
                ASSEMBLER.verify_parts(path)


if __name__ == "__main__":
    unittest.main()
