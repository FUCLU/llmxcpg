"""Verify the handoff works from a fresh directory without the development repo."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = runpy.run_path(str(ROOT / "kaggle/build_github_release.py"))


class GitHubHandoffTests(unittest.TestCase):
    def test_clean_clone_can_prepare_all_test_sources_and_import_its_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            handoff = root / "handoff"
            package = root / "upload.zip"
            with contextlib.redirect_stdout(io.StringIO()):
                files = BUILD["build"](handoff, package)
            self.assertEqual(len(files), 12)
            with zipfile.ZipFile(package) as archive:
                self.assertEqual(set(archive.namelist()), set(files))
                self.assertIsNone(archive.testzip())
                clone = root / "friend clone with spaces"
                archive.extractall(clone)
            self.assertFalse((clone / "results").exists())
            self.assertFalse((clone / ".venv").exists())
            for relative in files:
                if not relative.endswith(".zip"):
                    raw = (clone / relative).read_bytes()
                    for local_value in (b"D:\\llmxcpg", b"tuankiet", b"tkayyy/the-last"):
                        self.assertNotIn(local_value, raw, relative)
            # -E ignores the developer's PYTHONPATH, -S disables installed packages.
            # Only the files copied into this fresh clone can supply the local helper imports.
            help_result = subprocess.run([sys.executable, "-E", "-S", "-X", "utf8", "cli.py", "pull", "--help"],
                                         cwd=clone, capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(help_result.returncode, 0, help_result.stdout + help_result.stderr)
            self.assertIn("--kernel", help_result.stdout)

            # Emulate Kaggle from a second directory. No dependency on clone/reproduction,
            # the development checkout, original-source cache, network, GPU, or credentials.
            probe = root / "kaggle environment"
            probe.mkdir()
            script = probe / "prepare.py"
            script.write_text(
                "from pathlib import Path\n"
                + f"ready = Path({str(clone / 'kaggle/READY_TO_UPLOAD')!r})\n"
                + f"work = Path({str(probe)!r})\n"
                + '''import json
import subprocess

notebook = json.loads((ready / 'llmxcpg_full_pipeline.ipynb').read_text(encoding='utf-8'))
cells = {c['metadata']['tags'][0]: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
namespace = {}
exec(cells['config'], namespace)
namespace.update(CODE_DIR=work/'runtime', INPUT_ROOT=ready, WORK_ROOT=work/'working')
exec(cells['bundle'], namespace)
subprocess.run([*namespace['pipeline_command'], '--stage', 'export'], cwd=namespace['CODE_DIR'], check=True)
run = namespace['RUN_DIR']
metrics = json.loads((run/'suite_metrics.json').read_text(encoding='utf-8'))
assert metrics['planned_source_samples'] == 269, metrics
assert metrics['prepared_test_records'] == 837, metrics
assert metrics['successful_labeled_sources'] == 0, metrics
assert metrics['status_counts'] == {'not_attempted': 269}, metrics
(work/'export_path.txt').write_text(str(run)+'_export.zip', encoding='utf-8')
print('ISOLATED_KAGGLE_PREFLIGHT_OK: 269 sources, 837 references, no model inference')
''', encoding="utf-8")
            prepared = subprocess.run([sys.executable, "-E", "-S", "-X", "utf8", str(script)], cwd=probe,
                                      capture_output=True, text=True, encoding="utf-8", timeout=180)
            self.assertEqual(prepared.returncode, 0, prepared.stdout + prepared.stderr)
            self.assertIn("ISOLATED_KAGGLE_PREFLIGHT_OK", prepared.stdout)
            export = (probe / "export_path.txt").read_text(encoding="utf-8")
            imported = subprocess.run([sys.executable, "-E", "-S", "-X", "utf8", "cli.py", "pull", "--from-zip", export],
                                     cwd=clone, capture_output=True, text=True, encoding="utf-8", timeout=60)
            self.assertEqual(imported.returncode, 0, imported.stdout + imported.stderr)
            self.assertIn("0/269", imported.stdout)
            self.assertIn("N/A", imported.stdout)
            self.assertIn("INCOMPLETE", imported.stdout)
            latest = json.loads((clone / "results/latest.json").read_text(encoding="utf-8"))
            self.assertIsNone(latest["kernel"])
            self.assertFalse((clone / "results/kaggle/connection.json").exists())
            restored = Path(latest["run_dir"])
            self.assertEqual(len(list(restored.glob("*/samples/source-*"))), 269)
            for name in ("sven", "reposvul", "formai", "primevul"):
                self.assertTrue((restored / name / "test_input_manifest.json").is_file())

    def test_extra_personal_files_are_not_silently_packaged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "results").mkdir()
            (root / "results/connection.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "extra files"):
                BUILD["build"](root, root.parent / "unused-upload.zip")


if __name__ == "__main__":
    unittest.main()
