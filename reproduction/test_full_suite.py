"""All 269 REAL source records through CPU wiring with EXPLICIT fake Q/Joern/D.

This is an orchestration test, never evidence of model accuracy or real CPG execution.
All generated fixtures stay in TemporaryDirectory.
"""
import contextlib
import csv
import io
import json
import runpy
from pathlib import Path
import re
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

build_full = runpy.run_path(str(Path(__file__).resolve().parents[1] / "kaggle/build_full_pipeline.py"))["main"]
from reproduction.bundle_io import unpack_bundle
from reproduction import pipeline
from reproduction import suite


class FullSuiteCoverageTests(unittest.TestCase):
    def test_one_invocation_visits_all_four_sets_and_all_269_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ready, code, run = root / 'ready', root / 'code', root / 'run'
            with contextlib.redirect_stdout(io.StringIO()):
                build_full(['--output-dir', str(ready)])
            unpack_bundle(ready, code)
            joern = root / 'fixture-joern'
            joern.touch()
            calls = {'q': {}, 'd': {}, 'joern': 0}

            class FakeQ:
                def __init__(self, args):
                    self.name = args.run_dir.name

                def generate(self, code):
                    calls['q'][self.name] = calls['q'].get(self.name, 0) + 1
                    return json.dumps({'queries': ['sink.reachableByFlows(source).l']}), {'fixture': True}

            class FakeD:
                def __init__(self, args):
                    self.name, self.threshold = args.run_dir.name, args.threshold

                def predict(self, code):
                    calls['d'][self.name] = calls['d'].get(self.name, 0) + 1
                    return {'fixture': True, 'status': 'ok', 'probability_vulnerable': 0.75,
                            'predicted_label': int(0.75 >= self.threshold)}

            def fake_joern(command, cwd, log_path, timeout):
                calls['joern'] += 1
                script = Path(command[-1]).read_text(encoding='utf-8')
                source = Path(json.loads(re.search(r'inputPath = (".*?"),', script).group(1)))
                text = next(source.glob('*')).read_text(encoding='utf-8')
                line = next(i for i, value in enumerate(text.splitlines(), 1) if value.strip())
                output = Path(json.loads(re.search(r'Paths.get\((".*?")\)', script).group(1)))
                node = {'id': 1, 'line_number': line, 'code': text.splitlines()[line - 1]}
                pipeline.write_json(output, [{'path_index': 0, 'path': [node], 'interacters': [node], 'slice_nodes': [node]}])
                Path(log_path).write_text('EXPLICIT CPU FIXTURE: no Joern JVM executed', encoding='utf-8')

            original_run = subprocess.run

            def child(command, **kwargs):
                if 'reproduction.pipeline' not in command:
                    return original_run(command, **kwargs)
                index = command.index('reproduction.pipeline')
                returncode = pipeline.main(command[index + 1:])
                if kwargs.get('check') and returncode:
                    raise subprocess.CalledProcessError(returncode, command)
                return subprocess.CompletedProcess(command, returncode, stdout='', stderr='')

            models = types.SimpleNamespace(QueryModel=FakeQ, DetectionModel=FakeD)
            with patch.dict('sys.modules', {'reproduction.runtime_models': models}), \
                 patch.object(pipeline, 'run_joern', fake_joern), \
                 patch.object(pipeline.subprocess, 'run', child), \
                 patch.object(pipeline, 'resource_snapshot', return_value={'fixture': True}), \
                 patch('reproduction.artifact_io.os.fsync'), \
                 contextlib.redirect_stdout(io.StringIO()):
                # Durability/failure behavior is covered in test_artifact_io; this checks wiring.
                status = suite.main(['--code-dir', str(code), '--run-dir', str(run), '--joern', str(joern),
                                     '--checkpoint-dir', str(root / 'checkpoints')])
            expected = {'sven': 41, 'reposvul': 120, 'formai': 96, 'primevul': 12}
            errors = [{"path": p.relative_to(run).as_posix(), "error": pipeline.read_json(p).get("error")}
                      for p in run.rglob("*_error.json")] if status else []
            self.assertEqual(status, 0, json.dumps(errors[:8], indent=2))
            self.assertEqual(calls['q'], expected)
            self.assertEqual(calls['d'], expected)
            self.assertEqual(calls['joern'], 269)
            metrics = pipeline.read_json(run / 'suite_metrics.json')
            self.assertEqual(metrics['prepared_test_records'], 837)
            self.assertEqual(metrics['attempted_source_samples'], 269)
            self.assertEqual(metrics['classified_source_samples'], 269)
            self.assertTrue(metrics['full_pipeline_completed'])
            self.assertTrue(metrics['processing_completed'])
            self.assertEqual(metrics['unclassified_source_samples'], 0)
            with (run / 'all_predictions.csv').open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 269)
            self.assertEqual(len({(r['dataset'], r['sample_id']) for r in rows}), 269)
            with (run / 'unclassified_sources.csv').open(encoding='utf-8', newline='') as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])


if __name__ == '__main__':
    unittest.main()
