"""Offline wiring tests using explicit fake adapters, not evidence of a real model/Joern run."""
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

from reproduction import pipeline as p
from reproduction.prepare_test_sources import prepare


class PipelineTests(unittest.TestCase):
    def test_query_formats_and_invalid_output(self):
        query = 'sink.reachableByFlows(source).l'
        for text in (json.dumps({"queries": [query]}),
                     'Explanation\n```json\n' + json.dumps({"queries": [query]}) + '\n```',
                     "```json\n{'queries': ['sink.reachableByFlows(source).l']}\n```"):
            self.assertEqual(p.parse_queries(text), [query])
        self.assertEqual(p.parse_queries(json.dumps({"queries": ['val flows = ' + query, 'flows']}))[-1], 'flows')
        queries = [query, 'val url = "https://example.test/a//b"']
        commented = json.dumps({"queries": queries}).replace('"queries": [', '"queries": [// explanation\n')
        self.assertEqual(p.parse_queries(commented), queries)
        self.assertEqual(p.parse_queries(repr({"queries": queries})), queries)
        for text in ('{"queries": []}', '{"queries": ["cpg.method.l"]}', 'not a query',
                     "{'queries': __import__('os').getcwd()}"):
            with self.assertRaises(ValueError):
                p.parse_queries(text)

    def test_backward_lines_are_used(self):
        code = 'void f(char *src) {\n  const int limit = 8;\n  char buf[8];\n  copy(buf, src, limit);\n}\n'
        # Line 2 is not on the original path; Joern's backward result adds it.
        analysis = {"path": [{"line_number": 4}], "slice_nodes": [{"line_number": 4}, {"line_number": 2}]}
        result, selected = p.construct_slice(code, analysis)
        self.assertIn('const int limit = 8;', result)
        self.assertIn(2, selected)
        self.assertIn('copy(buf, src, limit);', result)

    def test_scala_contains_paper_steps_and_direct_json_output(self):
        script = p.joern_script('/tmp/source', ['val s = cpg.identifier.l', 'val flows = sink.reachableByFlows(s).l'], '/tmp/result.json')
        self.assertIn('cpg.identifier.filter', script)
        self.assertIn('reachableByFlows(cpg.all.collect { case node: CfgNode => node })', script)
        self.assertIn('Files.writeString', script)
        self.assertNotIn('{ val flows =', script)
        with self.assertRaises(ValueError):
            p.joern_script('/tmp/source', ['sink.reachableByFlows(source).p'], '/tmp/result.json')

    def test_source_validation_and_reference_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'input.json'
            p.write_json(source, [{"input": "prepared slice", "output": "No"}])
            with self.assertRaises(ValueError):
                p.load_sources(source)
            archive = root / 'source.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('original/example.c', 'int main(void) { return 0; }')
            reference = [{"file_name": "example.c", "output": "BENIGN"}] * 2
            output = prepare(reference, archive)
            self.assertEqual(len(output), 1)
            self.assertEqual(output[0]['reference_row_indices'], [0, 1])
            with self.assertRaises(ValueError):
                prepare([{"file_name": "missing.c", "output": "No"}], archive)
            with self.assertRaises(ValueError):
                prepare([reference[0], {"file_name": "example.c", "output": "Yes"}], archive)

    def run_fixture(self, kinds, q_worker_fails=False):
        # Explicit fake Q, Joern and D; output stays in TemporaryDirectory only.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        input_path, run = root / 'raw.json', root / 'run'
        records = [{"file_name": f'{kind}.c', "label": int(kind == 'bad'),
                    "code": f'void {kind}(char *src) {{\n  const int limit = 8;\n  char buf[8];\n  copy(buf, src, limit);\n}}\n'} for kind in kinds]
        p.write_json(input_path, records)
        executable = root / 'joern'
        executable.touch()
        argv = ['--input', str(input_path), '--run-dir', str(run), '--threshold', '0.594', '--joern', str(executable)]
        calls = {key: 0 for key in ('q_load', 'q', 'joern', 'd_load', 'd')}
        validation_failures = set()

        class FakeQ:
            def __init__(self, args):
                calls['q_load'] += 1

            def generate(self, code, feedback=None, previous_response=None):
                calls['q'] += 1
                if q_worker_fails and 'workerstop(' in code:
                    raise KeyboardInterrupt('fixture terminated Q worker')
                if 'queryrepair(' in code and feedback:
                    self_test.assertIn('compiler diagnostic', feedback)
                    self_test.assertIsNotNone(previous_response)
                self_code = 'invalid response' if 'queryerror(' in code else json.dumps({'queries': ['sink.reachableByFlows(source).l']})
                return self_code, {'fixture': True}

        class FakeD:
            def __init__(self, args):
                calls['d_load'] += 1

            def predict(self, code):
                calls['d'] += 1
                if 'detecterror(' in code:
                    raise RuntimeError('fixture detector failure')
                probability = 0.8 if 'bad(' in code else 0.2
                return {'status': 'ok', 'probability_vulnerable': probability, 'predicted_label': int(probability >= 0.594)}

        def fake_joern(command, cwd, log_path, timeout):
            calls['joern'] += 1
            script = Path(command[-1]).read_text(encoding='utf-8')
            source = Path(json.loads(re.search(r'inputPath = (".*?"),', script).group(1)))
            code = next(source.glob('*')).read_text(encoding='utf-8')
            if 'joernerror(' in code:
                raise TimeoutError('fixture Joern timeout')
            if 'queryrepair(' in code and code not in validation_failures:
                validation_failures.add(code)
                Path(log_path).write_text('compiler diagnostic: invalid source traversal', encoding='utf-8')
                raise RuntimeError('fixture compiler error')
            output = json.loads(re.search(r'Paths.get\((".*?")\)', script).group(1))
            paths = [] if 'nopath(' in code else [{
                'path_index': index, 'path': [{'line_number': 4, 'id': index}],
                'interacters': [{'line_number': 4}], 'backward_paths': [[{'line_number': 2}]],
                'slice_nodes': [{'line_number': line} for line in (1, 2, 3, 4, 5)]} for index in (0, 1)]
            p.write_json(output, paths)
            Path(log_path).write_text('fixture Joern, not a real JVM execution', encoding='utf-8')

        def fake_child(command, cwd, check, **options):
            self.assertEqual(command[1:3], ['-m', 'reproduction.pipeline'])
            try:
                self.assertEqual(p.main(command[3:]), 0)
            except KeyboardInterrupt:
                raise p.subprocess.CalledProcessError(137, command)

        models = types.SimpleNamespace(QueryModel=FakeQ, DetectionModel=FakeD)
        self_test = self
        with patch.dict('sys.modules', {'reproduction.runtime_models': models}), patch.object(p, 'run_joern', fake_joern), \
                patch.object(p.subprocess, 'run', fake_child), patch.object(p, 'resource_snapshot', return_value={'fixture': True}), contextlib.redirect_stdout(io.StringIO()):
            status = p.main(argv)
            metrics = p.read_json(run / 'metrics.json')
            before = dict(calls)
            self.assertEqual(p.main(argv), status)
            self.assertEqual(calls, before, 'Resume must not regenerate Q/Joern/D results for successful samples') if status == 0 else None
        with zipfile.ZipFile(str(run) + '_export.zip') as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(json.loads(archive.read('metrics.json')), metrics)
            self.assertTrue(any(name.endswith('source/input.c') for name in archive.namelist()))
        # A config change must not silently mix old/new results.
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            p.main([*argv, '--limit', '1'])
        return status, metrics, run, calls

    def test_end_to_end_wiring_and_resume(self):
        status, metrics, run, calls = self.run_fixture(['bad', 'good'])
        self.assertEqual(status, 0)
        self.assertTrue(metrics['all_sources_classified'])
        self.assertTrue(metrics['full_pipeline_completed'])
        self.assertEqual(metrics['confusion_matrix'], {'tp': 1, 'fp': 0, 'fn': 0, 'tn': 1})
        self.assertEqual(metrics['accuracy'], 1)
        self.assertEqual(calls, {'q_load': 1, 'q': 2, 'joern': 2, 'd_load': 1, 'd': 4})

    def test_no_paths_and_stage_errors_are_not_safe_predictions(self):
        status, metrics, run, calls = self.run_fixture(['bad', 'nopath', 'queryerror', 'joernerror', 'detecterror'])
        self.assertEqual(status, 2)
        self.assertEqual(metrics['successful_labeled_sources'], 1)
        self.assertEqual(metrics['status_counts'], {'ok': 1, 'no_paths': 1, 'q_error': 2, 'd_error': 1})
        import csv
        with (run / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row['status'] != 'ok':
                self.assertEqual(row['predicted_label'], '')
        responses = list(run.rglob('q_response.txt'))
        self.assertTrue(any('invalid response' in path.read_text() for path in responses))

    def test_query_compiler_feedback_repairs_and_reuses_verified_paths(self):
        status, metrics, run, calls = self.run_fixture(['queryrepair'])
        self.assertEqual(status, 0)
        self.assertTrue(metrics['full_pipeline_completed'])
        self.assertEqual(calls['q'], 2)
        self.assertEqual(calls['joern'], 2, 'Joern stage must reuse the paths verified during repair')
        self.assertTrue(list(run.glob('samples/*/query_attempts/chunk-000/attempt-1/validation_error.json')))
        self.assertTrue(list(run.glob('samples/*/query_attempts/chunk-000/attempt-2/paths_summary.json')))
        self.assertTrue(list(run.glob('samples/*/execution_paths.json')))
        self.assertFalse(list(run.glob('samples/*/validated_paths.json')))

    def test_no_predictions_have_no_quality_metrics(self):
        metrics = p.summarize([{'status': 'q_error', 'true_label': 0, 'predicted_label': None}])
        self.assertTrue(all(metrics[key] is None for key in ('accuracy', 'precision', 'recall', 'f1')))

    def test_failed_q_worker_still_classifies_saved_valid_sources(self):
        status, metrics, run, calls = self.run_fixture(['bad', 'workerstop'], q_worker_fails=True)
        self.assertEqual(status, 2)
        self.assertEqual(metrics['successful_labeled_sources'], 1)
        self.assertFalse(metrics['full_pipeline_completed'])
        self.assertTrue((run / 'q_worker_error.json').exists())
        self.assertEqual(calls['d'], 2)


if __name__ == '__main__':
    unittest.main()
