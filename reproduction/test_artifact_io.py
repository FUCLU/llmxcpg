"""Verify disk-full preservation, bounded snapshots and resume metadata."""
import errno
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from reproduction.artifact_io import atomic_bytes, archive_artifacts, verify_checkpoint, write_json
from reproduction.checkpoints import ProgressCheckpointer


class ArtifactIOTests(unittest.TestCase):
    def test_windows_sharing_violation_retries_and_preserves_original_if_still_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.json'
            atomic_bytes(path, b'old')
            original_replace = Path.replace
            attempts = []

            def briefly_locked(source, destination):
                attempts.append(source)
                if len(attempts) <= 2:
                    error = PermissionError('explicit Windows sharing fixture')
                    error.winerror = 5
                    raise error
                return original_replace(source, destination)

            with patch.object(Path, 'replace', briefly_locked), patch('reproduction.artifact_io.time.sleep') as sleep:
                self.assertTrue(atomic_bytes(path, b'new'))
                self.assertEqual(sleep.call_count, 2)
            self.assertEqual(path.read_bytes(), b'new')
            error = PermissionError('explicit persistent Windows sharing fixture')
            error.winerror = 32
            with patch.object(Path, 'replace', side_effect=error) as replace, \
                 patch('reproduction.artifact_io.time.sleep'), self.assertRaises(PermissionError):
                atomic_bytes(path, b'never published')
            self.assertEqual(replace.call_count, 6)
            self.assertEqual(path.read_bytes(), b'new')
            self.assertEqual(list(Path(tmp).glob('*.tmp')), [])

    def test_identical_json_is_not_rewritten_and_disk_full_keeps_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.json'
            write_json(path, {'source': 'unchanged'})
            original = path.read_bytes()
            stamp = path.stat().st_mtime_ns
            self.assertFalse(write_json(path, {'source': 'unchanged'}))
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            original_open = Path.open

            def fail_temporary(p, *args, **kwargs):
                if str(p).endswith('.tmp'):
                    raise OSError(errno.ENOSPC, 'fixture disk full')
                return original_open(p, *args, **kwargs)

            with patch.object(Path, 'open', fail_temporary), self.assertRaises(OSError):
                write_json(path, {'source': 'new value'})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_suffix('.json.tmp').exists())

    def test_checkpoint_keeps_partial_window_but_omits_finished_path_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            done, pending = root / 'sven/samples/source-000000-done', root / 'sven/samples/source-000001-pending'
            write_json(done / 'slices.json', {'slices': [{'input': 'real saved slice'}]})
            write_json(done / 'execution_paths.json', {'backward_paths': 'large expendable diagnostic'})
            write_json(pending / 'query_attempts/chunk-000/attempt-1/execution_paths.json', [{'slice_nodes': [{'line_number': 1}]}])
            write_json(pending / 'query_attempts/chunk-000/window_result.json', {'completed': True})
            zip_path = Path(tmp) / 'checkpoint.zip'
            archive_artifacts(root, zip_path, checkpoint=True)
            verify_checkpoint(zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                self.assertNotIn(done.relative_to(root).as_posix() + '/execution_paths.json', archive.namelist())
                self.assertIn(pending.relative_to(root).as_posix() + '/query_attempts/chunk-000/attempt-1/execution_paths.json', archive.namelist())

    def test_rotating_checkpoints_are_verified_and_upload_is_explicit(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root, snapshots = Path(tmp) / 'run', Path(tmp) / 'snapshots'
            write_json(root / 'progress.json', {'completed': 1})
            calls = []

            class FakePublisher:
                def publish(self, checkpoint, stage):
                    verify_checkpoint(checkpoint)
                    calls.append(str(checkpoint))
                    return {'url': 'fixture://private-dataset', 'state': 'submitted'}

            checkpointer = ProgressCheckpointer(root, 600, checkpoint_dir=snapshots, publisher=FakePublisher())
            with contextlib.redirect_stdout(io.StringIO()):
                checkpointer.save()
                write_json(root / 'progress.json', {'completed': 2})
                checkpointer.save()
            self.assertEqual(len(calls), 2)
            verify_checkpoint(snapshots / 'checkpoint_latest.zip')
            verify_checkpoint(snapshots / 'checkpoint_previous.zip')
            with zipfile.ZipFile(snapshots / 'checkpoint_latest.zip') as archive:
                self.assertEqual(json.loads(archive.read('progress.json')), {'completed': 2})
            state = json.loads((root / 'checkpoint_state.json').read_text(encoding='utf-8'))
            self.assertEqual(state['remote_state'], 'submitted')
            self.assertEqual(len(list(snapshots.glob('*.zip'))), 2)

    def test_full_output_disk_does_not_prevent_remote_checkpoint(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            write_json(root / 'progress.json', {'completed': 7})
            calls = []

            class FakePublisher:
                def publish(self, checkpoint, stage):
                    verify_checkpoint(checkpoint)
                    calls.append(True)
                    return {'url': 'fixture://private', 'state': 'submitted'}

            ck = ProgressCheckpointer(root, 600, checkpoint_dir=Path(tmp) / 'snapshots', publisher=FakePublisher())
            with patch('reproduction.checkpoints.write_json', side_effect=OSError(errno.ENOSPC, 'fixture output full')), contextlib.redirect_stdout(io.StringIO()):
                latest = ck.save()
            self.assertEqual(calls, [True])
            verify_checkpoint(latest)

    def test_windows_paths_in_checkpoint_restore_to_a_new_runtime(self):
        from reproduction.session import restore_full_run
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path, destination = root / 'windows.zip', root / 'restored'
            raw = b'[{"code":"int f(void) {return 0;}","label":0}]'
            checksum = sha256(raw).hexdigest()
            info = {'input_path': r'C:\old\run\data\sven_raw_test.json', 'run_dir': r'C:\old\run'}
            config = {'scope': 'full_pipeline', 'input_path': info['input_path'], 'input_sha256': checksum}
            manifest = {'scope': 'full_pipeline_test_only', 'raw_test_sha256': checksum}
            with zipfile.ZipFile(archive_path, 'w') as archive:
                archive.writestr('run_info.json', json.dumps(info))
                archive.writestr('pipeline_config.json', json.dumps(config))
                archive.writestr('test_input_manifest.json', json.dumps(manifest))
                archive.writestr('data/sven_raw_test.json', raw)
            restore_full_run(archive_path, destination)
            restored = json.loads((destination / 'run_info.json').read_text(encoding='utf-8'))
            self.assertEqual(restored['input_path'], str(destination.resolve() / 'data/sven_raw_test.json'))
            self.assertEqual((destination / 'data/sven_raw_test.json').read_bytes(), raw)


if __name__ == '__main__':
    unittest.main()
