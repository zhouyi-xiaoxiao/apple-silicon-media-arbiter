from __future__ import annotations
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from apple_silicon_media_arbiter.proc import parse_ps_cputime, pid_alive
from apple_silicon_media_arbiter.memory import MemoryMonitor, MemorySnapshot, fits_budget
from apple_silicon_media_arbiter.lockfile import SwitchLockCoordinator, is_active_marker
from apple_silicon_media_arbiter.store import SQLiteJobStore
from apple_silicon_media_arbiter.audio_client import AudioBackendClient
from apple_silicon_media_arbiter.switcher import ProfileSwitcher


class ProcTests(unittest.TestCase):
    def test_time_forms(self):
        self.assertEqual(parse_ps_cputime('12'), 12)
        self.assertEqual(parse_ps_cputime('01:02'), 62)
        self.assertEqual(parse_ps_cputime('01:02:03'), 3723)
        self.assertIsNone(parse_ps_cputime(''))
    def test_bad_time(self): self.assertIsNone(parse_ps_cputime('x:y'))
    def test_pid(self): self.assertFalse(pid_alive(0)); self.assertFalse(pid_alive(-1))
    def test_permission_pid(self):
        with patch('apple_silicon_media_arbiter.proc.os.kill', side_effect=PermissionError):
            self.assertTrue(pid_alive(1))


class MemoryTests(unittest.TestCase):
    def test_fits(self):
        snap = MemorySnapshot(time.time(), 1, 70, 1, 1, 'GREEN', True, True, 'test')
        self.assertTrue(fits_budget(snap, 10, 0, 94, 102, 3))
        self.assertFalse(fits_budget(snap, 40, 0, 94, 102, 3))
    def test_fail_closed(self):
        snap = MemorySnapshot(time.time(), 1, float('inf'), 0, 0, 'UNKNOWN', False, False, 'x')
        self.assertFalse(fits_budget(snap, 1, 0, 94, 102))
    def test_governor(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'
            p.write_text(json.dumps({'telemetry_valid': True, 'ts_epoch': time.time(), 'wired_projected_gb': 70, 'sample_seq': 4}))
            s = MemoryMonitor(p).read()
            self.assertEqual(s.seq, 4); self.assertEqual(s.source, 'governor')
    def test_stale(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'; p.write_text(json.dumps({'telemetry_valid': True, 'ts_epoch': 0, 'wired_projected_gb': 1}))
            with patch.object(MemoryMonitor, 'direct_probe', return_value=None):
                self.assertFalse(MemoryMonitor(p).read().readable)
    def test_bad_nan(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.json'; p.write_text('{"telemetry_valid":true,"ts_epoch":1,"wired_projected_gb":NaN}')
            with patch.object(MemoryMonitor, 'direct_probe', return_value=None): self.assertFalse(MemoryMonitor(p).read().readable)


class LockTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            lock = SwitchLockCoordinator(Path(d) / 'lock', heartbeat_sec=.02).acquire()
            self.assertTrue(lock.owns_marker); lock.set_state('started'); lock.release({'ok': True})
            self.assertEqual(json.loads((Path(d) / 'lock').read_text())['state'], 'released')
    def test_marker(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x'; p.write_text(json.dumps({'owner_pid': 1, 'started_at': time.time(), 'heartbeat_at': time.time(), 'state': 'released'}))
            self.assertFalse(is_active_marker(p, time.time(), 60, 60))
    def test_no_unlink(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'lock'; c = SwitchLockCoordinator(p).acquire(); c.release(); self.assertTrue(p.exists())


class StoreTests(unittest.TestCase):
    def setUp(self): self.tmp = tempfile.TemporaryDirectory(); self.store = SQLiteJobStore(Path(self.tmp.name) / 'j.db')
    def tearDown(self): self.store.close(); self.tmp.cleanup()
    def test_enqueue_dedupe(self):
        a = self.store.enqueue('image', 'm', 'c', 'd', {'x': 1}); b = self.store.enqueue('image', 'm', 'c', 'd', {'x': 1}); self.assertEqual(a['id'], b['id'])
    def test_claim(self):
        self.store.enqueue('image', 'm', 'c', 'a', {}); self.assertEqual(self.store.next_queued()['status'], 'running')
    def test_cancel_preserve(self):
        x = self.store.enqueue('image', 'm', 'c', 'b', {}); self.store.cancel(x['id']); self.store.update(x['id'], status='running', preserve_cancelled=True); self.assertEqual(self.store.get(x['id'])['status'], 'cancelled')
    def test_missing(self): self.assertIsNone(self.store.get('x'))
    def test_reap(self):
        x = self.store.enqueue('image', 'm', 'c', 'e', {}); self.store.next_queued(); self.store.update(x['id'], updated_at=time.time()-500); self.assertEqual(self.store.reap_stale_running(None, False), 1)


class AudioTests(unittest.TestCase):
    def test_timeout_scale(self): self.assertEqual(AudioBackendClient.timeout_for({'duration_sec': 0}), 600)
    def test_timeout_cap(self): self.assertEqual(AudioBackendClient.timeout_for({'duration_sec': 1000}), 1800)


class SwitchTests(unittest.TestCase):
    def test_list(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.json'; p.write_text(json.dumps({'active_profile':'a','profiles':{'a':{}}}))
            self.assertIn('profiles', ProfileSwitcher(p).list_profiles())
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.json'; p.write_text(json.dumps({'profiles':{}})); self.assertEqual(ProfileSwitcher(p).use('x')['code'], 'invalid')


if __name__ == '__main__': unittest.main()
