import base64
import hashlib
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from storage import RecordStore


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg"
    "YGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


class RecordStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = RecordStore(self.root)
        self.payload = {"input": "水彩猫", "parameters": {"seed": 23}}

    def reserve(self, message_id="msg", origin="chat-1", sender="user"):
        return self.store.reserve(origin, sender, message_id, self.payload)

    def test_concurrent_reservations_claim_one_call(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.reserve(), range(8)))
        self.assertEqual(sum(created for _, created in results), 1)
        self.assertEqual(len({row["run_id"] for row, _ in results}), 1)
        duplicate, created = self.store.reserve("chat-1", "user", "msg", {"input": "changed"})
        self.assertFalse(created)
        self.assertEqual(duplicate["payload"], self.payload)
        self.assertTrue(self.reserve(origin="chat-2")[1])
        self.assertTrue(self.reserve(sender="other")[1])

    def test_completed_image_keeps_its_original_bytes_and_delivery_result(self):
        row, _ = self.reserve()
        run_id = row["run_id"]
        with self.assertRaises(FileNotFoundError):
            self.store.image_path(run_id)
        saved = self.store.complete(run_id, PNG)
        self.assertEqual(saved["status"], "succeeded")
        self.assertEqual(self.store.get_by_asset(saved["asset_id"]), saved)
        self.assertIsNone(self.store.get_by_asset("img_absent"))
        self.assertEqual(saved["sha256"], hashlib.sha256(PNG).hexdigest())
        self.assertEqual(self.store.complete(run_id, PNG)["asset_id"], saved["asset_id"])
        self.store.mark_delivery(run_id, "failed")
        self.assertEqual(self.store.get(run_id)["status"], "succeeded")
        reopened = RecordStore(self.root)
        self.assertEqual(reopened.get(run_id)["delivery"], "failed")
        self.assertEqual(reopened.image_path(run_id).read_bytes(), PNG)
        reopened.mark_delivery(run_id, "sent")
        self.assertEqual(reopened.get(run_id)["delivery"], "sent")

    def test_failed_and_interrupted_requests_stay_reserved(self):
        failed, _ = self.reserve("one")
        self.store.fail(failed["run_id"], "failed", "模型不可用")
        pending, _ = self.reserve("two")
        reopened = RecordStore(self.root)
        self.assertEqual(reopened.get(failed["run_id"])["error"], "模型不可用")
        self.assertEqual(reopened.get(pending["run_id"])["status"], "unknown")
        self.assertFalse(reopened.reserve("chat-1", "user", "two", self.payload)[1])
        self.assertEqual(reopened.list_recent(1, 1)[0]["run_id"], failed["run_id"])
        self.assertIsNone(reopened.get("absent"))
        with self.assertRaises(FileNotFoundError):
            reopened.image_path("../../elsewhere")

    def test_restart_recovers_file_after_index_failure(self):
        row, _ = self.reserve()
        run_id = row["run_id"]
        with closing(sqlite3.connect(self.store.database)) as db:
            db.execute("""
                CREATE TRIGGER interrupt_index BEFORE INSERT ON assets BEGIN
                    SELECT RAISE(ABORT, 'simulate database interruption');
                END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.complete(run_id, PNG)
        self.store.fail(run_id, "storage_failed", "写索引失败")
        with closing(sqlite3.connect(self.store.database)) as db:
            db.execute("DROP TRIGGER interrupt_index")
        reopened = RecordStore(self.root)
        self.assertEqual(reopened.get(run_id)["status"], "succeeded")
        self.assertEqual(reopened.image_path(run_id).read_bytes(), PNG)

    def test_restart_checks_temporary_files_before_recovering(self):
        for message, was_truncated in (("whole", False), ("partial", True)):
            with self.subTest(message=message):
                row, _ = self.reserve(message)
                run_id = row["run_id"]
                with patch("storage.os.replace", side_effect=OSError("simulated interruption")):
                    with self.assertRaises(OSError):
                        self.store.complete(run_id, PNG)
                if was_truncated:
                    part = self.store.images / f"{run_id}.part"
                    part.write_bytes(PNG[:8])
                reopened = RecordStore(self.root)
                if was_truncated:
                    self.assertEqual(reopened.get(run_id)["status"], "storage_failed")
                    with self.assertRaises(FileNotFoundError):
                        reopened.image_path(run_id)
                else:
                    self.assertEqual(reopened.image_path(run_id).read_bytes(), PNG)


if __name__ == "__main__":
    unittest.main()
