"""Input and work-directory checks for the optional checkpoint adapters."""

import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
NATIVE_DEPS = ("torch", "pandas", "yaml", "sklearn")


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in NATIVE_DEPS),
                     "install requirements.txt for native adapter tests")
class NativeAdapterTests(unittest.TestCase):
    def test_sesrec_zero_limits_keep_all_rows_in_requested_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "SESREC-SIGIR-2023").mkdir()
            data = root / "episodes.jsonl"
            rows = [
                dict(example_id=str(i), user_id=i, split=split, primary_target_item=1,
                     H_pre=[2], E_search_all=[2], Y_post_rec=[1])
                for i, split in enumerate(("train", "test", "test"))
            ]
            data.write_text("".join(json.dumps(r) + "\n" for r in rows))
            command = [
                sys.executable, str(TOOLS / "sesrec_five_view_readout.py"),
                "--official-root", ".", "--examples-path", data.name,
                "--reports-dir", "results", "--neg-k", "1", "--contract-check-only",
                "--row-limit", "0", "--max-eval-rows", "0", "--eval-candidates-only",
            ]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
            progress = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(progress[0]["eval_rows"], 2)
            self.assertEqual(progress[-1]["candidate_count"], 2)
            missing = subprocess.run(command + ["--split", "validation"], cwd=root,
                                     capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("No rows in the requested", missing.stderr)

    def test_unisar_work_directory_is_reusable_and_protects_inputs(self):
        sys.path.insert(0, str(TOOLS))
        try:
            from unisar_five_view_readout import prepare_work_data
        finally:
            sys.path.remove(str(TOOLS))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "original" / "data" / "KuaiSAR"
            vocab = inputs / "vocab"
            vocab.mkdir(parents=True)
            (inputs / "dataset").mkdir()
            split = inputs / "dataset" / "rec_test.pkl"
            split.write_bytes(b"original split")
            for name in ("user_vocab", "query_vocab", "user_vocab_np"):
                (vocab / f"{name}.pkl").write_bytes(pickle.dumps({}))
            (vocab / "item_vocab_np.pkl").write_bytes(pickle.dumps({"item": np.array([0, 1, 0])}))
            (vocab / "src_session_vocab_np.pkl").write_bytes(pickle.dumps({"keyword": np.array([[0], [1]])}))

            with self.assertRaisesRegex(ValueError, "separate from"):
                prepare_work_data(inputs, root / "original")
            work = root / "work"
            first = prepare_work_data(inputs, work)
            self.assertEqual(first, prepare_work_data(inputs, work))
            mask = work / "data" / "KuaiSAR" / "vocab" / "src_session_vocab_np.pkl"
            np.testing.assert_array_equal(pickle.loads(mask.read_bytes())["keyword"], [[0], [1], [0]])
            mask.write_bytes(b"existing file")
            with self.assertRaisesRegex(FileExistsError, "Conflicting vocabulary"):
                prepare_work_data(inputs, work)
            self.assertEqual(mask.read_bytes(), b"existing file")
            self.assertEqual(split.read_bytes(), b"original split")
