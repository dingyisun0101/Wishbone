"""Keep the short development profile separate from release qualification."""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import campaign
import fast
from test_procedure import run_record


class FastProfile(unittest.TestCase):
    def test_every_family_has_one_matched_pair(self):
        entries = fast.schedule(4)
        self.assertEqual(len(entries), 2 * len(campaign.STEPS))
        self.assertEqual(fast.BUDGET, 300)
        for case in campaign.STEPS:
            pair = [cmd for block, cmd in entries if block == 0 and cmd[1] == case]
            self.assertEqual(len(pair), 2)
            threads = "4" if case in campaign.FIELD else "1"
            self.assertCountEqual(pair, [
                ["--measure", case, "large", "automatic", "4", "11", "3", "critical"],
                ["--measure", case, "large", "rust", threads, "11", "3", "disabled"],
            ])

    def test_setup_first_and_steady_state_are_separate(self):
        rows = [run_record(*entry) for entry in fast.schedule(4)]
        for row in rows:
            if row["backend"] == "Rust":
                for sample, value in zip(row["samples"], [55000, 1100000, 55000], strict=True):
                    sample["recurring_ns"] = value
        for item in fast.timings(rows):
            self.assertEqual(item["automatic_setup_us"], 0.25)
            self.assertEqual(item["automatic_first_us"], 0.5)
            self.assertEqual(item["automatic_recurring_us"], 10)
            self.assertEqual(item["rust_recurring_us"], 5)
            self.assertEqual(item["automatic_over_rust"], 2)

    def check_status(self, program, budget, expected_code, state):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            code = fast.supervise([sys.executable, "-c", program], Path(tmp), time.monotonic(), budget)
            status = json.loads((Path(tmp) / "status.json").read_text())
        self.assertEqual(code, expected_code)
        self.assertEqual(status["exit_code"], expected_code)
        self.assertEqual(status["state"], state)
        self.assertFalse(status["release_eligible"])

    def test_timeout_is_incomplete(self):
        self.check_status("import time; time.sleep(10)", 0.1, 124, "incomplete")

    def test_failure_propagates(self):
        self.check_status("raise SystemExit(3)", 10, 3, "failed")

    def test_success_does_not_qualify_a_release(self):
        self.check_status("pass", 10, 0, "passed")
