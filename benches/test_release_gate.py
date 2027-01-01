"""Run with python3 -m unittest discover -s benches -p test_release_gate.py."""
import unittest
from unittest.mock import patch

from matched import assess
from release_gate import (SIZES, STEPS, combine, release_schedule, retention_commands,
                          verify_retention, verify_run)


def fixture():
    cmd = ["--measure", "dense", "small", "fixed", "12", "53", "11", "summary"]
    stats = dict(calls=53, trials=0, trial_cost_ns=0, overrun_ns=0, initial_trials=0,
                 initial_trial_cost_ns=0, initial_overrun_ns=0, gpu=0)
    run = dict(arguments=cmd, profile="Cpu", backend="Wishbone", control="fixed",
               debug_assertions=False, case="Dense", size="Small", workers=12,
               steps=53, collection="SUMMARY", shape=[5, 6, 8], dtype="real f64",
               package="0.0.1", peak_rss_bytes=100000,
               audit=dict(workers=2, requests=["product"], kernels={"faer": 1}),
               samples=[dict(operations=stats.copy(), recurring_ns=100) for _ in range(11)],
               min_recurring_ns=100, max_recurring_ns=100, median_recurring_ns=100)
    return cmd, run


def controls():
    # Four identical blocks. The faster independent reference is eligible
    # for overall execution, while direct is only a dispatch control.
    profiles = [("automatic", "summary", 110), ("direct", "disabled", 100),
                ("fixed", "disabled", 105), ("fixed", "summary", 107), ("rust", "disabled", 100)]
    groups = {}
    for backend, mode, duration in profiles:
        runs = []
        for block in range(4):
            _, row = fixture()
            row["block"] = block
            for sample in row["samples"]:
                sample["recurring_ns"] = duration
            runs.append(row)
        groups[backend, "12", mode] = runs
    return groups


class ReleaseChecks(unittest.TestCase):
    def test_package_must_match_the_campaign(self):
        cmd, run = fixture()
        with self.assertRaises(ValueError):
            verify_run(run, cmd, package="0.0.2")
        run["package"] = "0.0.2"
        verify_run(run, cmd, package="0.0.2")
        with self.assertRaises(ValueError):
            verify_run(run, cmd, package="0.0.1")

    def test_full_order_including_independent_reference(self):
        base = release_schedule()
        supplement = release_schedule(True)
        self.assertEqual((len(base), len(supplement)), (2424, 60))
        self.assertEqual([cmd[3] for _, cmd in supplement[:5]],
                         ["automatic", "fixed", "fixed", "rust", "direct"])
        self.assertEqual([cmd for _, cmd in supplement[:5]],
                         [cmd for _, cmd in reversed(supplement[15:20])])

    def test_mistagged_wrong_worker_count_and_missing_observations(self):
        for key, bad in [("profile", "Automatic"), ("workers", 1), ("audit", None),
                         ("debug_assertions", True), ("steps", 54), ("samples", [])]:
            cmd, run = fixture()
            verify_run(run, cmd)
            run[key] = bad
            with self.assertRaises(ValueError):
                verify_run(run, cmd)

    def test_exploration_on_fixed_plan_is_invalid(self):
        cmd, run = fixture()
        run["samples"][0]["operations"]["trials"] = 1
        with self.assertRaises(ValueError):
            verify_run(run, cmd)

    def test_missing_or_excess_device_allocation_is_invalid(self):
        cmd, run = fixture()
        cmd[3] = "automatic"
        run.update(control="", profile="Automatic", devices=[])
        with self.assertRaises(ValueError):
            verify_run(run, cmd)
        run["devices"].append(dict(device=0, units=88, peak_bytes=1, capacity_bytes=8 << 30))
        verify_run(run, cmd)
        run["devices"][0]["units"] = 90
        with self.assertRaises(ValueError):
            verify_run(run, cmd)

    def test_retention_requires_the_same_output_and_no_new_peak(self):
        # A CPU control distinguishes an idle page from a live result.
        observed = [dict(case="batchmvf64", retained_min_bytes=0, retained_max_bytes=16)]
        baseline = dict(case="BatchMvF64", steps=512, shape=[1, 2, 3, 1], dtype="real f64",
                        wishbone_peak_payload_bytes=128, devices=[dict(peak_bytes=256)])
        runs = []
        for cmd in retention_commands():
            _, run = fixture()
            mode = cmd[3]
            run.update(baseline)
            run.update(arguments=cmd, profile={"cpu": "Cpu", "gpu": "Gpu",
                                              "automatic": "Automatic"}[mode],
                       control="", size="Large", steps=int(cmd[5]), workers=int(cmd[4]),
                       devices=[dict(device=0, units=88, peak_bytes=256, capacity_bytes=1024)])
            for sample in run["samples"]:
                sample["operations"].update(gpu=int(mode != "cpu"), layout_changes=0)
                sample["payload_after_drop_bytes"] = 0 if mode == "cpu" else 16
            runs.append(run)
        with patch("release_gate.records", side_effect=lambda _, name:
                   [baseline] if name == "stability" else runs):
            self.assertTrue(verify_retention(None, observed))
            runs[-1]["wishbone_peak_payload_bytes"] += 1
            with self.assertRaises(ValueError):
                verify_retention(None, observed)
            runs[-1]["wishbone_peak_payload_bytes"] -= 1
            runs[-1]["samples"][-1]["payload_after_drop_bytes"] += 1
            with self.assertRaises(ValueError):
                verify_retention(None, observed)

    def test_limits_are_inclusive_and_strictly_larger_ratios_fail(self):
        runs = controls()
        result = assess(runs)
        for key in ("overall", "dispatch", "collection"):
            self.assertEqual(result[key + "_status"], "passed")
        for block in runs["rust", "12", "disabled"]:
            for sample in block["samples"]:
                sample["recurring_ns"] = 99
        self.assertEqual(assess(runs)["overall_status"], "failed")

    def test_different_plan_or_uncertain_interval_cannot_pass(self):
        runs = controls()
        runs["fixed", "12", "summary"][0]["audit"]["kernels"] = {"different": 1}
        for sample in runs["automatic", "12", "summary"][0]["samples"]:
            sample["recurring_ns"] *= 2
        result = assess(runs)
        for key in ("overall", "dispatch", "collection"):
            self.assertEqual(result[key + "_status"], "unverified")
        runs["fixed", "12", "summary"].pop()
        with self.assertRaises(ValueError):
            assess(runs)

    def test_followup_only_replaces_all_three_checkpoint_rows(self):
        rows = [dict(case=c, size=s, old=True) for c in STEPS for s in SIZES]
        extra = [dict(case="checkpoint", size=s, old=False) for s in SIZES]
        self.assertEqual(sum(r["old"] for r in combine(rows, extra)), 60)
        with self.assertRaises(ValueError):
            combine(rows, extra[:-1])
        with self.assertRaises(ValueError):
            combine(rows, [extra[0], extra[0], extra[1]])


if __name__ == "__main__":
    unittest.main()
