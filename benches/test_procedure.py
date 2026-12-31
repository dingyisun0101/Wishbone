"""Exercise the CLI's input validation and statistics without compiling or timing anything."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import catalog

from benchmark import compress
from campaign import SIZES, STEPS, diagnostics, plan, matched_schedule, valid_sizes
from procedure import digest, write_json
from release_gate import PROFILES, verify_run
from report import checked, generate, load, sustained_results
from verify import suite_counts


def run_record(block, cmd, *, debug_factor=1):
    _, case, size, kind, workers, steps, count, stats = cmd
    profile, backend = PROFILES[kind]
    duration = (10 + block) * int(steps) * 1000
    if kind == "automatic" and stats == "summary":
        duration *= debug_factor
    control = kind if kind in ("fixed", "direct") else ""
    ops = dict(calls=401, trials=0, trial_cost_ns=0, overrun_ns=0, initial_trials=0,
               initial_trial_cost_ns=0, initial_overrun_ns=0, gpu=0, layout_changes=0,
               reserved_bytes=0, memory_wait_ns=0, download_bytes=0, upload_bytes=0,
               elapsed_by_operation_ns={"stencil": duration})
    return dict(block=block, arguments=cmd, profile=profile, backend=backend, control=control,
                debug_assertions=False, case=case, size=size, workers=int(workers),
                steps=int(steps), devices=[], collection="summary" if stats == "critical" else stats,
                minimum_severity="Critical" if stats == "critical" else "Normal",
                caller_cpu=0, caller_warmup_ns=15_000_000, shape=[9], dtype="real f64",
                package="0.0.1", peak_rss_bytes=2000, wishbone_peak_payload_bytes=1000,
                audit=dict(workers=1, requests=["stencil"], kernels={"cpu": 1}) if control else None,
                samples=[dict(operations=ops if stats not in ("disabled","critical") else None,
                              first_ns=500, setup_ns=250, recurring_ns=duration,
                              payload_live_bytes=700, payload_after_drop_bytes=0)
                         for _ in range(int(count))],
                min_recurring_ns=duration, max_recurring_ns=duration, median_recurring_ns=duration)


class SustainedChecks(unittest.TestCase):
    def setUp(self):
        self.summary = dict(settings=plan(STEPS, SIZES, 12, False, True), revision="test",
                            clean=True, rows=[
                                dict(case=case, size="large", independent="rust",
                                     independent_us=1.0, independent_workers=1) for case in STEPS])
        self.results = [
            dict(case=case, size="large", independent="1.03", independent_low="0.98",
                 independent_high="1.1", overall_status="failed", dispatch_status="failed",
                 collection_status="failed") for case in STEPS
        ]

    def assess(self):
        profiles = [dict(case=r["case"], size=r["size"], backend="automatic",
                         collection="critical", recurring_us=r["independent"]) for r in self.results]
        return sustained_results(self.summary, self.results, profiles)

    def test_only_large_independent_critical_intervals_gate_timing(self):
        self.results.append(dict(case="dot", size="small", independent="4.0",
                                 independent_low="3", independent_high="5"))
        self.assertEqual(self.assess()["status"], "passed")
        self.results[0].update(independent="1.10", independent_low="1.10", independent_high="1.10001")
        self.assertEqual(self.assess()["status"], "unverified")
        self.results[1].update(independent="1.2", independent_low="1.10001", independent_high="1.3")
        result = self.assess()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["counts"], {"passed": 19, "failed": 1, "unverified": 1})

    def test_incomplete_or_retrospective_evidence_cannot_qualify(self):
        for change in (dict(cpu_only=True), dict(diagnostics=False), dict(sizes=["large"])):
            with self.subTest(change=change):
                with patch.dict(self.summary["settings"], change):
                    self.assertEqual(self.assess()["status"], "unverified")
        with patch.dict(self.summary, clean=False):
            self.assertEqual(self.assess()["status"], "unverified")
        self.summary["settings"].pop("sustained")
        self.assertFalse(self.assess()["planned"])
        self.assertEqual(self.assess()["status"], "unverified")

    def test_missing_and_duplicate_cases_are_rejected(self):
        last = self.results.pop()
        with self.assertRaisesRegex(ValueError, "missing sustained"):
            self.assess()
        self.results.extend([last, last])
        with self.assertRaisesRegex(ValueError, "unexpected sustained"):
            self.assess()


class ProcedureChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = plan(["stencil"], ["small"], 2, True, False)
        self.schedule = matched_schedule(self.settings)
        self.environment = dict(limits=dict(workers=2, ram_bytes=10000), cuda=False,
                                checks=1, finished="done", commands=[dict(log="checks.txt", status=0)],
                                revision="test", changes="")
        entries = [dict(path="wishbone::" + label.replace(".", "::"),
                        kind="method", declaration="pub fn test()", impl="")
                   for label in [*sorted(catalog.DEVICE), "Vector.new"]]
        replace = patch.object(catalog, "REVIEWED", catalog.contract(entries))
        replace.start()
        self.addCleanup(replace.stop)
        self.catalog_data = dict(hardware=False, timed=True, entries=entries,
                                 cases=[dict(labels=["Vector.new"], ns=[100] * catalog.REPEATS)])
        raw = self.root / "catalog.json"
        write_json(raw, self.catalog_data)
        compress(raw)
        raw.unlink()
        preview = self.root / "preview"
        preview.mkdir()
        self.environment["catalog"] = catalog.describe(self.catalog_data, preview, True, False)
        write_json(self.root / "environment.json", self.environment)
        self.write_campaign()

    def write_campaign(self, *, debug_factor=1):
        write_json(self.root / "plan.json", self.settings)
        write_json(self.root / "results.manifest.json", self.schedule)
        (self.root / "checks.txt").write_text("checked Stencil Rust [9]\n")
        raw = self.root / "results.jsonl"
        raw.write_text("".join(json.dumps(run_record(*item, debug_factor=debug_factor)) + "\n"
                               for item in self.schedule))
        compress(raw)
        self.hashes = {f.name: digest(f) for f in self.root.iterdir() if f != raw and f.is_file()}
        write_json(self.root / "hashes.json", self.hashes)

    def test_catalog_requires_evidence_for_every_receiver(self):
        data = self.catalog_data
        with self.assertRaisesRegex(ValueError, "missing.*Vector"):
            catalog.validate({**data, "cases": []}, True, False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            catalog.validate({**data, "cases": data["cases"] * 2}, True, False)
        with self.assertRaisesRegex(ValueError, "invalid catalog samples"):
            catalog.validate({**data, "cases": [dict(labels=["Vector.new"], ns=[0] * 11)]},
                             True, False)
        with self.assertRaisesRegex(ValueError, "missing.*Device"):
            catalog.validate({**data, "hardware": True}, True, True)
        with self.assertRaisesRegex(ValueError, "profile"):
            catalog.validate(data, False, False)
        data["entries"][-1]["declaration"] = "pub fn test(axis: Axis)"
        with self.assertRaisesRegex(ValueError, "fixture review"):
            catalog.validate(data, True, False)

    def test_catalog_overloads_and_noncallables(self):
        def route(impl):
            return dict(path="wishbone::types::Calculation::copy",
                        kind="method", impl=impl, declaration="pub fn copy(self)")

        modes = ("&Vector<D, T, ViewMut<'_, D, T, 1>>", "&mut Vector<D, T, ViewMut<'_, D, T, 1>>")
        items = [route(f"impl Calculation<Vector<D, T, ViewMut<'_, D, T, 1>>, {m}>")
                 for m in modes]
        items.append(dict(path="wishbone::prelude::Axis", kind="struct",
                          declaration="pub struct Axis { /* private fields */ }", impl=""))
        self.assertEqual(catalog.index(items), {"Vector.writable.copy", "Vector.write.copy"})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            catalog.index(items + [items[0]])

    def test_replay_rechecks_catalog_samples_after_manifest_change(self):
        self.catalog_data["cases"][0]["ns"].pop()
        raw = self.root / "catalog.json"
        write_json(raw, self.catalog_data)
        (self.root / catalog.ARTIFACT).unlink()
        self.hashes[catalog.ARTIFACT] = digest(compress(raw))
        write_json(self.root / "hashes.json", self.hashes)
        with self.assertRaisesRegex(ValueError, "invalid catalog samples"):
            generate(self.root, self.root / "replayed")
        self.assertFalse((self.root / "replayed").exists())

    def test_missing_catalog_artifact(self):
        (self.root / catalog.ARTIFACT).unlink()
        with self.assertRaises(FileNotFoundError):
            load(self.root)

    def test_field_lengths(self):
        self.assertTrue(valid_sizes(["map", "field"], ["rows=65541", "medium"]))
        for size in ["rows=1", "rows=2097153", "rows=0004", "rows=4.5", "rows=+5"]:
            self.assertFalse(valid_sizes(["field"], [size]))
        self.assertFalse(valid_sizes(["dense"], ["rows=8192"]))

    def test_whole_schedule(self):
        full = plan(STEPS, SIZES, 12, False, True)
        self.assertEqual(len(matched_schedule(full)), 2940)
        self.assertEqual(len(list(diagnostics(full))), 21 * 8 + 4)
        for cpu in (True, False):
            for width in (1, 3, 12):
                settings = plan(STEPS, SIZES, width, cpu, True)
                commands = matched_schedule(settings)
                self.assertEqual(len(set(map(str, commands))), len(commands))
                self.assertTrue(all(int(cmd[4]) <= width for _, cmd in commands))
                if cpu:
                    self.assertFalse(any(cmd[3].startswith(("gpu", "cu")) for _, cmd in commands))

    def test_summary_replays_identically(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for name in ("a", "b"):
                generate(self.root, self.root / name)
        for path in (self.root / "a").iterdir():
            self.assertEqual(path.read_bytes(), (self.root / "b" / path.name).read_bytes())
        result = json.loads((self.root / "a" / "summary.json").read_text())
        row, = result["rows"]
        self.assertEqual(result["catalog"]["timed"], 1)
        self.assertEqual(result["catalog"]["pending"], sorted(catalog.DEVICE))
        self.assertIn("requires-device", (self.root / "a/catalog.csv").read_text())
        self.assertIn("Incomplete hardware coverage", (self.root / "a/README.md").read_text())
        self.assertEqual(result["sustained"]["status"], "unverified")
        self.assertEqual(result["sustained"]["cases"], {})
        self.assertEqual(row["automatic_us"], 11.5)
        self.assertEqual(row["overall"]["status"], "passed")
        self.assertEqual(row["overall"]["ratio"], 1)
        self.assertEqual(result["critical_counts"]["overall"],{"passed":1})
        self.assertTrue((self.root / "a" / "paired.csv").is_file())
        with self.assertRaises(FileExistsError):
            generate(self.root, self.root / "a")

    def test_large_case_uses_critical_time_and_requires_full_campaign(self):
        self.settings = plan(["stencil"], ["large"], 2, True, False)
        self.schedule = matched_schedule(self.settings)
        (self.root / "results.jsonl.gz").unlink()
        (self.root / "hashes.json").unlink()
        self.write_campaign(debug_factor=2)
        with contextlib.redirect_stdout(io.StringIO()):
            generate(self.root, self.root / "report")
        result = json.loads((self.root / "report/summary.json").read_text())
        self.assertEqual(result["rows"][0]["automatic_us"], 23.0)
        timing = result["sustained"]
        self.assertEqual(timing["status"], "unverified")
        self.assertEqual(timing["cases"]["stencil"]["automatic_us"], 11.5)
        self.assertEqual(timing["cases"]["stencil"]["status"], "passed")
        self.assertEqual(timing["cases"]["stencil"]["ratio"], 1.0)

    def test_changed_limit_does_not_override_the_prescribed_plan(self):
        self.settings["sustained"]["limit"] = 1.2
        path = self.root / "plan.json"
        write_json(path, self.settings)
        self.hashes[path.name] = digest(path)
        write_json(self.root / "hashes.json", self.hashes)
        with self.assertRaisesRegex(ValueError, "inconsistent plan"):
            load(self.root)

    def test_checksum_and_complete_manifest(self):
        path = self.root / "results.manifest.json"
        write_json(path, self.schedule[:-1])
        with self.assertRaisesRegex(ValueError, "checksum"):
            load(self.root)
        self.hashes[path.name] = digest(path)
        write_json(self.root / "hashes.json", self.hashes)
        with self.assertRaisesRegex(ValueError, "schedule"):
            load(self.root)

    def test_bad_order(self):
        with self.assertRaisesRegex(ValueError, "order"):
            list(checked(self.root, "results", self.schedule[::-1], self.settings, self.environment))

    def test_critical_requires_the_actual_threshold_and_no_invented_counters(self):
        row = run_record(*next(r for r in self.schedule if r[1][-1] == "critical"))
        verify_run(row,row["arguments"],historical=False,cpu_only=True)
        row["minimum_severity"] = "Normal"
        with self.assertRaisesRegex(ValueError, "control"):
            verify_run(row,row["arguments"],historical=False,cpu_only=True)
        row["minimum_severity"] = "Critical"
        row["samples"][0]["operations"] = {}
        with self.assertRaisesRegex(ValueError, "collection"):
            verify_run(row,row["arguments"],historical=False,cpu_only=True)

    def test_real_device_budget(self):
        row = run_record(*next(r for r in self.schedule if r[1][3] == "automatic"))
        with self.assertRaisesRegex(ValueError, "device selection"):
            verify_run(row, row["arguments"], historical=False)
        row["devices"] = [dict(device=0, units=56, physical_units=80,
                               peak_bytes=0, capacity_bytes=1024, physical_bytes=2048)]
        verify_run(row, row["arguments"], historical=False)
        row["devices"][0]["units"] = 57
        with self.assertRaisesRegex(ValueError, "reservation"):
            verify_run(row, row["arguments"], historical=False)
        with self.assertRaisesRegex(ValueError, "unexpected GPU"):
            verify_run(row, row["arguments"], cpu_only=True, historical=False)

    def test_cargo_suite_counts(self):
        s = "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured\n"
        self.assertEqual(suite_counts(s + s), dict(passed=6, failed=0, ignored=2))
        with self.assertRaises(ValueError):
            suite_counts("no tests")


if __name__ == "__main__":
    unittest.main()
