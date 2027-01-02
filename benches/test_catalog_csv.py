"""Check the generated, spreadsheet-readable public API."""
import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import catalog_csv


class CatalogTests(unittest.TestCase):
    def test_public_files(self):
        for path in (ROOT / 'docs/catalog/api.csv', ROOT / 'physics/docs/catalog.csv'):
            with path.open(encoding='utf-8', newline='') as f:
                data = list(csv.DictReader(f))
            self.assertEqual(tuple(data[0]), catalog_csv.COLUMNS)
            self.assertEqual(set(r['usage'] for r in data), set(catalog_csv.GROUPS))
            self.assertTrue(all(r[k] for r in data for k in catalog_csv.COLUMNS if k != 'receiver_bounds'))
            self.assertTrue(all(None not in r for r in data))
            self.assertEqual(len(data), len({tuple(r.values()) for r in data}))
            aliases = [r["path"] for r in data if r["kind"] == "reexport"]
            self.assertEqual(len(aliases), len(set(aliases)))
            self.assertTrue(any(p.endswith("::prelude::parallel") for p in aliases))
            self.assertTrue(any(p.endswith("::prelude::random") for p in aliases))
            self.assertTrue(any(r["path"].endswith("::Calculation::sweep") for r in data))
            groups = [catalog_csv.GROUPS.index(r['usage']) for r in data]
            self.assertEqual(groups, sorted(groups))

    def test_callback_arguments_and_unit(self):
        self.assertEqual(catalog_csv.arguments(
            'pub fn apply<F: Fn(T) -> U>(self, f: F) -> Result<U> where U: Send'),
            ('self, f: F', 'Result<U>'))
        self.assertEqual(catalog_csv.arguments('fn update(&mut self, f: impl Fn(T) -> ())'),
                         ('&mut self, f: impl Fn(T) -> ()', '()'))
