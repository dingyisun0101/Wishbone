"""Check the two documentation trees without a browser or a network."""
from pathlib import Path
import re
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from doc_figures import figures


class DocumentationFigures(unittest.TestCase):
    def test_charts(self):
        docs = [ROOT / "README.md", ROOT / "physics/README.md"]
        for folder in ("docs/readme", "physics/docs/readme"):
            docs.extend((ROOT / folder).rglob("*.md"))
        embedded = {(page.parent / file).resolve() for page in docs
                    for file in re.findall(r"!\[[^\]]+\]\(([^)]+\.svg)\)", page.read_text())}
        for file, expected in figures().items():
            with self.subTest(figure=file.name):
                self.assertIn(file, embedded)
                self.assertEqual(file.read_text(), expected, "Run python3 tools/doc_figures.py")
                root = ET.fromstring(expected)
                self.assertTrue(root.findtext("{*}title"))
                self.assertTrue(root.findtext("{*}desc"))

    def test_visual_guide(self):
        guide = ROOT / "docs/README.md"
        for path in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", guide.read_text()):
            self.assertTrue((guide.parent / path).is_file(), path)
