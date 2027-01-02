"""Render the physics API and check the method-to-scenario assignments."""
import argparse
import csv
import catalog_csv
from pathlib import Path
from api_catalog import ROOT, read_page, text, members, public_item, format_calls, rust_signature

PKG = ROOT / "physics"
TARGET = PKG / "docs" / "catalog.md"
# Every method has at least one checked and timed scenario. Fields and variants
# are part of type declarations. Trait methods are documented by Wishbone.
COVERAGE = {
    "mechanical": {
        "Motion": "new particles kick drift bounded radial_totals kinetic replacement",
        "Network": "new totals", "Window": "new contains", "PairValue": "force_shifted",
        "RadialLaw": "evaluate", "Mass": "new", "Stiffness": "new",
    },
    "integrators": {
        "TimeStep": "new value", "Stiffness": "value", "Mass": "value",
        "Motion": "advance clock", "SpringChain": "totals",
    },
    "stochastic": {
        "Bath": "velocity_step", "BathStep": "velocity", "ThermalEnergy": "new value",
        "FrictionRate": "new value", "Motion": "initialized thermalized checkpoint restore",
    },
    "network": {
        "Network": "bonds after_crossings resolve trial checkpoint restore",
        "Changes": "impulses", "Motion": "impulses",
    },
    "fields": {"ChainState": "new advance fields clock energy impulses checkpoint restore"},
    "discrete": {"Threshold": "new advance fields checkpoint restore",
                 "Categorical": "new population clock checkpoint restore"},
}


def shared_api(doc, rows):
    """Resolve the re-exported numerical vocabulary and state operations."""
    with (ROOT / "docs/catalog/api.csv").open(encoding="utf-8", newline="") as stream:
        numerical = list(csv.DictReader(stream))
    rows.append(catalog_csv.row("reexport", "wishbone_physics::wishbone", "wishbone",
                                brief="Access the numerical library and the shared runtime."))
    prelude = read_page(doc / "prelude/index.html")
    for dt in prelude.select("dl.reexports > dt"):
        name = text(dt.find("a"))
        rows.append(catalog_csv.row("reexport", "wishbone_physics::prelude::" + name,
                                    "wishbone_physics::" + name))
    # Rustdoc inlines the wildcard prelude, omitting some re-exported variants.
    for entry in numerical:
        path = entry["path"]
        if (entry["kind"] != "impl" and path.startswith("wishbone::prelude::")
                and path.count("::") == 2):
            rows.append(catalog_csv.row("reexport", path.replace("wishbone::", "wishbone_physics::", 1),
                                        path, brief=entry["description"]))
        elif path in {"wishbone::types::Calculation::sweep", "wishbone::types::Calculation::transition"}:
            model = "Categorical" if path.endswith("::sweep") else "a physical state"
            rows.append(catalog_csv.row("method", "wishbone_physics::" + path, entry["declaration"],
                                        entry["receiver_bounds"],
                                        f"Use after result_in on {model}. " + entry["description"]))


def generate(doc, rows):
    shared_api(doc, rows)
    checks = {(ty, m): case for case, group in COVERAGE.items()
              for ty, methods in group.items() for m in methods.split()}
    count = len(checks)
    for file in ["tests/models.rs", "benches/models.rs"]:
        driver = (PKG / file).read_text()
        for case in COVERAGE:
            if "scenarios::" + case not in driver:
                raise ValueError(f"{file} omits {case}")
    todo = [doc]
    items = {}
    while todo:
        directory = todo.pop()
        for dt in read_page(directory / "index.html").select("dl.item-table:not(.reexports) > dt"):
            a = dt.find("a", href=True)
            name = text(a)
            path = directory / a["href"]
            if "mod" in a["class"]:
                if name != "prelude":
                    todo.append(path.parent)
                continue
            qualified = "::".join(("wishbone_physics", *directory.relative_to(doc).parts, name))
            main, contents = public_item(path)
            declaration = contents[1].removeprefix("```text\n").removesuffix("\n```")
            rows.append(catalog_csv.row(path.name.split(".")[0], qualified, declaration, brief=contents[0]))
            for member in main.select('section.variant[id], .structfield[id^="structfield."]'):
                kind, field = member["id"].split(".", 1)
                label = next((line.partition(" — ")[2] for line in contents[2:]
                              if line.startswith(f"- `{field}` — ")), "")
                sig = text(member.select_one(".code-header") or member).lstrip("§")
                rows.append(catalog_csv.row(kind, qualified + "::" + field, sig,
                                             brief=label or contents[0]))
            for node in main.select("#trait-implementations-list section.impl > h3"):
                rows.append(catalog_csv.row("impl", qualified, rust_signature(node)))
            calls = []
            for method, header, sig, description in members(main):
                case = checks.pop((name, method), None)
                if case is None:
                    raise ValueError(f"Add a checked and timed scenario for {qualified}::{method}")
                rows.append(catalog_csv.row("method", qualified + "::" + method, sig, header, description))
                calls.append((header, sig, (description + f" Checked in `{case}`.").strip()))
            items[qualified] = [f"## {name}", "", f"`{qualified}`", "",
                                *contents, *format_calls(calls), ""]
    if checks:
        raise ValueError(f"Unknown methods {sorted(checks)}")
    lines = ["<!-- Generated by tools/physics_catalog.py -->", "# Wishbone Physics API", "",
             "[CSV catalog](catalog.csv) · [Reading guide](../README.md#reading-the-api-catalog)", "",
             f"{len(items)} model declarations and {count} methods. "
             "Import common types from `wishbone_physics::prelude`. "
             "The `wishbone_physics::wishbone` re-export provides the complete numerical library.",
             "", "Use [`transition` and `sweep`](../../docs/catalog/types.md#calculation) "
             "after `result_in`. See the [ordered categorical sweep](readme/discrete.md#sequential-sweeps). "
             "The CSV includes shared prelude imports and these two numerical methods.",
             "", "Each named scenario runs in the [test suite](../tests/models.rs) and "
             "[benchmark](../benches/models.rs). Timings cover the complete scenario.", ""]
    for name in sorted(items):
        short = name.split("::")[-1]
        lines.append(f"- [{short}](#{short.lower()})")
    lines.append("")
    for name in sorted(items):
        lines.extend(items[name])
    print(f"{len(items)} model declarations, {count} methods, {len(COVERAGE)} scenarios")
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc", type=Path, default=ROOT / "target/doc/wishbone_physics")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = []
    output = generate(args.doc, rows)
    catalog_csv.emit(TARGET.with_suffix(".csv"), rows, args.check)
    if args.check:
        if TARGET.read_text() != output:
            raise SystemExit(f"Regenerate {TARGET}")
    else:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        TARGET.write_text(output)
