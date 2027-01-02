"""Compile the Rust shown in user guides and run it in isolated doctest processes."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from user_docs import CRATES, ROOT


def examples(hardware):
    gpu_examples = {ROOT / "docs/readme/cuda" / name for name in ("setup.md", "realtime.md")}
    for path in gpu_examples:
        if not path.is_file():
            raise ValueError(f"Missing placement example: {path}")
    for base in CRATES:
        for path in [base / "README.md", *sorted((base / "docs/readme").rglob("*.md"))]:
            if path.name == "crates.md":  # Generated copies are checked by user_docs.py.
                continue
            blocks = re.findall(r"^```rust\n(.*?)^```$", path.read_text(), re.M | re.S)
            if path in gpu_examples:
                if not blocks:
                    raise ValueError("Expected a runnable GPU placement example")
                if not hardware:
                    continue
            if path == ROOT / "docs/readme/result-in.md":
                fixture = Path(__file__).with_name("result_in.rs.in").read_text()
                slots = r"// fragment (\d+)$"
                if re.findall(slots, fixture, re.M) != list(map(str, range(1, len(blocks) + 1))):
                    raise ValueError("Update the result_in fixture to match the memo fragments")
                blocks = [re.sub(slots, lambda m: blocks[int(m[1]) - 1], fixture, flags=re.M)]
            for i, code in enumerate(blocks):
                name = re.sub(r"\W", "_", str(path.relative_to(ROOT))).lower()
                yield f'#[doc = r###"```rust,standalone_crate\n{code}```"###]\npub mod {name}_{i} {{}}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true", help="include the examples that require a GPU")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    target.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        project = Path(tmp)
        (project / "Cargo.toml").write_text(f"""[workspace]
[package]
name = "wishbone-memos"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
# The README includes a prepared CPU filter alongside the ordinary examples.
wishbone = {{ path = {json.dumps(str(ROOT))}, features = ["realtime"] }}
wishbone-physics = {{ path = {json.dumps(str(ROOT / 'physics'))} }}

[features]
cuda = ["wishbone-physics/cuda"]
""")
        lock = (ROOT / "Cargo.lock").read_text()
        (project / "Cargo.lock").write_text(lock + """
[[package]]
name = "wishbone-memos"
version = "0.0.0"
dependencies = ["wishbone", "wishbone-physics"]
""")
        (project / "src").mkdir()
        (project / "src/lib.rs").write_text("\n".join(examples(args.hardware)))
        cmd = ["cargo", "test", "--doc", "--locked", "--target-dir", str(target)]
        if args.offline:
            cmd.append("--offline")
        if args.hardware:
            cmd.extend(["--features", "cuda"])
        subprocess.run([*cmd, "--", "--test-threads=1"], cwd=project, check=True)


if __name__ == "__main__":
    main()
