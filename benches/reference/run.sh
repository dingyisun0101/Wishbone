#!/usr/bin/env bash
# Run from Wishbone with an existing CPU and memory ceiling.
set -euo pipefail
source_repo=$1
work=$2
executable=$3
dest=$4
rev=fae0eb8f5161e800924a5bd03590b85c18ebd2d4
mkdir -p "$work/src/bin" "$dest"
git -C "$source_repo" archive "$rev" Cargo.lock Cargo.toml benches docs/PAIRING.md src vendor crates tests examples README.md LICENSE | tar -x -C "$work"
cp benches/reference/pip.rs "$work/src/bin/wishbone_reference.rs"
cargo run --manifest-path "$work/Cargo.toml" --locked --offline --release --bin wishbone_reference -- "$work/expected.bin" >"$dest/reference.csv"
sha256sum "$work/expected.bin" >"$dest/trajectory.sha256"
for workers in 1 6 12; do
    "$executable" "$work/expected.bin" "$workers" >"$dest/replay-$workers.csv" 2>"$dest/replay-$workers.log"
done
