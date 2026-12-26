# Builds the two meters into the folder given: setup.sh DIR. Needs git, g++ and cargo.
set -e
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1"; cd "$1"
# HarfBuzz from the week with the strictest allowance (November 2026)
[ -d harfbuzz ] || { git init -q harfbuzz; (cd harfbuzz; git fetch -q --depth 1 https://github.com/harfbuzz/harfbuzz 8bbc501274847aa1178634460177861ba3e6701b; git checkout -q FETCH_HEAD; cd src; python3 "$here/patch_harfbuzz.py"); }
g++ -O2 -Iharfbuzz/src -DHB_NO_MT -o meter "$here/meter.cc"
mkdir -p hrx/src; cp "$here/main.rs" hrx/src/
[ -d hrx/crate ] || { curl -sL https://static.crates.io/crates/harfrust/harfrust-0.16.2.crate | tar xz -C hrx; mv hrx/harfrust-0.16.2 hrx/crate; (cd hrx/crate; python3 "$here/patch_harfrust.py"); }
printf '[package]\nname = "hrx"\nversion = "0.1.0"\nedition = "2024"\n[dependencies]\nharfrust = { path = "crate" }\n[workspace]\n' > hrx/Cargo.toml
(cd hrx; cargo build --release 2>&1 | tail -1)
