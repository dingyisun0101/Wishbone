//! Compile the measurement controls only for a deliberately instrumented build.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(wishbone_measure)");
    println!("cargo:rerun-if-env-changed=WISHBONE_MEASURE");
    if std::env::var("WISHBONE_MEASURE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=wishbone_measure");
    }
}
