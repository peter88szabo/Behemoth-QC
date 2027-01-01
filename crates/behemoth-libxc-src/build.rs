//! Build the bundled Libxc source without fetching anything during compilation.
fn main() {
    let source = std::path::Path::new("upstream");

    let install = cmake::Config::new(source)
        .define("BUILD_SHARED_LIBS", "OFF")
        // Excited-state Hessians differentiate the TDDFT kernel twice.
        // Check each functional’s actual capabilities again at runtime.
        .define("MAXORDER", "4")
        .define("ENABLE_FORTRAN", "OFF")
        .define("ENABLE_PYTHON", "OFF")
        .define("BUILD_TESTING", "OFF")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .build();

    // Make the installed headers and archive location available to downstream
    // build scripts via DEP_XC_ROOT.
    println!("cargo:root={}", install.display());
    for subdir in ["lib", "lib64"] {
        println!(
            "cargo:rustc-link-search=native={}",
            install.join(subdir).display()
        );
    }
    println!("cargo:rustc-link-lib=static=xc");
    if std::env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        println!("cargo:rustc-link-lib=m");
    }
    println!("cargo:rerun-if-changed=upstream");
}
