//! Compile the optional header-only solver. Native chemistry libraries have
//! their own Cargo build scripts and are selected through the package features.
fn main() {
    // When the optional solver is off, the default package-wide file scan
    // would rebuild the engine for changes to documentation or examples.
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "hermitian-toeplitz")]
    build_hermitian_toeplitz();
}

/// Compile the header-only solver in a single C++20 translation unit. Its
/// debug-only printers use <format>, which some C++20 libraries still lack.
/// The bridge checks inputs and reports failures even with NDEBUG defined.
#[cfg(feature = "hermitian-toeplitz")]
fn build_hermitian_toeplitz() {
    let include = "third_party/HermitianToeplitz/cpp/include";
    let source = "native/hermitian_toeplitz/bridge.cpp";
    println!("cargo:rerun-if-changed={include}");
    println!("cargo:rerun-if-changed={source}");
    let mut build = cc::Build::new();
    build.cpp(true).std("c++20").define("NDEBUG", None);
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc");
    }
    build
        .include(include)
        .file(source)
        .compile("behemoth_toeplitz");
}
