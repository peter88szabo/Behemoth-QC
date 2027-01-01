//! Build the bundled scalar ECP engine and exception-safe C interface offline.
fn main() {
    let install = cmake::Config::new("native")
        .profile("Release")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .build();
    println!("cargo:root={}", install.display());
    for subdir in ["lib", "lib64"] {
        println!(
            "cargo:rustc-link-search=native={}",
            install.join(subdir).display()
        );
    }
    println!("cargo:rustc-link-lib=static=behemoth_ecp");
    println!("cargo:rustc-link-lib=static=ecpint");
    let target = std::env::var("TARGET").unwrap();
    if target.contains("apple") || target.contains("freebsd") {
        println!("cargo:rustc-link-lib=c++");
    } else if !target.contains("msvc") {
        println!("cargo:rustc-link-lib=stdc++");
    }
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-changed=upstream");
}
