//! Exercise the archive through its public C interface from a separate Cargo target.
extern crate behemoth_libxc_src as _;
use std::ffi::c_void;

unsafe extern "C" {
    fn xc_version(major: *mut i32, minor: *mut i32, micro: *mut i32);
    fn xc_func_alloc() -> *mut c_void;
    fn xc_func_init(p: *mut c_void, functional: i32, nspin: i32) -> i32;
    fn xc_lda_exc(p: *const c_void, np: usize, rho: *const f64, zk: *mut f64);
    fn xc_lda_lxc(p: *const c_void, np: usize, rho: *const f64, fourth: *mut f64);
    fn xc_func_end(p: *mut c_void);
    fn xc_func_free(p: *mut c_void);
}

#[test]
fn pinned_lda_exchange_includes_fourth_derivative() {
    let (mut major, mut minor, mut patch) = (0, 0, 0);
    let density = 0.5_f64;
    let (mut per_particle, mut fourth) = (f64::NAN, f64::NAN);
    // SAFETY: unpolarized LDA exchange uses one scalar per point for each
    // requested output. The handle is initialized and released exactly once.
    unsafe {
        xc_version(&mut major, &mut minor, &mut patch);
        let xc = xc_func_alloc();
        assert!(!xc.is_null());
        assert_eq!(xc_func_init(xc, 1, 1), 0);
        xc_lda_exc(xc, 1, &density, &mut per_particle);
        xc_lda_lxc(xc, 1, &density, &mut fourth);
        xc_func_end(xc);
        xc_func_free(xc);
    }
    assert_eq!((major, minor, patch), (7, 1, 2));
    // The energy per volume is -C n^(4/3). Libxc returns the energy per
    // particle and the fourth density derivative of the energy per volume.
    let c = 0.75 * (3.0 / std::f64::consts::PI).cbrt();
    assert!((per_particle + c * density.cbrt()).abs() < 1e-12);
    assert!((fourth + (40.0 / 81.0) * c * density.powf(-8.0 / 3.0)).abs() < 1e-11);
}
