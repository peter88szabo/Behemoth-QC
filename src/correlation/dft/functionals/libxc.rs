//! Access to the vendored LibXC exchange-correlation functional library.
//!
//! LibXC is a large, independently validated collection of functionals. This
//! module exposes them through the same `LdaFunctional`, `GgaFunctional`, and
//! tau-dependent `MggaFunctional`
//! traits that Behemoth's own built-in functionals implement, so the molecular
//! grid, AO evaluation, exchange-correlation integrator, and self-consistent
//! driver all work with a LibXC functional without any change: only the
//! functional object differs.
//!
//! Functionals are selected by their LibXC name, which keeps exchange and
//! correlation independently addressable. `gga_x_pbe` and `gga_c_pbe` are
//! separate functionals that can be requested, evaluated, and studied on
//! their own, or combined, exactly as the underlying library indexes them.
//!
//! # Conventions
//!
//! LibXC reports the energy *per particle*, while both Behemoth traits define
//! `energy_density` as energy *per unit volume*, so every value crossing this
//! boundary is multiplied by the total density. LibXC's `vrho` and `vsigma`
//! are already derivatives of the energy per volume and therefore map across
//! unchanged.
//!
//! # Availability
//!
//! This module exists only when the `libxc` Cargo feature is enabled, which it
//! is by default. The `behemoth-libxc-src` dependency compiles and statically
//! links the pinned C library. No system Libxc installation is required.

// Pull in the native archive for the FFI symbols declared below.
extern crate behemoth_libxc_src as _;

mod lda_lxc;
mod lxc;
mod mgga_lxc;
mod spin_lxc;
pub(crate) use spin_lxc::{spin_index, SpinHigher};

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};

use anyhow::{bail, Result};

use super::gga::{
    GgaFunctional, GgaKernelFunctional, GgaOutput, GgaThirdDerivativeFunctional,
    RestrictedGgaKernelOutput, RestrictedGgaThirdDerivativeOutput, SpinGgaKernelOutput,
    SpinGgaThirdDerivativeOutput,
};
use super::lda::{
    LdaFunctional, LdaKernelFunctional, LdaKernelOutput, LdaOutput,
    LdaThirdDerivativeFunctional, LdaThirdDerivativeOutput,
};
use super::mgga::{
    MggaFunctional, MggaKernelFunctional, MggaKernelOutput, MggaOutput,
    MggaThirdDerivativeFunctional, MggaThirdDerivativeOutput, RestrictedMggaKernelOutput,
    RestrictedMggaThirdDerivativeOutput,
};

#[allow(non_camel_case_types)]
mod ffi {
    use std::os::raw::{c_char, c_int, c_void};

    pub const XC_UNPOLARIZED: c_int = 1;
    pub const XC_POLARIZED: c_int = 2;
    pub const XC_FAMILY_LDA: c_int = 1;
    pub const XC_FAMILY_GGA: c_int = 2;
    pub const XC_FAMILY_MGGA: c_int = 4;
    pub const XC_FAMILY_HYB_GGA: c_int = 32;
    pub const XC_FAMILY_HYB_MGGA: c_int = 64;
    pub const XC_EXCHANGE: c_int = 0;
    pub const XC_CORRELATION: c_int = 1;
    pub const XC_EXCHANGE_CORRELATION: c_int = 2;
    pub const XC_FLAGS_HAVE_EXC: c_int = 1 << 0;
    pub const XC_FLAGS_HAVE_VXC: c_int = 1 << 1;
    pub const XC_FLAGS_HAVE_FXC: c_int = 1 << 2;
    pub const XC_FLAGS_HAVE_KXC: c_int = 1 << 3;
    pub const XC_FLAGS_HAVE_LXC: c_int = 1 << 4;
    pub const XC_FLAGS_HYB_CAM: c_int = 1 << 8;
    pub const XC_FLAGS_HYB_CAMY: c_int = 1 << 9;
    pub const XC_FLAGS_VV10: c_int = 1 << 10;
    pub const XC_FLAGS_HYB_LC: c_int = 1 << 11;
    pub const XC_FLAGS_HYB_LCY: c_int = 1 << 12;
    pub const XC_FLAGS_NEEDS_LAPLACIAN: c_int = 1 << 15;
    pub const XC_FLAGS_NEEDS_TAU: c_int = 1 << 16;

    /// Opaque stand-in for LibXC's `xc_func_type`.
    ///
    /// The real struct is public in the C header, but it is only ever
    /// allocated and released through LibXC's own functions here, so its
    /// layout is deliberately not mirrored: doing so would silently couple
    /// this binding to a specific LibXC version.
    #[repr(C)]
    pub struct xc_func_type {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn xc_functional_get_number(name: *const c_char) -> c_int;
        pub fn xc_func_alloc() -> *mut xc_func_type;
        pub fn xc_func_init(p: *mut xc_func_type, functional: c_int, nspin: c_int) -> c_int;
        pub fn xc_func_end(p: *mut xc_func_type);
        pub fn xc_func_free(p: *mut xc_func_type);
        pub fn xc_func_get_info(p: *const xc_func_type) -> *const c_void;
        pub fn xc_func_info_get_family(info: *const c_void) -> c_int;
        pub fn xc_func_info_get_kind(info: *const c_void) -> c_int;
        pub fn xc_func_info_get_flags(info: *const c_void) -> c_int;
        pub fn xc_hyb_exx_coef(p: *const xc_func_type) -> f64;
        pub fn xc_nlc_coef(p: *const xc_func_type, b: *mut f64, c: *mut f64);
        pub fn xc_func_set_ext_params_name(p: *mut xc_func_type, name: *const c_char, par: f64);
        pub fn xc_hyb_cam_coef(
            p: *const xc_func_type,
            omega: *mut f64,
            alpha: *mut f64,
            beta: *mut f64,
        );
        pub fn xc_lda_exc_vxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            zk: *mut f64,
            vrho: *mut f64,
        );
        pub fn xc_lda_fxc(p: *const xc_func_type, np: usize, rho: *const f64, v2rho2: *mut f64);
        pub fn xc_gga_exc_vxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            zk: *mut f64,
            vrho: *mut f64,
            vsigma: *mut f64,
        );
        pub fn xc_lda_kxc(p: *const xc_func_type, np: usize, rho: *const f64, v3rho3: *mut f64);
        pub fn xc_lda_lxc(p: *const xc_func_type, np: usize, rho: *const f64, v4rho4: *mut f64);
        pub fn xc_gga_lxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            v4rho4: *mut f64,
            v4rho3sigma: *mut f64,
            v4rho2sigma2: *mut f64,
            v4rhosigma3: *mut f64,
            v4sigma4: *mut f64,
        );
        pub fn xc_gga_kxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            v3rho3: *mut f64,
            v3rho2sigma: *mut f64,
            v3rhosigma2: *mut f64,
            v3sigma3: *mut f64,
        );
        pub fn xc_gga_fxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            v2rho2: *mut f64,
            v2rhosigma: *mut f64,
            v2sigma2: *mut f64,
        );
        #[allow(clippy::too_many_arguments)]
        pub fn xc_mgga_lxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            lapl: *const f64,
            tau: *const f64,
            v4rho4: *mut f64,
            v4rho3sigma: *mut f64,
            v4rho3lapl: *mut f64,
            v4rho3tau: *mut f64,
            v4rho2sigma2: *mut f64,
            v4rho2sigmalapl: *mut f64,
            v4rho2sigmatau: *mut f64,
            v4rho2lapl2: *mut f64,
            v4rho2lapltau: *mut f64,
            v4rho2tau2: *mut f64,
            v4rhosigma3: *mut f64,
            v4rhosigma2lapl: *mut f64,
            v4rhosigma2tau: *mut f64,
            v4rhosigmalapl2: *mut f64,
            v4rhosigmalapltau: *mut f64,
            v4rhosigmatau2: *mut f64,
            v4rholapl3: *mut f64,
            v4rholapl2tau: *mut f64,
            v4rholapltau2: *mut f64,
            v4rhotau3: *mut f64,
            v4sigma4: *mut f64,
            v4sigma3lapl: *mut f64,
            v4sigma3tau: *mut f64,
            v4sigma2lapl2: *mut f64,
            v4sigma2lapltau: *mut f64,
            v4sigma2tau2: *mut f64,
            v4sigmalapl3: *mut f64,
            v4sigmalapl2tau: *mut f64,
            v4sigmalapltau2: *mut f64,
            v4sigmatau3: *mut f64,
            v4lapl4: *mut f64,
            v4lapl3tau: *mut f64,
            v4lapl2tau2: *mut f64,
            v4lapltau3: *mut f64,
            v4tau4: *mut f64,
        );
        #[allow(clippy::too_many_arguments)]
        pub fn xc_mgga_kxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            lapl: *const f64,
            tau: *const f64,
            v3rho3: *mut f64,
            v3rho2sigma: *mut f64,
            v3rho2lapl: *mut f64,
            v3rho2tau: *mut f64,
            v3rhosigma2: *mut f64,
            v3rhosigmalapl: *mut f64,
            v3rhosigmatau: *mut f64,
            v3rholapl2: *mut f64,
            v3rholapltau: *mut f64,
            v3rhotau2: *mut f64,
            v3sigma3: *mut f64,
            v3sigma2lapl: *mut f64,
            v3sigma2tau: *mut f64,
            v3sigmalapl2: *mut f64,
            v3sigmalapltau: *mut f64,
            v3sigmatau2: *mut f64,
            v3lapl3: *mut f64,
            v3lapl2tau: *mut f64,
            v3lapltau2: *mut f64,
            v3tau3: *mut f64,
        );

        #[allow(clippy::too_many_arguments)]
        pub fn xc_mgga_fxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            lapl: *const f64,
            tau: *const f64,
            v2rho2: *mut f64,
            v2rhosigma: *mut f64,
            v2rholapl: *mut f64,
            v2rhotau: *mut f64,
            v2sigma2: *mut f64,
            v2sigmalapl: *mut f64,
            v2sigmatau: *mut f64,
            v2lapl2: *mut f64,
            v2lapltau: *mut f64,
            v2tau2: *mut f64,
        );

        pub fn xc_mgga_exc_vxc(
            p: *const xc_func_type,
            np: usize,
            rho: *const f64,
            sigma: *const f64,
            lapl: *const f64,
            tau: *const f64,
            zk: *mut f64,
            vrho: *mut f64,
            vsigma: *mut f64,
            vlapl: *mut f64,
            vtau: *mut f64,
        );
    }
}

/// Owned, initialized LibXC functional handle.
///
/// Kept private so no caller can observe a partially initialized or already
/// released handle. Evaluation only ever takes a shared reference, and LibXC
/// treats the functional as read-only during evaluation, which is what makes
/// sharing one functional across grid workers sound.
struct FunctionalHandle {
    pointer: *mut ffi::xc_func_type,
}

impl FunctionalHandle {
    fn new(number: c_int) -> Result<Self> {
        Self::with_spin(number, ffi::XC_POLARIZED)
    }

    fn with_spin(number: c_int, nspin: c_int) -> Result<Self> {
        // Safety: `xc_func_alloc` either returns a valid allocation or null,
        // and the result is checked before any other call uses it.
        let pointer = unsafe { ffi::xc_func_alloc() };
        if pointer.is_null() {
            bail!("LibXC could not allocate a functional");
        }
        // Safety: `pointer` is a fresh, non-null allocation from LibXC's own
        // allocator, which is exactly what `xc_func_init` expects.
        let status = unsafe { ffi::xc_func_init(pointer, number, nspin) };
        if status != 0 {
            // Safety: initialization failed, so only the allocation itself is
            // released; `xc_func_end` must not run on an uninitialized handle.
            unsafe { ffi::xc_func_free(pointer) };
            bail!("LibXC failed to initialize functional number {number} (status {status})");
        }
        Ok(Self { pointer })
    }

    fn family(&self) -> c_int {
        // Safety: the handle is initialized for as long as `self` exists, and
        // both calls only read from it.
        unsafe {
            let info = ffi::xc_func_get_info(self.pointer);
            ffi::xc_func_info_get_family(info)
        }
    }

    fn kind(&self) -> c_int {
        // Safety: same as `family` above.
        unsafe {
            let info = ffi::xc_func_get_info(self.pointer);
            ffi::xc_func_info_get_kind(info)
        }
    }

    fn flags(&self) -> c_int {
        // Safety: same lifetime and read-only guarantees as `family`.
        unsafe {
            let info = ffi::xc_func_get_info(self.pointer);
            ffi::xc_func_info_get_flags(info)
        }
    }

    fn exact_exchange_fraction(&self) -> f64 {
        // Safety: this query only reads the initialized LibXC handle.
        unsafe { ffi::xc_hyb_exx_coef(self.pointer) }
    }

    /// Overrides one of LibXC's named "external parameters" for this
    /// functional (e.g. `_kappa`, `_mu` on `gga_x_pbe`; `_beta` on
    /// `gga_c_pbe`), leaving every other parameter at whatever LibXC
    /// initialized it to.
    ///
    /// Used to build the PBE reparametrization PBEh-3c requires (Grimme,
    /// Brandenburg, Bannwarth, Hansen, J. Chem. Phys. 143, 054107 (2015)):
    /// LibXC has no dedicated `PBEH_3C` functional the way it does for
    /// B97-3c, but `gga_x_pbe.c`/`gga_c_pbe.c` do expose exactly the
    /// parameters that paper's Eq. (7) and Table II modify as named
    /// ext_params, so no new numerical code was needed -- only this binding.
    fn set_ext_param(&mut self, name: &str, value: f64) -> Result<()> {
        let cname = CString::new(name)
            .map_err(|_| anyhow::anyhow!("ext_param name `{name}` contains a NUL byte"))?;
        // Safety: `self.pointer` is a valid, initialized LibXC handle for as
        // long as `self` exists, and LibXC copies `cname`'s bytes internally
        // during the call rather than retaining the pointer.
        unsafe {
            ffi::xc_func_set_ext_params_name(self.pointer, cname.as_ptr(), value);
        }
        Ok(())
    }

    fn cam_coefficients(&self) -> (f64, f64, f64) {
        let mut omega = 0.0;
        let mut alpha = 0.0;
        let mut beta = 0.0;
        // Safety: LibXC writes one value to each valid output pointer and only
        // reads the initialized functional handle.
        unsafe {
            ffi::xc_hyb_cam_coef(self.pointer, &mut omega, &mut alpha, &mut beta);
        }
        (omega, alpha, beta)
    }

    /// Read the VV10 damping/gap coefficients from the initialized functional.
    /// LibXC supplies metadata and the semilocal part, not the double integral.
    fn vv10_parameters(&self) -> Result<Option<crate::correlation::dft::vv10::Vv10Parameters>> {
        if self.flags() & ffi::XC_FLAGS_VV10 == 0 { return Ok(None); }
        let (mut b, mut c) = (0.0, 0.0);
        // Safety: the functional is initialized and both output pointers live
        // for the call; LibXC writes one double to each and retains neither.
        unsafe { ffi::xc_nlc_coef(self.pointer, &mut b, &mut c); }
        let result = crate::correlation::dft::vv10::Vv10Parameters { b, c };
        result.validate()?;
        Ok(Some(result))
    }
}

/// Which part of the exchange-correlation energy a LibXC functional supplies.
///
/// A complete method needs an exchange contribution and a correlation
/// contribution; `Complete` already provides both by itself (LibXC calls
/// this kind "exchange-correlation" when a functional cannot be split into
/// separate exchange and correlation pieces, for example most of the
/// `gga_xc_*` family).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibxcFunctionalRole {
    Exchange,
    Correlation,
    Complete,
}

impl LibxcFunctionalRole {
    fn from_ffi_kind(kind: c_int) -> Result<Self> {
        match kind {
            ffi::XC_EXCHANGE => Ok(Self::Exchange),
            ffi::XC_CORRELATION => Ok(Self::Correlation),
            ffi::XC_EXCHANGE_CORRELATION => Ok(Self::Complete),
            other => bail!("LibXC functional has an unrecognized kind ({other}); expected exchange, correlation, or exchange-correlation"),
        }
    }

    fn supplies_exchange(self) -> bool {
        matches!(self, Self::Exchange | Self::Complete)
    }

    fn supplies_correlation(self) -> bool {
        matches!(self, Self::Correlation | Self::Complete)
    }
}

impl Drop for FunctionalHandle {
    fn drop(&mut self) {
        // Safety: the handle was successfully initialized in `new` and has not
        // been released before, because only `Drop` releases it and it runs
        // exactly once.
        unsafe {
            ffi::xc_func_end(self.pointer);
            ffi::xc_func_free(self.pointer);
        }
    }
}

// Safety: `FunctionalHandle` owns its allocation exclusively, and every
// evaluation entry point takes `&self` and passes the pointer to LibXC as a
// `const` argument. LibXC does not mutate the functional while evaluating, so
// concurrent shared use from several grid workers is sound.
unsafe impl Send for FunctionalHandle {}
unsafe impl Sync for FunctionalHandle {}

/// Resolves a LibXC functional name such as `gga_x_pbe` to its number.
fn functional_number(name: &str) -> Result<c_int> {
    let lowercase = name.to_ascii_lowercase();
    let c_name = CString::new(lowercase.as_str())
        .map_err(|_| anyhow::anyhow!("LibXC functional name must not contain a null byte"))?;
    // Safety: `c_name` is a valid, null-terminated C string that outlives the
    // call, and LibXC only reads from it.
    let number = unsafe { ffi::xc_functional_get_number(c_name.as_ptr() as *const c_char) };
    if number < 0 {
        bail!("`{name}` is not a functional known to LibXC");
    }
    Ok(number)
}

/// Leaks a functional's name so it can satisfy the traits' `&'static str`.
///
/// A functional is constructed a handful of times per calculation at most, and
/// the same name reuses nothing, so the bounded one-time leak is the simplest
/// way to bridge a runtime-chosen name to the static label the trait requires.
fn static_name(name: &str) -> &'static str {
    Box::leak(name.to_ascii_lowercase().into_boxed_str())
}

/// A LibXC functional of the local-density family.
pub struct LibxcLda {
    handle: FunctionalHandle,
    number: c_int,
    name: &'static str,
    role: LibxcFunctionalRole,
}

impl LibxcLda {
    /// Looks up an LDA-family functional by its LibXC name, for example
    /// `lda_x` or `lda_c_vwn`.
    pub fn new(name: &str) -> Result<Self> {
        let number = functional_number(name)?;
        let handle = FunctionalHandle::new(number)?;
        if handle.family() != ffi::XC_FAMILY_LDA {
            bail!(
                "`{name}` is not an LDA-family functional; use the constructor matching its own family"
            );
        }
        let role = LibxcFunctionalRole::from_ffi_kind(handle.kind())?;
        Ok(Self {
            handle,
            number,
            name: static_name(name),
            role,
        })
    }

    pub fn role(&self) -> LibxcFunctionalRole {
        self.role
    }

    /// Whether this functional advertises analytical second density
    /// derivatives through LibXC.
    pub fn supports_fxc(&self) -> bool {
        self.handle.flags() & ffi::XC_FLAGS_HAVE_FXC != 0
    }

    /// Whether LibXC provides analytic **third** derivatives for this
    /// functional.
    ///
    /// Not every functional implements them. The excited-state gradient needs
    /// them (Furche Eq. 21 contains `g_xc = d^3 E_xc / d rho^3`), so a
    /// functional without them cannot be used there -- and must say so rather
    /// than return zeros, which would give a gradient that looks plausible
    /// and is wrong.
    pub fn supports_kxc(&self) -> bool {
        self.handle.flags() & ffi::XC_FLAGS_HAVE_KXC != 0
    }

    /// Third derivatives with respect to the spin densities.
    ///
    /// LibXC packs the polarized `v3rho3` as the four independent components
    /// per point, in the order
    /// `[aaa, aab, abb, bbb]`.
    pub fn third_derivatives(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [[f64; 4]],
    ) -> Result<()> {
        if !self.supports_kxc() {
            bail!(
                "LibXC functional `{}` does not provide analytical LDA third derivatives, which \
                 excited-state gradients require",
                self.name
            );
        }
        if rho_alpha.len() != output.len() || rho_beta.len() != output.len() {
            bail!("LDA third-derivative buffers have inconsistent lengths");
        }
        let points = output.len();
        if points == 0 {
            return Ok(());
        }
        let mut rho = vec![0.0; 2 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
        }
        let mut third = vec![0.0; 4 * points];
        // Safety: the initialized polarized handle and both buffers follow
        // LibXC's documented `xc_lda_kxc` sizes and outlive the call.
        unsafe {
            ffi::xc_lda_kxc(self.handle.pointer, points, rho.as_ptr(), third.as_mut_ptr());
        }
        for (point, slot) in output.iter_mut().enumerate() {
            slot.copy_from_slice(&third[4 * point..4 * point + 4]);
        }
        Ok(())
    }
}

impl std::fmt::Debug for LibxcLda {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LibxcLda")
            .field("name", &self.name)
            .field("number", &self.number)
            .finish()
    }
}

impl Clone for LibxcLda {
    fn clone(&self) -> Self {
        Self {
            handle: FunctionalHandle::new(self.number)
                .expect("re-initializing an already validated LibXC functional cannot fail"),
            number: self.number,
            name: self.name,
            role: self.role,
        }
    }
}

impl LdaFunctional for LibxcLda {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        let mut output = [LdaOutput::default()];
        self.evaluate_batch(&[rho_alpha], &[rho_beta], &mut output);
        output[0]
    }

    fn evaluate_batch(&self, rho_alpha: &[f64], rho_beta: &[f64], output: &mut [LdaOutput]) {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        let points = output.len();
        if points == 0 {
            return;
        }

        let mut rho = vec![0.0; 2 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
        }
        let mut energy_per_particle = vec![0.0; points];
        let mut potential = vec![0.0; 2 * points];

        // Safety: every buffer is sized exactly as LibXC documents for a
        // spin-polarized LDA evaluation of `points` points, and all of them
        // outlive the call.
        unsafe {
            ffi::xc_lda_exc_vxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                energy_per_particle.as_mut_ptr(),
                potential.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let total_density = rho[2 * point] + rho[2 * point + 1];
            output[point] = LdaOutput {
                energy_density: energy_per_particle[point] * total_density,
                potential_alpha: potential[2 * point],
                potential_beta: potential[2 * point + 1],
            };
        }
    }
}

impl LdaKernelFunctional for LibxcLda {
    fn evaluate_kernel(&self, rho_alpha: f64, rho_beta: f64) -> Result<LdaKernelOutput> {
        let mut output = [LdaKernelOutput::default()];
        self.evaluate_kernel_batch(&[rho_alpha], &[rho_beta], &mut output)?;
        Ok(output[0])
    }

    fn evaluate_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaKernelOutput],
    ) -> Result<()> {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        if !self.supports_fxc() {
            bail!(
                "LibXC functional `{}` does not provide analytical LDA fxc",
                self.name
            );
        }
        let points = output.len();
        if points == 0 {
            return Ok(());
        }

        let mut rho = vec![0.0; 2 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
        }
        // For a polarized LDA handle LibXC packs v2rho2 as
        // [alpha-alpha, alpha-beta, beta-beta] for each point.
        let mut second_derivatives = vec![0.0; 3 * points];
        // Safety: the initialized polarized handle and both buffers follow
        // LibXC's documented `xc_lda_fxc` sizes and outlive the call.
        unsafe {
            ffi::xc_lda_fxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                second_derivatives.as_mut_ptr(),
            );
        }
        for point in 0..points {
            output[point] = LdaKernelOutput {
                alpha_alpha: second_derivatives[3 * point],
                alpha_beta: second_derivatives[3 * point + 1],
                beta_beta: second_derivatives[3 * point + 2],
            };
        }
        Ok(())
    }
}

impl LdaThirdDerivativeFunctional for LibxcLda {
    fn supports_third_derivatives(&self) -> bool {
        self.supports_kxc()
    }

    fn evaluate_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaThirdDerivativeOutput],
    ) -> Result<()> {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        if output.is_empty() {
            return Ok(());
        }
        let mut raw = vec![[0.0_f64; 4]; output.len()];
        self.third_derivatives(rho_alpha, rho_beta, &mut raw)?;
        for (point, slot) in output.iter_mut().enumerate() {
            let value = LdaThirdDerivativeOutput { rho3: raw[point] };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite LDA third derivative at \
                     point {point}",
                    self.name
                );
            }
            *slot = value;
        }
        Ok(())
    }
}

/// Complete LDA assembled from LibXC exchange and correlation components.
#[derive(Clone, Debug)]
pub struct LibxcLdaPair {
    exchange: LibxcLda,
    correlation: LibxcLda,
    name: &'static str,
}

impl LibxcLdaPair {
    pub fn new(first_name: &str, second_name: &str) -> Result<Self> {
        let first = LibxcLda::new(first_name)?;
        let second = LibxcLda::new(second_name)?;
        if !(first.role().supplies_exchange() || second.role().supplies_exchange()) {
            bail!("`{first_name}` and `{second_name}` together supply no exchange contribution");
        }
        if !(first.role().supplies_correlation() || second.role().supplies_correlation()) {
            bail!("`{first_name}` and `{second_name}` together supply no correlation contribution");
        }
        Ok(Self {
            exchange: first,
            correlation: second,
            name: static_name(&format!("{first_name}+{second_name}")),
        })
    }
}

impl LdaFunctional for LibxcLdaPair {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        self.exchange
            .evaluate(rho_alpha, rho_beta)
            .add(self.correlation.evaluate(rho_alpha, rho_beta))
    }

    fn evaluate_batch(&self, rho_alpha: &[f64], rho_beta: &[f64], output: &mut [LdaOutput]) {
        self.exchange.evaluate_batch(rho_alpha, rho_beta, output);
        let mut correlation = vec![LdaOutput::default(); output.len()];
        self.correlation
            .evaluate_batch(rho_alpha, rho_beta, &mut correlation);
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
    }
}

impl LdaKernelFunctional for LibxcLdaPair {
    fn evaluate_kernel(&self, rho_alpha: f64, rho_beta: f64) -> Result<LdaKernelOutput> {
        Ok(self
            .exchange
            .evaluate_kernel(rho_alpha, rho_beta)?
            .add(self.correlation.evaluate_kernel(rho_alpha, rho_beta)?))
    }

    fn evaluate_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaKernelOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_kernel_batch(rho_alpha, rho_beta, output)?;
        let mut correlation = vec![LdaKernelOutput::default(); output.len()];
        self.correlation
            .evaluate_kernel_batch(rho_alpha, rho_beta, &mut correlation)?;
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
        Ok(())
    }
}

impl LdaThirdDerivativeFunctional for LibxcLdaPair {
    /// True only when **both** halves provide them, for the same reason the
    /// GGA pair requires it: an exchange-only `g^xc` is a plausible number and
    /// a wrong gradient.
    fn supports_third_derivatives(&self) -> bool {
        self.exchange.supports_third_derivatives()
            && self.correlation.supports_third_derivatives()
    }

    fn evaluate_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaThirdDerivativeOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_third_derivative_batch(rho_alpha, rho_beta, output)?;
        let mut correlation = vec![LdaThirdDerivativeOutput::default(); output.len()];
        self.correlation
            .evaluate_third_derivative_batch(rho_alpha, rho_beta, &mut correlation)?;
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
        Ok(())
    }
}

/// A validated complete LibXC LDA method.
#[derive(Clone, Debug)]
pub enum LibxcAssembledLda {
    Single(LibxcLda),
    Pair(LibxcLdaPair),
}

impl LibxcAssembledLda {
    pub fn parse(spec: &str) -> Result<Self> {
        let parts = spec.split('+').map(str::trim).collect::<Vec<_>>();
        match parts.as_slice() {
            [single] => {
                let functional = LibxcLda::new(single)?;
                if functional.role() != LibxcFunctionalRole::Complete {
                    bail!("`{single}` is not a complete LDA method; combine exchange and correlation with `+`");
                }
                Ok(Self::Single(functional))
            }
            [first, second] => Ok(Self::Pair(LibxcLdaPair::new(first, second)?)),
            _ => bail!("`{spec}` is not a valid LibXC LDA method specification"),
        }
    }
}

impl LdaFunctional for LibxcAssembledLda {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Single(f) => f.name(),
            Self::Pair(f) => f.name(),
        }
    }

    fn evaluate(&self, rho_alpha: f64, rho_beta: f64) -> LdaOutput {
        match self {
            Self::Single(f) => f.evaluate(rho_alpha, rho_beta),
            Self::Pair(f) => f.evaluate(rho_alpha, rho_beta),
        }
    }

    fn evaluate_batch(&self, rho_alpha: &[f64], rho_beta: &[f64], output: &mut [LdaOutput]) {
        match self {
            Self::Single(f) => f.evaluate_batch(rho_alpha, rho_beta, output),
            Self::Pair(f) => f.evaluate_batch(rho_alpha, rho_beta, output),
        }
    }
}

impl LdaKernelFunctional for LibxcAssembledLda {
    fn evaluate_kernel(&self, rho_alpha: f64, rho_beta: f64) -> Result<LdaKernelOutput> {
        match self {
            Self::Single(f) => f.evaluate_kernel(rho_alpha, rho_beta),
            Self::Pair(f) => f.evaluate_kernel(rho_alpha, rho_beta),
        }
    }

    fn evaluate_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        output: &mut [LdaKernelOutput],
    ) -> Result<()> {
        match self {
            Self::Single(f) => f.evaluate_kernel_batch(rho_alpha, rho_beta, output),
            Self::Pair(f) => f.evaluate_kernel_batch(rho_alpha, rho_beta, output),
        }
    }
}

/// A LibXC functional of the generalized-gradient family.
///
/// Exchange-only and correlation-only components are ordinary functionals in
/// LibXC's own indexing, so `gga_x_pbe` and `gga_c_pbe` are each constructed
/// and evaluated independently through this same type.
pub struct LibxcGga {
    handle: FunctionalHandle,
    /// Second handle initialized for a spin-unpolarized density.
    ///
    /// A closed-shell calculation, which is what the restricted driver runs,
    /// carries one density and one gradient invariant per point rather than
    /// two and three. Evaluating it through the spin-polarized handle would
    /// make LibXC do roughly twice the necessary work and force this binding
    /// to pack and unpack five arrays per batch that the unpolarized
    /// interface takes directly. Keeping both handles lets the spin-resolved
    /// entry points stay exact while the restricted ones take the cheaper
    /// path.
    unpolarized_handle: FunctionalHandle,
    number: c_int,
    name: &'static str,
    role: LibxcFunctionalRole,
    /// Named ext_param overrides applied on top of LibXC's own defaults
    /// (see [`FunctionalHandle::set_ext_param`]), remembered so `Clone`
    /// (which must fully re-initialize both handles from `number`, since a
    /// LibXC handle cannot be copied) can reapply them rather than silently
    /// reverting to the unmodified functional.
    ext_params: Vec<(&'static str, f64)>,
}

impl LibxcGga {
    /// Nonlocal energy metadata used by callers that must reject a partial
    /// semilocal-only evaluation. LibXC itself does not integrate VV10.
    pub fn vv10_parameters(&self) -> Result<Option<crate::correlation::dft::vv10::Vv10Parameters>> {
        self.handle.vv10_parameters()
    }
    /// Looks up a GGA-family functional by its LibXC name, for example
    /// `gga_x_pbe`, `gga_c_pbe`, or `gga_x_b88`.
    pub fn new(name: &str) -> Result<Self> {
        Self::new_for_family(name, ffi::XC_FAMILY_GGA)
    }

    /// Like [`Self::new`], but overrides one or more of the functional's own
    /// named ext_params (e.g. `gga_x_pbe`'s `_kappa`/`_mu`, `gga_c_pbe`'s
    /// `_beta`) on top of whatever LibXC initializes them to. Every
    /// parameter not named here keeps LibXC's own default.
    pub fn with_ext_params(name: &str, params: &[(&'static str, f64)]) -> Result<Self> {
        let mut functional = Self::new(name)?;
        for &(param_name, value) in params {
            functional.handle.set_ext_param(param_name, value)?;
            functional
                .unpolarized_handle
                .set_ext_param(param_name, value)?;
        }
        functional.ext_params = params.to_vec();
        Ok(functional)
    }

    fn new_for_family(name: &str, expected_family: c_int) -> Result<Self> {
        let number = functional_number(name)?;
        let handle = FunctionalHandle::new(number)?;
        if handle.family() != expected_family {
            bail!(
                "`{name}` is not a GGA-family functional; use the constructor matching its own family"
            );
        }
        let role = LibxcFunctionalRole::from_ffi_kind(handle.kind())?;
        let unpolarized_handle = FunctionalHandle::with_spin(number, ffi::XC_UNPOLARIZED)?;
        Ok(Self {
            handle,
            unpolarized_handle,
            number,
            name: static_name(name),
            role,
            ext_params: Vec::new(),
        })
    }

    /// Whether this functional supplies exchange, correlation, or both.
    pub fn role(&self) -> LibxcFunctionalRole {
        self.role
    }

    /// Whether LibXC provides analytic third derivatives for this GGA.
    ///
    /// See [`LibxcLda::supports_kxc`]: excited-state gradients need them, and
    /// a functional lacking them must refuse rather than silently contribute
    /// nothing.
    pub fn supports_kxc(&self) -> bool {
        self.handle.flags() & ffi::XC_FLAGS_HAVE_KXC != 0
    }

    /// Spin-resolved GGA third derivatives on a batch of grid points.
    ///
    /// Four coupled families come back, and their sizes are the reason this
    /// is the most error-prone piece of an excited-state gradient. Per point
    /// LibXC packs
    ///
    /// | array | components | meaning |
    /// |---|---|---|
    /// | `v3rho3` | 4 | `aaa, aab, abb, bbb` |
    /// | `v3rho2sigma` | 9 | two density indices by three sigma channels |
    /// | `v3rhosigma2` | 12 | one density index by six sigma pairs |
    /// | `v3sigma3` | 10 | the symmetric cube of three sigma channels |
    ///
    /// The components are returned exactly as LibXC orders them rather than
    /// being rearranged here: any reordering is a place for a silent error,
    /// and the consumer contracting them against the transition density is
    /// where the ordering has to be understood anyway.
    #[allow(clippy::too_many_arguments)]
    pub fn third_derivatives(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        v3rho3: &mut [f64],
        v3rho2sigma: &mut [f64],
        v3rhosigma2: &mut [f64],
        v3sigma3: &mut [f64],
    ) -> Result<()> {
        let points = rho_alpha.len();
        if rho_beta.len() != points
            || sigma_aa.len() != points
            || sigma_ab.len() != points
            || sigma_bb.len() != points
        {
            bail!("GGA third-derivative inputs have inconsistent lengths");
        }
        if v3rho3.len() != 4 * points
            || v3rho2sigma.len() != 9 * points
            || v3rhosigma2.len() != 12 * points
            || v3sigma3.len() != 10 * points
        {
            bail!(
                "GGA third-derivative output buffers are mis-sized; expected {}, {}, {} and {} \
                 values for {points} points",
                4 * points,
                9 * points,
                12 * points,
                10 * points
            );
        }
        if !self.supports_kxc() {
            bail!(
                "LibXC functional `{}` does not provide analytical GGA third derivatives, which \
                 excited-state gradients require",
                self.name
            );
        }
        if points == 0 {
            return Ok(());
        }
        let mut rho = vec![0.0; 2 * points];
        let mut sigma = vec![0.0; 3 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
            sigma[3 * point] = sigma_aa[point];
            sigma[3 * point + 1] = sigma_ab[point];
            sigma[3 * point + 2] = sigma_bb[point];
        }
        // Safety: the initialized polarized handle receives `points` spin
        // densities and gradient invariants, and four output buffers whose
        // sizes were checked above against LibXC's documented layout.
        unsafe {
            ffi::xc_gga_kxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                sigma.as_ptr(),
                v3rho3.as_mut_ptr(),
                v3rho2sigma.as_mut_ptr(),
                v3rhosigma2.as_mut_ptr(),
                v3sigma3.as_mut_ptr(),
            );
        }
        Ok(())
    }

    fn supports_fxc(&self) -> bool {
        self.handle.flags() & ffi::XC_FLAGS_HAVE_FXC != 0
    }
}

/// Complete hybrid GGA from LibXC, with explicit nonlocal exchange metadata.
///
/// LibXC evaluates the already mixed semilocal exchange-correlation part;
/// Behemoth adds the matching full-range or erf/erfc-separated HF exchange.
/// `new` retains the global-only contract used by derivative/response callers;
/// `new_for_scf` also accepts separated hybrids for the ground-state solver.
#[derive(Clone, Debug)]
pub struct LibxcHybridGga {
    semilocal: LibxcGga,
    exact_exchange_fraction: f64,
    range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
}

impl LibxcHybridGga {
    /// LC-omegaPBE with an explicitly chosen inverse-Bohr range parameter.
    /// Override BOTH LibXC spin handles and remember the parameter for Clone.
    /// Read CAM metadata back after the override: the semilocal short-range
    /// exchange and native erf exchange must use the identical omega. Restrict
    /// this constructor to the known LC-wPBE parameter contract; arbitrary
    /// LibXC ext-param names can abort inside the C library.
    pub fn lc_wpbe_with_omega(omega: f64) -> Result<Self> {
        anyhow::ensure!(omega.is_finite() && omega > 0.0,
            "LC-omegaPBE omega must be finite and positive (bohr^-1)");
        let mut f = Self::new_for_scf("hyb_gga_xc_lc_wpbe")?;
        f.semilocal.handle.set_ext_param("_omega", omega)?;
        f.semilocal.unpolarized_handle.set_ext_param("_omega", omega)?;
        f.semilocal.ext_params = vec![("_omega", omega)];
        let (actual, alpha, beta) = f.semilocal.handle.cam_coefficients();
        anyhow::ensure!((actual-omega).abs() < 1e-14 && (alpha-1.0).abs() < 1e-14
            && (alpha+beta).abs() < 1e-14, "LibXC LC-omegaPBE parameter contract mismatch");
        f.range_separation = Some(crate::integrals::range_separated::CoulombKernel::Separated {
            omega: actual, short_range: alpha+beta, long_range: alpha,
        });
        f.exact_exchange_fraction = alpha+beta;
        Ok(f)
    }
    /// Global-hybrid constructor retained for derivative/response callers
    /// whose exchange operators have not yet been generalized to SR/LR.
    pub fn new(name: &str) -> Result<Self> {
        let functional = Self::new_for_scf(name)?;
        if functional.vv10_parameters()?.is_some() {
            bail!("`{name}` requires a VV10-aware ground-state SCF interface");
        }
        if functional.range_separation.is_some() {
            bail!("`{name}` is range separated; this interface supports full-range global hybrids only");
        }
        Ok(functional)
    }

    /// Complete GGA hybrid for ground-state SCF, including erf-separated
    /// CAM/LC/HSE operators. LibXC uses alpha=LR and alpha+beta=SR (unlike
    /// the original CAM paper). Store explicit limiting fractions so the
    /// integral engine never has to interpret that convention. VV10 metadata
    /// is exposed for the nonlocal integrator; Yukawa kernels are rejected.
    pub fn new_for_scf(name: &str) -> Result<Self> {
        let semilocal = LibxcGga::new_for_family(name, ffi::XC_FAMILY_HYB_GGA)?;
        if semilocal.role() != LibxcFunctionalRole::Complete {
            bail!("`{name}` is not a complete hybrid GGA exchange-correlation method");
        }
        let (omega, alpha, beta) = semilocal.handle.cam_coefficients();
        let flags = semilocal.handle.flags();
        if flags & (ffi::XC_FLAGS_HYB_CAMY | ffi::XC_FLAGS_HYB_LCY) != 0 {
            bail!("`{name}` requires Yukawa-separated exchange; the native engine supports erf/erfc kernels");
        }
        let range_separation = if omega.abs() > 1.0e-15 || beta.abs() > 1.0e-15 {
            let kernel = crate::integrals::range_separated::CoulombKernel::Separated {
                omega,
                short_range: alpha + beta,
                long_range: alpha,
            };
            kernel.validate()?;
            Some(kernel)
        } else {
            None
        };
        let exact_exchange_fraction = if range_separation.is_some() {
            alpha + beta
        } else {
            semilocal.handle.exact_exchange_fraction()
        };
        if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0 {
            bail!("`{name}` returned an invalid exact-exchange fraction");
        }
        Ok(Self {
            semilocal,
            exact_exchange_fraction,
            range_separation,
        })
    }

    pub fn exact_exchange_fraction(&self) -> f64 {
        self.exact_exchange_fraction
    }

    /// Weighted erf/erfc exchange operator required by this functional.
    /// `None` denotes an ordinary global hybrid. For a separated functional,
    /// `exact_exchange_fraction()` alone only reports the short-range limit.
    pub fn range_separation(&self) -> Option<crate::integrals::range_separated::CoulombKernel> {
        self.range_separation
    }

    /// Additional nonlocal term that the self-consistent driver must include.
    pub fn vv10_parameters(&self) -> Result<Option<crate::correlation::dft::vv10::Vv10Parameters>> {
        self.semilocal.handle.vv10_parameters()
    }
}

impl GgaFunctional for LibxcHybridGga {
    /// Include the semilocal short-range parameters, in particular LC-ωPBE's ω.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        self.semilocal.gradient_parameters()
    }

    fn name(&self) -> &'static str {
        self.semilocal.name()
    }

    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        self.semilocal
            .evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb)
    }

    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [GgaOutput],
    ) {
        self.semilocal
            .evaluate_batch(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output);
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [GgaOutput],
    ) {
        self.semilocal
            .evaluate_restricted_batch(density, sigma_total, output);
    }
}

impl GgaKernelFunctional for LibxcHybridGga {
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaKernelOutput],
    ) -> Result<()> {
        // The nonlocal exact-exchange response is handled by the exact TDDFT
        // builder. LibXC's fxc here is only the already mixed semilocal part.
        self.semilocal
            .evaluate_spin_kernel_batch(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output)
    }

    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaKernelOutput],
    ) -> Result<()> {
        // LibXC's hybrid object evaluates the already mixed semilocal part.
        // Its full-range HF fraction is a separate nonlocal response term and
        // is added by the exact TDDFT matrix builder, never double-counted in
        // this local kernel.
        self.semilocal
            .evaluate_restricted_kernel_batch(density, sigma_total, output)
    }
}

impl std::fmt::Debug for LibxcGga {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LibxcGga")
            .field("name", &self.name)
            .field("number", &self.number)
            .finish()
    }
}

impl Clone for LibxcGga {
    fn clone(&self) -> Self {
        let mut handle = FunctionalHandle::new(self.number)
            .expect("re-initializing an already validated LibXC functional cannot fail");
        let mut unpolarized_handle = FunctionalHandle::with_spin(self.number, ffi::XC_UNPOLARIZED)
            .expect("re-initializing an already validated LibXC functional cannot fail");
        for &(param_name, value) in &self.ext_params {
            handle
                .set_ext_param(param_name, value)
                .expect("re-applying an already validated ext_param cannot fail");
            unpolarized_handle
                .set_ext_param(param_name, value)
                .expect("re-applying an already validated ext_param cannot fail");
        }
        Self {
            handle,
            unpolarized_handle,
            number: self.number,
            name: self.name,
            role: self.role,
            ext_params: self.ext_params.clone(),
        }
    }
}

impl GgaFunctional for LibxcGga {
    /// Keep every override on the spin and unpolarized LibXC handles.
    /// The public name alone cannot identify a retuned GGA.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(self.ext_params.iter().map(|&(key, value)| (key, value.to_bits())).collect())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        let mut output = [GgaOutput::default()];
        self.evaluate_batch(
            &[rho_alpha],
            &[rho_beta],
            &[sigma_aa],
            &[sigma_ab],
            &[sigma_bb],
            &mut output,
        );
        output[0]
    }

    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [GgaOutput],
    ) {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), sigma_aa.len());
        assert_eq!(rho_alpha.len(), sigma_ab.len());
        assert_eq!(rho_alpha.len(), sigma_bb.len());
        assert_eq!(rho_alpha.len(), output.len());
        let points = output.len();
        if points == 0 {
            return;
        }

        let mut rho = vec![0.0; 2 * points];
        let mut sigma = vec![0.0; 3 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
            sigma[3 * point] = sigma_aa[point];
            sigma[3 * point + 1] = sigma_ab[point];
            sigma[3 * point + 2] = sigma_bb[point];
        }
        let mut energy_per_particle = vec![0.0; points];
        let mut potential = vec![0.0; 2 * points];
        let mut sigma_potential = vec![0.0; 3 * points];

        // Safety: every buffer is sized exactly as LibXC documents for a
        // spin-polarized GGA evaluation of `points` points, and all of them
        // outlive the call.
        unsafe {
            ffi::xc_gga_exc_vxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                sigma.as_ptr(),
                energy_per_particle.as_mut_ptr(),
                potential.as_mut_ptr(),
                sigma_potential.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let total_density = rho[2 * point] + rho[2 * point + 1];
            output[point] = GgaOutput {
                energy_density: energy_per_particle[point] * total_density,
                potential_alpha: potential[2 * point],
                potential_beta: potential[2 * point + 1],
                potential_sigma_aa: sigma_potential[3 * point],
                potential_sigma_ab: sigma_potential[3 * point + 1],
                potential_sigma_bb: sigma_potential[3 * point + 2],
            };
        }
    }

    fn evaluate_restricted(&self, density: f64, sigma_total: f64) -> GgaOutput {
        let mut output = [GgaOutput::default()];
        self.evaluate_restricted_batch(&[density], &[sigma_total], &mut output);
        output[0]
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [GgaOutput],
    ) {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), output.len());
        let points = output.len();
        if points == 0 {
            return;
        }

        // The spin-unpolarized interface takes the total density and the
        // total gradient invariant exactly as the restricted driver already
        // holds them, so both input arrays are handed to LibXC directly with
        // no packing, and LibXC evaluates one spin channel instead of two.
        let mut energy_per_particle = vec![0.0; points];
        let mut potential = vec![0.0; points];
        let mut sigma_potential = vec![0.0; points];

        // Safety: the unpolarized handle is initialized for `self`'s lifetime,
        // and for an unpolarized GGA evaluation LibXC reads exactly `points`
        // densities and `points` gradient invariants and writes exactly
        // `points` values into each output buffer.
        unsafe {
            ffi::xc_gga_exc_vxc(
                self.unpolarized_handle.pointer,
                points,
                density.as_ptr(),
                sigma_total.as_ptr(),
                energy_per_particle.as_mut_ptr(),
                potential.as_mut_ptr(),
                sigma_potential.as_mut_ptr(),
            );
        }

        for point in 0..points {
            // The unpolarized potentials are already the restricted
            // quantities `restricted_potential` and
            // `restricted_sigma_potential` are defined to return, so the
            // spin-resolved fields are filled with a decomposition that
            // reproduces them exactly: equal spin potentials average back to
            // vrho, and doubling the two like-spin sigma potentials with a
            // zero cross term averages back to vsigma under that method's
            // one-quarter weighting. This is a valid restricted-equivalent
            // decomposition rather than the true spin-resolved components,
            // which a closed-shell evaluation does not determine; the
            // spin-resolved entry points above use the polarized handle and
            // return the genuine components.
            let total_density = density[point];
            let sigma_component = 2.0 * sigma_potential[point];
            output[point] = GgaOutput {
                energy_density: energy_per_particle[point] * total_density,
                potential_alpha: potential[point],
                potential_beta: potential[point],
                potential_sigma_aa: sigma_component,
                potential_sigma_ab: 0.0,
                potential_sigma_bb: sigma_component,
            };
        }
    }
}

impl GgaKernelFunctional for LibxcGga {
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaKernelOutput],
    ) -> Result<()> {
        let points = output.len();
        assert_eq!(rho_alpha.len(), points);
        assert_eq!(rho_beta.len(), points);
        assert_eq!(sigma_aa.len(), points);
        assert_eq!(sigma_ab.len(), points);
        assert_eq!(sigma_bb.len(), points);
        if !self.supports_fxc() {
            bail!(
                "LibXC functional `{}` does not provide analytical GGA fxc",
                self.name
            );
        }
        if points == 0 {
            return Ok(());
        }

        // LibXC's polarized GGA layout is rho=[aa,bb] and
        // sigma=[aa,ab,bb] at each point. Its packed second derivatives are
        // documented/generated in the order mapped explicitly below.
        let mut rho = vec![0.0; 2 * points];
        let mut sigma = vec![0.0; 3 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
            sigma[3 * point] = sigma_aa[point];
            sigma[3 * point + 1] = sigma_ab[point];
            sigma[3 * point + 2] = sigma_bb[point];
        }
        let mut density_density = vec![0.0; 3 * points];
        let mut density_sigma = vec![0.0; 6 * points];
        let mut sigma_sigma = vec![0.0; 6 * points];
        // Safety: the polarized handle reads two densities and three sigma
        // invariants per point and writes the 3, 6, and 6 independent Hessian
        // entries per point required by LibXC's public GGA contract.
        unsafe {
            ffi::xc_gga_fxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                sigma.as_ptr(),
                density_density.as_mut_ptr(),
                density_sigma.as_mut_ptr(),
                sigma_sigma.as_mut_ptr(),
            );
        }
        for point in 0..points {
            let rr = &density_density[3 * point..3 * point + 3];
            let rs = &density_sigma[6 * point..6 * point + 6];
            let ss = &sigma_sigma[6 * point..6 * point + 6];
            let value = SpinGgaKernelOutput {
                density_density: [[rr[0], rr[1]], [rr[1], rr[2]]],
                density_sigma: [[rs[0], rs[1], rs[2]], [rs[3], rs[4], rs[5]]],
                sigma_sigma: [
                    [ss[0], ss[1], ss[2]],
                    [ss[1], ss[3], ss[4]],
                    [ss[2], ss[4], ss[5]],
                ],
            };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite polarized GGA kernel at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }

    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaKernelOutput],
    ) -> Result<()> {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), output.len());
        if !self.supports_fxc() {
            bail!(
                "LibXC functional `{}` does not provide analytical GGA fxc",
                self.name
            );
        }
        let points = output.len();
        if points == 0 {
            return Ok(());
        }
        let mut density_density = vec![0.0; points];
        let mut density_sigma = vec![0.0; points];
        let mut sigma_sigma = vec![0.0; points];
        // Safety: the spin-unpolarized handle reads one rho and one sigma and
        // writes one value into each second-derivative array per point.
        unsafe {
            ffi::xc_gga_fxc(
                self.unpolarized_handle.pointer,
                points,
                density.as_ptr(),
                sigma_total.as_ptr(),
                density_density.as_mut_ptr(),
                density_sigma.as_mut_ptr(),
                sigma_sigma.as_mut_ptr(),
            );
        }
        for point in 0..points {
            let value = RestrictedGgaKernelOutput {
                density_density: density_density[point],
                density_sigma: density_sigma[point],
                sigma_sigma: sigma_sigma[point],
            };
            if !value.density_density.is_finite()
                || !value.density_sigma.is_finite()
                || !value.sigma_sigma.is_finite()
            {
                bail!(
                    "LibXC functional `{}` returned a non-finite restricted GGA kernel at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }
}

/// PBEh-3c's hand-reparametrized PBE exchange-correlation (Grimme,
/// Brandenburg, Bannwarth, Hansen, J. Chem. Phys. 143, 054107 (2015), Eq.
/// 6-7 and Table II).
///
/// LibXC has no dedicated `PBEH_3C` functional, and its own `hyb_gga_xc_pbeh`
/// (PBE0) cannot be reused: PBE0's ext_params only expose the top-level
/// exact-exchange mixing fraction, not the inner `gga_x_pbe`/`gga_c_pbe`
/// sub-functionals' own `kappa`/`mu`/`beta` parameters, which PBEh-3c
/// reparametrizes (kappa=1.0245, mu=0.12345679=10/81, beta=0.03, none of
/// them equal to either plain PBE's or PBEsol's values). This assembles the
/// two pieces as independently reparametrized `LibxcGga` instances instead,
/// combining them per Eq. 6:
///
/// ```text
///   E_xc^PBEh-3c = (1 - a_x) E_x^PBE + a_x E_x^HF + E_c^PBE
/// ```
///
/// with a_x = 0.42. Only the exchange piece is scaled by (1-a_x); the
/// correlation piece is not scaled at all, and a_x itself is *not* reachable
/// from the semilocal `GgaFunctional` interface — the exact-exchange mixing
/// happens outside this type, in the SCF driver, via the
/// `exact_exchange_fraction` this type reports separately.
#[derive(Clone, Debug)]
pub struct Pbeh3cGga {
    exchange: LibxcGga,
    correlation: LibxcGga,
}

impl Pbeh3cGga {
    /// Fraction of exact exchange in PBEh-3c, a_x in Eq. 6 of the paper.
    pub const EXACT_EXCHANGE_FRACTION: f64 = 0.42;
    const EXCHANGE_SCALE: f64 = 1.0 - Self::EXACT_EXCHANGE_FRACTION;
    /// Reparametrized PBE exchange: kappa and mu, Table II.
    const KAPPA: f64 = 1.0245;
    const MU: f64 = 0.123_456_79;
    /// Reparametrized PBE correlation: beta, Table II.
    const BETA: f64 = 0.03;

    pub fn new() -> Result<Self> {
        let exchange =
            LibxcGga::with_ext_params("gga_x_pbe", &[("_kappa", Self::KAPPA), ("_mu", Self::MU)])?;
        let correlation = LibxcGga::with_ext_params("gga_c_pbe", &[("_beta", Self::BETA)])?;
        Ok(Self {
            exchange,
            correlation,
        })
    }
}

impl GgaFunctional for Pbeh3cGga {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        "PBEh-3c"
    }

    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        let exchange = self
            .exchange
            .evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb)
            .scale(Self::EXCHANGE_SCALE);
        let correlation = self
            .correlation
            .evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb);
        exchange.add(correlation)
    }

    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [GgaOutput],
    ) {
        self.exchange
            .evaluate_batch(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output);
        let mut correlation = vec![GgaOutput::default(); output.len()];
        self.correlation.evaluate_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            &mut correlation,
        );
        for point in 0..output.len() {
            output[point] = output[point]
                .scale(Self::EXCHANGE_SCALE)
                .add(correlation[point]);
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [GgaOutput],
    ) {
        self.exchange
            .evaluate_restricted_batch(density, sigma_total, output);
        let mut correlation = vec![GgaOutput::default(); output.len()];
        self.correlation
            .evaluate_restricted_batch(density, sigma_total, &mut correlation);
        for point in 0..output.len() {
            output[point] = output[point]
                .scale(Self::EXCHANGE_SCALE)
                .add(correlation[point]);
        }
    }
}

impl GgaThirdDerivativeFunctional for LibxcGga {
    fn supports_third_derivatives(&self) -> bool {
        self.supports_kxc()
    }

    /// Restricted `g^xc` from the spin-unpolarized handle.
    ///
    /// Taken the same way as the restricted kernel directly above: one `rho`
    /// and one `sigma` per point into the unpolarized handle, one component
    /// out of each of the four families. Going through the polarized handle
    /// and reducing would give the same numbers only after a four-, nine-,
    /// twelve- and ten-component contraction, each an opportunity for a silent
    /// ordering error, and the second derivatives already avoid it this way.
    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaThirdDerivativeOutput],
    ) -> Result<()> {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), output.len());
        if !self.supports_kxc() {
            bail!(
                "LibXC functional `{}` does not provide analytical GGA kxc, so it cannot \
                 supply the third derivatives an excited-state gradient needs",
                self.name
            );
        }
        let points = output.len();
        if points == 0 {
            return Ok(());
        }
        let mut rrr = vec![0.0; points];
        let mut rrs = vec![0.0; points];
        let mut rss = vec![0.0; points];
        let mut sss = vec![0.0; points];
        // Safety: the spin-unpolarized handle reads one rho and one sigma and
        // writes one value into each of the four third-derivative arrays per
        // point.
        unsafe {
            ffi::xc_gga_kxc(
                self.unpolarized_handle.pointer,
                points,
                density.as_ptr(),
                sigma_total.as_ptr(),
                rrr.as_mut_ptr(),
                rrs.as_mut_ptr(),
                rss.as_mut_ptr(),
                sss.as_mut_ptr(),
            );
        }
        for point in 0..points {
            let value = RestrictedGgaThirdDerivativeOutput {
                rrr: rrr[point],
                rrs: rrs[point],
                rss: rss[point],
                sss: sss[point],
            };
            if !value.rrr.is_finite()
                || !value.rrs.is_finite()
                || !value.rss.is_finite()
                || !value.sss.is_finite()
            {
                bail!(
                    "LibXC functional `{}` returned a non-finite restricted GGA third \
                     derivative at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }

    /// The polarized `g^xc`, straight from LibXC's packing.
    ///
    /// Unlike the restricted case above there is no shortcut: an open-shell
    /// transition density has two independent spin blocks, so all four
    /// families are needed. The arrays are copied into
    /// [`SpinGgaThirdDerivativeOutput`] in LibXC's own order and the index
    /// convention lives in that type's accessors, checked against numerical
    /// derivatives of the polarized kernel.
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaThirdDerivativeOutput],
    ) -> Result<()> {
        let points = output.len();
        if points == 0 {
            return Ok(());
        }
        let mut rho3 = vec![0.0; 4 * points];
        let mut rho2_sigma = vec![0.0; 9 * points];
        let mut rho_sigma2 = vec![0.0; 12 * points];
        let mut sigma3 = vec![0.0; 10 * points];
        self.third_derivatives(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            &mut rho3,
            &mut rho2_sigma,
            &mut rho_sigma2,
            &mut sigma3,
        )?;
        for point in 0..points {
            let value = SpinGgaThirdDerivativeOutput {
                rho3: std::array::from_fn(|i| rho3[4 * point + i]),
                rho2_sigma: std::array::from_fn(|i| rho2_sigma[9 * point + i]),
                rho_sigma2: std::array::from_fn(|i| rho_sigma2[12 * point + i]),
                sigma3: std::array::from_fn(|i| sigma3[10 * point + i]),
            };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite polarized GGA third \
                     derivative at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }
}

impl GgaThirdDerivativeFunctional for LibxcHybridGga {
    fn supports_third_derivatives(&self) -> bool {
        self.semilocal.supports_third_derivatives()
    }

    /// The semilocal part only. The full-range Hartree-Fock fraction is a
    /// separate nonlocal term that the exact response and gradient builders
    /// add themselves, exactly as for the kernel.
    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaThirdDerivativeOutput],
    ) -> Result<()> {
        self.semilocal
            .evaluate_restricted_third_derivative_batch(density, sigma_total, output)
    }

    /// The semilocal part only, for the same reason as the restricted case.
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaThirdDerivativeOutput],
    ) -> Result<()> {
        self.semilocal.evaluate_spin_third_derivative_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output,
        )
    }
}

impl GgaKernelFunctional for Pbeh3cGga {
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaKernelOutput],
    ) -> Result<()> {
        self.exchange.evaluate_spin_kernel_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output,
        )?;
        let mut correlation = vec![SpinGgaKernelOutput::default(); output.len()];
        self.correlation.evaluate_spin_kernel_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            &mut correlation,
        )?;
        for point in 0..output.len() {
            output[point] = output[point]
                .scale(Self::EXCHANGE_SCALE)
                .add(correlation[point]);
        }
        Ok(())
    }

    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaKernelOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_restricted_kernel_batch(density, sigma_total, output)?;
        let mut correlation = vec![RestrictedGgaKernelOutput::default(); output.len()];
        self.correlation.evaluate_restricted_kernel_batch(
            density,
            sigma_total,
            &mut correlation,
        )?;
        for point in 0..output.len() {
            output[point] = output[point]
                .scale(Self::EXCHANGE_SCALE)
                .add(correlation[point]);
        }
        Ok(())
    }
}

/// Fused pair of an exchange and a correlation LibXC functional.
///
/// Behemoth's integrator takes one functional, while LibXC indexes exchange
/// and correlation separately, so this pairs them without hiding either: both
/// components remain individually constructible and evaluable for studying one
/// contribution on its own.
#[derive(Clone, Debug)]
pub struct LibxcGgaPair {
    exchange: LibxcGga,
    correlation: LibxcGga,
    name: &'static str,
}

impl LibxcGgaPair {
    /// Combines two GGA functionals by LibXC name into one complete method.
    ///
    /// The two names may be given in either order: what matters is that,
    /// between them, they supply both an exchange and a correlation
    /// contribution (a functional whose own kind is already "exchange and
    /// correlation" satisfies either role by itself). Pairing two
    /// exchange-only functionals, for example, is rejected here rather than
    /// silently producing an energy with no correlation contribution.
    pub fn new(first_name: &str, second_name: &str) -> Result<Self> {
        let first = LibxcGga::new(first_name)?;
        let second = LibxcGga::new(second_name)?;
        if !(first.role().supplies_exchange() || second.role().supplies_exchange()) {
            bail!(
                "`{first_name}` and `{second_name}` together supply no exchange contribution; \
                 a complete method needs at least one exchange-supplying functional"
            );
        }
        if !(first.role().supplies_correlation() || second.role().supplies_correlation()) {
            bail!(
                "`{first_name}` and `{second_name}` together supply no correlation contribution; \
                 a complete method needs at least one correlation-supplying functional"
            );
        }
        let name = static_name(&format!("{first_name}+{second_name}"));
        Ok(Self {
            exchange: first,
            correlation: second,
            name,
        })
    }
}

impl GgaFunctional for LibxcGgaPair {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        self.exchange
            .evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb)
            .add(
                self.correlation
                    .evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb),
            )
    }

    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [GgaOutput],
    ) {
        self.exchange
            .evaluate_batch(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output);
        let mut correlation = vec![GgaOutput::default(); output.len()];
        self.correlation.evaluate_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            &mut correlation,
        );
        for point in 0..output.len() {
            output[point] = output[point].add(correlation[point]);
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [GgaOutput],
    ) {
        self.exchange
            .evaluate_restricted_batch(density, sigma_total, output);
        let mut correlation = vec![GgaOutput::default(); output.len()];
        self.correlation
            .evaluate_restricted_batch(density, sigma_total, &mut correlation);
        for point in 0..output.len() {
            output[point] = output[point].add(correlation[point]);
        }
    }
}

impl GgaKernelFunctional for LibxcGgaPair {
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaKernelOutput],
    ) -> Result<()> {
        self.exchange.evaluate_spin_kernel_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output,
        )?;
        let mut correlation = vec![SpinGgaKernelOutput::default(); output.len()];
        self.correlation.evaluate_spin_kernel_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            &mut correlation,
        )?;
        for point in 0..output.len() {
            output[point] = output[point].add(correlation[point]);
        }
        Ok(())
    }

    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaKernelOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_restricted_kernel_batch(density, sigma_total, output)?;
        let mut correlation = vec![RestrictedGgaKernelOutput::default(); output.len()];
        self.correlation.evaluate_restricted_kernel_batch(
            density,
            sigma_total,
            &mut correlation,
        )?;
        for point in 0..output.len() {
            output[point] = output[point].add(correlation[point]);
        }
        Ok(())
    }
}

impl GgaThirdDerivativeFunctional for LibxcGgaPair {
    /// True only when **both** halves provide them.
    ///
    /// A pair whose exchange has analytic third derivatives and whose
    /// correlation does not would otherwise return the exchange-only `g^xc`,
    /// which is a plausible-looking number and a wrong gradient.
    fn supports_third_derivatives(&self) -> bool {
        self.exchange.supports_third_derivatives()
            && self.correlation.supports_third_derivatives()
    }

    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaThirdDerivativeOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_restricted_third_derivative_batch(density, sigma_total, output)?;
        let mut correlation = vec![RestrictedGgaThirdDerivativeOutput::default(); output.len()];
        self.correlation.evaluate_restricted_third_derivative_batch(
            density,
            sigma_total,
            &mut correlation,
        )?;
        for point in 0..output.len() {
            output[point] = output[point].add(correlation[point]);
        }
        Ok(())
    }

    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaThirdDerivativeOutput],
    ) -> Result<()> {
        self.exchange.evaluate_spin_third_derivative_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output,
        )?;
        let mut correlation = vec![SpinGgaThirdDerivativeOutput::default(); output.len()];
        self.correlation.evaluate_spin_third_derivative_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            &mut correlation,
        )?;
        for point in 0..output.len() {
            output[point] = output[point].add(correlation[point]);
        }
        Ok(())
    }
}

/// One complete, ready-to-run exchange-correlation method assembled from
/// LibXC functionals: either a single functional that already supplies both
/// exchange and correlation, or two functionals combined into one.
///
/// This is the type intended for driving a real calculation. `LibxcGga` on
/// its own remains available for studying one exchange or correlation piece
/// in isolation; this type exists specifically to rule that out by
/// construction wherever a complete method is required.
#[derive(Clone, Debug)]
pub enum LibxcAssembledGga {
    Single(LibxcGga),
    Pair(LibxcGgaPair),
}

impl LibxcAssembledGga {
    /// Parses a specification naming one complete LibXC method.
    ///
    /// Two forms are accepted:
    /// - a single LibXC name that already supplies both exchange and
    ///   correlation on its own, for example `gga_xc_hcth_407`;
    /// - two LibXC names joined by `+`, in either order, that together
    ///   supply both, for example `gga_x_b88+gga_c_lyp` (BLYP) or
    ///   `gga_x_pbe+gga_c_pbe` (PBE, cross-validated against Behemoth's own
    ///   independently written PBE elsewhere in this crate's test suite).
    ///
    /// A name that supplies only exchange or only correlation is rejected
    /// when given alone, since running it by itself would silently omit half
    /// of the exchange-correlation energy.
    pub fn parse(spec: &str) -> Result<Self> {
        let parts = spec.split('+').map(str::trim).collect::<Vec<_>>();
        match parts.as_slice() {
            [single] => {
                let functional = LibxcGga::new(single)?;
                if functional.role() != LibxcFunctionalRole::Complete {
                    let (supplied, missing) = if functional.role().supplies_exchange() {
                        ("exchange", "correlation")
                    } else {
                        ("correlation", "exchange")
                    };
                    bail!(
                        "`{single}` supplies only {supplied}, not a complete method; combine it \
                         with a {missing} functional using `+`, for example \
                         `{single}+<a {missing} functional's name>`"
                    );
                }
                Ok(Self::Single(functional))
            }
            [first, second] => Ok(Self::Pair(LibxcGgaPair::new(first, second)?)),
            _ => bail!(
                "`{spec}` is not a valid LibXC method specification; use one fused functional \
                 name, or two names joined by `+`"
            ),
        }
    }
}

impl GgaFunctional for LibxcAssembledGga {
    /// A single wrapped functional may carry user-supplied LibXC parameters.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        match self {
            Self::Single(f) => f.gradient_parameters(),
            Self::Pair(f) => f.gradient_parameters(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Single(functional) => functional.name(),
            Self::Pair(pair) => pair.name(),
        }
    }

    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
    ) -> GgaOutput {
        match self {
            Self::Single(functional) => {
                functional.evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb)
            }
            Self::Pair(pair) => pair.evaluate(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb),
        }
    }

    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [GgaOutput],
    ) {
        match self {
            Self::Single(functional) => {
                functional.evaluate_batch(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output)
            }
            Self::Pair(pair) => {
                pair.evaluate_batch(rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output)
            }
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [GgaOutput],
    ) {
        match self {
            Self::Single(functional) => {
                functional.evaluate_restricted_batch(density, sigma_total, output)
            }
            Self::Pair(pair) => pair.evaluate_restricted_batch(density, sigma_total, output),
        }
    }
}

impl GgaKernelFunctional for LibxcAssembledGga {
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        output: &mut [SpinGgaKernelOutput],
    ) -> Result<()> {
        match self {
            Self::Single(functional) => functional.evaluate_spin_kernel_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output,
            ),
            Self::Pair(pair) => pair.evaluate_spin_kernel_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, output,
            ),
        }
    }

    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        output: &mut [RestrictedGgaKernelOutput],
    ) -> Result<()> {
        match self {
            Self::Single(functional) => {
                functional.evaluate_restricted_kernel_batch(density, sigma_total, output)
            }
            Self::Pair(pair) => pair.evaluate_restricted_kernel_batch(density, sigma_total, output),
        }
    }
}

/// LibXC semilocal rung selected by a complete runtime specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibxcSemilocalFamily {
    Lda,
    Gga,
    HybridGga,
    Mgga,
    HybridMgga,
}

/// Determines a runtime LibXC specification's family from LibXC metadata.
///
/// Prefixes are not trusted: every component is initialized and queried, and
/// mixed-rung assemblies are rejected before a molecular calculation starts.
pub fn libxc_semilocal_family(spec: &str) -> Result<LibxcSemilocalFamily> {
    let parts = spec.split('+').map(str::trim).collect::<Vec<_>>();
    if parts.is_empty() || parts.len() > 2 || parts.iter().any(|part| part.is_empty()) {
        bail!(
            "`{spec}` is not a valid LibXC method specification; use one functional name or two names joined by `+`"
        );
    }
    let mut selected = None;
    for name in parts {
        let number = functional_number(name)?;
        let handle = FunctionalHandle::with_spin(number, ffi::XC_UNPOLARIZED)?;
        let family = match handle.family() {
            ffi::XC_FAMILY_LDA => LibxcSemilocalFamily::Lda,
            ffi::XC_FAMILY_GGA => LibxcSemilocalFamily::Gga,
            ffi::XC_FAMILY_HYB_GGA => LibxcSemilocalFamily::HybridGga,
            ffi::XC_FAMILY_MGGA => LibxcSemilocalFamily::Mgga,
            ffi::XC_FAMILY_HYB_MGGA => LibxcSemilocalFamily::HybridMgga,
            other => bail!(
                "`{name}` belongs to unsupported LibXC family {other}; expected LDA, GGA, hybrid GGA, tau-meta-GGA, or hybrid tau-meta-GGA"
            ),
        };
        if let Some(previous) = selected {
            if previous != family {
                if matches!(
                    (previous, family),
                    (LibxcSemilocalFamily::Mgga, LibxcSemilocalFamily::HybridMgga)
                        | (LibxcSemilocalFamily::HybridMgga, LibxcSemilocalFamily::Mgga)
                ) {
                    selected = Some(LibxcSemilocalFamily::HybridMgga);
                } else {
                    bail!("`{spec}` mixes incompatible LibXC rungs ({previous:?} and {family:?})");
                }
            }
        } else {
            selected = Some(family);
        }
    }
    Ok(selected.expect("a nonempty specification selects one LibXC family"))
}

/// One pure, tau-dependent meta-GGA component from LibXC.
pub struct LibxcMgga {
    handle: FunctionalHandle,
    unpolarized_handle: FunctionalHandle,
    number: c_int,
    name: &'static str,
    role: LibxcFunctionalRole,
    flags: c_int,
}

impl LibxcMgga {
    pub fn new(name: &str) -> Result<Self> {
        Self::new_for_family(name, ffi::XC_FAMILY_MGGA)
    }

    fn new_for_family(name: &str, expected_family: c_int) -> Result<Self> {
        Self::new_for_scf_family(name, expected_family, false)
    }

    /// Allow radial/nonlocal terms only when a ground-state adapter supplies them.
    fn new_for_scf_family(name: &str, expected_family: c_int, extended: bool) -> Result<Self> {
        let number = functional_number(name)?;
        let handle = FunctionalHandle::new(number)?;
        let family = handle.family();
        if family != expected_family {
            bail!("`{name}` is not a meta-GGA functional of the requested LibXC family");
        }
        let flags = handle.flags();
        if flags & ffi::XC_FLAGS_HAVE_EXC == 0 || flags & ffi::XC_FLAGS_HAVE_VXC == 0 {
            bail!(
                "`{name}` does not provide both meta-GGA energy and first density derivatives in LibXC"
            );
        }
        if flags & ffi::XC_FLAGS_NEEDS_LAPLACIAN != 0 {
            bail!(
                "`{name}` requires the density Laplacian; Behemoth supports tau-based meta-GGAs only"
            );
        }
        if flags & ffi::XC_FLAGS_NEEDS_TAU == 0 {
            bail!(
                "`{name}` is not marked as kinetic-energy-density dependent; this constructor is for tau-meta-GGAs"
            );
        }
        if !extended && flags & ffi::XC_FLAGS_VV10 != 0 {
            bail!(
                "`{name}` requires VV10 nonlocal correlation, which requires the extended ground-state SCF interface"
            );
        }
        let hybrid_flags = ffi::XC_FLAGS_HYB_CAM
            | ffi::XC_FLAGS_HYB_CAMY
            | ffi::XC_FLAGS_HYB_LC
            | ffi::XC_FLAGS_HYB_LCY;
        if !extended && flags & hybrid_flags != 0 {
            bail!(
                "`{name}` requests range-separated exact exchange, which requires the extended ground-state SCF interface"
            );
        }
        let role = LibxcFunctionalRole::from_ffi_kind(handle.kind())?;
        let unpolarized_handle = FunctionalHandle::with_spin(number, ffi::XC_UNPOLARIZED)?;
        Ok(Self {
            handle,
            unpolarized_handle,
            number,
            name: static_name(name),
            role,
            flags,
        })
    }

    pub fn role(&self) -> LibxcFunctionalRole {
        self.role
    }

    pub fn needs_tau(&self) -> bool {
        self.flags & ffi::XC_FLAGS_NEEDS_TAU != 0
    }
}

/// Complete hybrid tau-meta-GGA from LibXC, with explicit operator metadata.
///
/// LibXC supplies the semilocal meta-GGA energy, density/gradient/tau
/// derivatives, exact-exchange fractions, range separation and VV10 parameters.
/// Behemoth supplies the corresponding nonlocal operators. The ordinary
/// constructor remains global-only for derivative/response callers; the SCF
/// constructor also accepts separated and nonlocal-correlation recipes.
#[derive(Debug)]
pub struct LibxcHybridMgga {
    semilocal: LibxcMgga,
    exact_exchange_fraction: f64,
    range_separation: Option<crate::integrals::range_separated::CoulombKernel>,
}

impl LibxcHybridMgga {
    /// Global-only constructor retained for analytic gradients and response.
    pub fn new(name: &str) -> Result<Self> {
        let result = Self::new_for_scf(name)?;
        if result.range_separation.is_some() || result.vv10_parameters()?.is_some() {
            bail!("`{name}` is range separated or requires VV10; use the extended ground-state SCF interface");
        }
        Ok(result)
    }

    /// Tau-meta-GGA semilocal terms with explicit erf-separated exchange and
    /// VV10 metadata. Density-Laplacian and Yukawa operators remain refused.
    pub fn new_for_scf(name: &str) -> Result<Self> {
        let semilocal = LibxcMgga::new_for_scf_family(name, ffi::XC_FAMILY_HYB_MGGA, true)?;
        if semilocal.role() != LibxcFunctionalRole::Complete {
            bail!("`{name}` is not a complete hybrid meta-GGA exchange-correlation method");
        }
        if semilocal.flags & (ffi::XC_FLAGS_HYB_CAMY | ffi::XC_FLAGS_HYB_LCY) != 0 {
            bail!("`{name}` requires unsupported Yukawa exchange");
        }
        let (omega, alpha, beta) = semilocal.handle.cam_coefficients();
        let range_separation = if omega.abs()>1e-15 || beta.abs()>1e-15 {
            let kernel=crate::integrals::range_separated::CoulombKernel::Separated {
                omega, short_range:alpha+beta, long_range:alpha };
            kernel.validate()?; Some(kernel)
        } else {None};
        let exact_exchange_fraction = if range_separation.is_some() {alpha+beta}
            else {semilocal.handle.exact_exchange_fraction()};
        if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0 {
            bail!("`{name}` returned an invalid exact-exchange fraction");
        }
        Ok(Self {semilocal, exact_exchange_fraction, range_separation})
    }

    /// Limiting short-/long-range HF weights, in the same convention as GGA.
    pub fn range_separation(&self) -> Option<crate::integrals::range_separated::CoulombKernel> {
        self.range_separation
    }

    /// Published b and C for the separately integrated nonlocal correlation.
    pub fn vv10_parameters(&self) -> Result<Option<crate::correlation::dft::vv10::Vv10Parameters>> {
        self.semilocal.handle.vv10_parameters()
    }

    pub fn exact_exchange_fraction(&self) -> f64 {
        self.exact_exchange_fraction
    }
}

impl Clone for LibxcHybridMgga {
    fn clone(&self) -> Self {
        Self {
            semilocal: self.semilocal.clone(),
            exact_exchange_fraction: self.exact_exchange_fraction,
            range_separation: self.range_separation,
        }
    }
}

impl MggaFunctional for LibxcHybridMgga {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        self.semilocal.name()
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput {
        self.semilocal.evaluate(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaOutput],
    ) {
        self.semilocal.evaluate_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
        );
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [MggaOutput],
    ) {
        self.semilocal
            .evaluate_restricted_batch(density, sigma_total, tau_total, output);
    }
}

impl std::fmt::Debug for LibxcMgga {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LibxcMgga")
            .field("name", &self.name)
            .field("number", &self.number)
            .finish()
    }
}

impl Clone for LibxcMgga {
    fn clone(&self) -> Self {
        Self {
            handle: FunctionalHandle::new(self.number)
                .expect("re-initializing an already validated LibXC functional cannot fail"),
            unpolarized_handle: FunctionalHandle::with_spin(self.number, ffi::XC_UNPOLARIZED)
                .expect("re-initializing an already validated LibXC functional cannot fail"),
            number: self.number,
            name: self.name,
            role: self.role,
            flags: self.flags,
        }
    }
}

impl MggaFunctional for LibxcMgga {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput {
        let mut output = [MggaOutput::default()];
        self.evaluate_batch(
            &[rho_alpha],
            &[rho_beta],
            &[sigma_aa],
            &[sigma_ab],
            &[sigma_bb],
            &[tau_alpha],
            &[tau_beta],
            &mut output,
        );
        output[0]
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaOutput],
    ) {
        assert_eq!(rho_alpha.len(), rho_beta.len());
        assert_eq!(rho_alpha.len(), sigma_aa.len());
        assert_eq!(rho_alpha.len(), sigma_ab.len());
        assert_eq!(rho_alpha.len(), sigma_bb.len());
        assert_eq!(rho_alpha.len(), tau_alpha.len());
        assert_eq!(rho_alpha.len(), tau_beta.len());
        assert_eq!(rho_alpha.len(), output.len());
        let points = output.len();
        if points == 0 {
            return;
        }

        let mut rho = vec![0.0; 2 * points];
        let mut sigma = vec![0.0; 3 * points];
        let mut tau = vec![0.0; 2 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
            sigma[3 * point] = sigma_aa[point];
            sigma[3 * point + 1] = sigma_ab[point];
            sigma[3 * point + 2] = sigma_bb[point];
            tau[2 * point] = tau_alpha[point];
            tau[2 * point + 1] = tau_beta[point];
        }
        let laplacian = vec![0.0; 2 * points];
        let mut energy_per_particle = vec![0.0; points];
        let mut potential = vec![0.0; 2 * points];
        let mut sigma_potential = vec![0.0; 3 * points];
        let mut laplacian_potential = vec![0.0; 2 * points];
        let mut tau_potential = vec![0.0; 2 * points];

        // Safety: all polarized MGGA buffers have the LibXC-documented
        // two-spin or three-invariant lengths and outlive this call.
        unsafe {
            ffi::xc_mgga_exc_vxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                sigma.as_ptr(),
                laplacian.as_ptr(),
                tau.as_ptr(),
                energy_per_particle.as_mut_ptr(),
                potential.as_mut_ptr(),
                sigma_potential.as_mut_ptr(),
                laplacian_potential.as_mut_ptr(),
                tau_potential.as_mut_ptr(),
            );
        }

        for point in 0..points {
            output[point] = MggaOutput {
                energy_density: energy_per_particle[point] * (rho[2 * point] + rho[2 * point + 1]),
                potential_alpha: potential[2 * point],
                potential_beta: potential[2 * point + 1],
                potential_sigma_aa: sigma_potential[3 * point],
                potential_sigma_ab: sigma_potential[3 * point + 1],
                potential_sigma_bb: sigma_potential[3 * point + 2],
                potential_tau_alpha: tau_potential[2 * point],
                potential_tau_beta: tau_potential[2 * point + 1],
            };
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [MggaOutput],
    ) {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), tau_total.len());
        assert_eq!(density.len(), output.len());
        let points = output.len();
        if points == 0 {
            return;
        }

        let laplacian = vec![0.0; points];
        let mut energy_per_particle = vec![0.0; points];
        let mut potential = vec![0.0; points];
        let mut sigma_potential = vec![0.0; points];
        let mut laplacian_potential = vec![0.0; points];
        let mut tau_potential = vec![0.0; points];
        // Safety: each unpolarized buffer contains exactly one value per
        // integration point and the handle remains initialized for this call.
        let sigma_total = self.restricted_tpss_sigma(density, sigma_total, tau_total);
        unsafe {
            ffi::xc_mgga_exc_vxc(
                self.unpolarized_handle.pointer,
                points,
                density.as_ptr(),
                sigma_total.as_ptr(),
                laplacian.as_ptr(),
                tau_total.as_ptr(),
                energy_per_particle.as_mut_ptr(),
                potential.as_mut_ptr(),
                sigma_potential.as_mut_ptr(),
                laplacian_potential.as_mut_ptr(),
                tau_potential.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let sigma_component = 2.0 * sigma_potential[point];
            output[point] = MggaOutput {
                energy_density: energy_per_particle[point] * density[point],
                potential_alpha: potential[point],
                potential_beta: potential[point],
                potential_sigma_aa: sigma_component,
                potential_sigma_ab: 0.0,
                potential_sigma_bb: sigma_component,
                potential_tau_alpha: tau_potential[point],
                potential_tau_beta: tau_potential[point],
            };
        }
    }
}

/// Complete meta-GGA assembled from separate LibXC exchange and correlation.
#[derive(Clone, Debug)]
pub struct LibxcMggaPair {
    exchange: LibxcMgga,
    correlation: LibxcMgga,
    name: &'static str,
    exact_exchange_fraction: f64,
    // Keep the entire radial operator. A zero short-range coefficient
    // (e.g. ωr²SCAN) does not imply a pure functional.
    range: Option<crate::integrals::range_separated::CoulombKernel>,
}

impl LibxcMggaPair {
    pub fn new(first_name: &str, second_name: &str) -> Result<Self> {
        let first = LibxcMgga::new(first_name)?;
        let second = LibxcMgga::new(second_name)?;
        if !(first.role().supplies_exchange() || second.role().supplies_exchange()) {
            bail!("`{first_name}` and `{second_name}` together supply no exchange contribution");
        }
        if !(first.role().supplies_correlation() || second.role().supplies_correlation()) {
            bail!("`{first_name}` and `{second_name}` together supply no correlation contribution");
        }
        Ok(Self {
            exchange: first,
            correlation: second,
            name: static_name(&format!("{first_name}+{second_name}")),
            exact_exchange_fraction: 0.0,
            range: None,
        })
    }

    /// Strict global-only interface for callers with a scalar K coefficient.
    pub fn new_global_hybrid(first_name: &str, second_name: &str) -> Result<Self> {
        Self::hybrid(first_name, second_name, false)
    }

    /// Assemble a HYB_MGGA exchange and MGGA correlation in either order.
    /// Only ground-state callers which propagate the full radial operator
    /// may opt into erf/erfc exchange. LibXC reports the long-range weight
    /// α and the increment β, so short-range exchange carries α+β.
    fn hybrid(first_name: &str, second_name: &str, allow_range: bool) -> Result<Self> {
        let load_component = |name: &str| -> Result<LibxcMgga> {
            let number = functional_number(name)?;
            let handle = FunctionalHandle::with_spin(number, ffi::XC_UNPOLARIZED)?;
            match handle.family() {
                ffi::XC_FAMILY_MGGA => LibxcMgga::new_for_family(name, ffi::XC_FAMILY_MGGA),
                ffi::XC_FAMILY_HYB_MGGA => {
                    LibxcMgga::new_for_scf_family(name, ffi::XC_FAMILY_HYB_MGGA, allow_range)
                }
                other => bail!(
                    "`{name}` belongs to LibXC family {other}; a hybrid meta-GGA pair requires one HYB_MGGA exchange component and one MGGA correlation component"
                ),
            }
        };

        let first = load_component(first_name)?;
        let second = load_component(second_name)?;
        if !(first.role().supplies_exchange() || second.role().supplies_exchange()) {
            bail!("`{first_name}` and `{second_name}` together supply no exchange contribution");
        }
        if !(first.role().supplies_correlation() || second.role().supplies_correlation()) {
            bail!("`{first_name}` and `{second_name}` together supply no correlation contribution");
        }

        let first_is_hybrid = first.handle.family() == ffi::XC_FAMILY_HYB_MGGA;
        let second_is_hybrid = second.handle.family() == ffi::XC_FAMILY_HYB_MGGA;
        if first_is_hybrid == second_is_hybrid {
            bail!(
                "`{first_name}+{second_name}` must contain exactly one hybrid meta-GGA component"
            );
        }
        let hybrid = if first_is_hybrid { &first } else { &second };
        let semilocal = if first_is_hybrid { &second } else { &first };
        if hybrid.role() != LibxcFunctionalRole::Exchange
            || semilocal.role() != LibxcFunctionalRole::Correlation
        {
            bail!(
                "`{first_name}+{second_name}` must contain one hybrid exchange component and one correlation component"
            );
        }
        if hybrid.flags & (ffi::XC_FLAGS_HYB_CAMY | ffi::XC_FLAGS_HYB_LCY) != 0 {
            bail!("`{}` requires unsupported Yukawa exchange", hybrid.name);
        }
        if hybrid.flags & ffi::XC_FLAGS_VV10 != 0 {
            bail!("VV10 requires a complete exchange-correlation specification");
        }
        let (omega, alpha, beta) = hybrid.handle.cam_coefficients();
        let range = if omega.abs() > 1.0e-15 || beta.abs() > 1.0e-15 {
            if !allow_range {
                bail!("`{}` is range separated; this interface accepts global hybrids only", hybrid.name);
            }
            let kernel = crate::integrals::range_separated::CoulombKernel::Separated {
                omega,
                short_range: alpha + beta,
                long_range: alpha,
            };
            kernel.validate()?;
            Some(kernel)
        } else {
            None
        };
        let exact_exchange_fraction = if range.is_some() {
            alpha + beta
        } else {
            hybrid.handle.exact_exchange_fraction()
        };
        if !exact_exchange_fraction.is_finite() || exact_exchange_fraction < 0.0
            || (range.is_none() && exact_exchange_fraction == 0.0)
        {
            bail!("`{}` returned an invalid exact-exchange fraction", hybrid.name);
        }

        Ok(Self {
            exchange: first,
            correlation: second,
            name: static_name(&format!("{first_name}+{second_name}")),
            exact_exchange_fraction,
            range,
        })
    }

    /// The full validated radial operator, with ω in bohr⁻¹.
    pub(crate) fn range_separation(&self) -> Option<crate::integrals::range_separated::CoulombKernel> {
        self.range
    }

    pub fn exact_exchange_fraction(&self) -> f64 {
        self.exact_exchange_fraction
    }
}

impl MggaKernelFunctional for LibxcMgga {
    fn supports_kernel(&self) -> bool {
        self.flags & ffi::XC_FLAGS_HAVE_FXC != 0
    }

    /// The polarized meta-GGA second derivatives, straight from LibXC.
    ///
    /// The Laplacian arrays LibXC also fills are allocated and discarded: a
    /// Laplacian-dependent functional is rejected at construction, so its
    /// input is zero and its output cannot contribute. Allocating the buffers
    /// rather than passing null follows the pattern the potential evaluation
    /// next door already uses.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaKernelOutput],
    ) -> Result<()> {
        let points = output.len();
        for (label, slice) in [
            ("rho_alpha", rho_alpha),
            ("rho_beta", rho_beta),
            ("sigma_aa", sigma_aa),
            ("sigma_ab", sigma_ab),
            ("sigma_bb", sigma_bb),
            ("tau_alpha", tau_alpha),
            ("tau_beta", tau_beta),
        ] {
            if slice.len() != points {
                bail!(
                    "polarized meta-GGA kernel input `{label}` has {} points, expected {points}",
                    slice.len()
                );
            }
        }
        if !self.supports_kernel() {
            bail!(
                "LibXC functional `{}` does not provide analytical meta-GGA fxc, so it cannot \
                 be used in a response calculation",
                self.name
            );
        }
        if points == 0 {
            return Ok(());
        }

        let mut rho = vec![0.0; 2 * points];
        let mut sigma = vec![0.0; 3 * points];
        let mut tau = vec![0.0; 2 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
            sigma[3 * point] = sigma_aa[point];
            sigma[3 * point + 1] = sigma_ab[point];
            sigma[3 * point + 2] = sigma_bb[point];
            tau[2 * point] = tau_alpha[point];
            tau[2 * point + 1] = tau_beta[point];
        }
        let laplacian = vec![0.0; 2 * points];
        let mut v2rho2 = vec![0.0; 3 * points];
        let mut v2rhosigma = vec![0.0; 6 * points];
        let mut v2rholapl = vec![0.0; 4 * points];
        let mut v2rhotau = vec![0.0; 4 * points];
        let mut v2sigma2 = vec![0.0; 6 * points];
        let mut v2sigmalapl = vec![0.0; 6 * points];
        let mut v2sigmatau = vec![0.0; 6 * points];
        let mut v2lapl2 = vec![0.0; 3 * points];
        let mut v2lapltau = vec![0.0; 4 * points];
        let mut v2tau2 = vec![0.0; 3 * points];

        // Safety: every buffer has the LibXC-documented polarized meta-GGA
        // length and outlives the call.
        unsafe {
            ffi::xc_mgga_fxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                sigma.as_ptr(),
                laplacian.as_ptr(),
                tau.as_ptr(),
                v2rho2.as_mut_ptr(),
                v2rhosigma.as_mut_ptr(),
                v2rholapl.as_mut_ptr(),
                v2rhotau.as_mut_ptr(),
                v2sigma2.as_mut_ptr(),
                v2sigmalapl.as_mut_ptr(),
                v2sigmatau.as_mut_ptr(),
                v2lapl2.as_mut_ptr(),
                v2lapltau.as_mut_ptr(),
                v2tau2.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let value = MggaKernelOutput {
                v2rho2: std::array::from_fn(|i| v2rho2[3 * point + i]),
                v2rhosigma: std::array::from_fn(|i| v2rhosigma[6 * point + i]),
                v2rhotau: std::array::from_fn(|i| v2rhotau[4 * point + i]),
                v2sigma2: std::array::from_fn(|i| v2sigma2[6 * point + i]),
                v2sigmatau: std::array::from_fn(|i| v2sigmatau[6 * point + i]),
                v2tau2: std::array::from_fn(|i| v2tau2[3 * point + i]),
            };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite polarized meta-GGA second \
                     derivative at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }
    /// The spin-unpolarized meta-GGA second derivatives, straight from LibXC.
    ///
    /// The unpolarized handle writes exactly one value per point into each of
    /// the ten second-derivative arrays, against three per point for `v2rho2`
    /// and six for `v2rhosigma` on the polarized handle next door. The four
    /// Laplacian families are allocated and discarded for the same reason they
    /// are there: a Laplacian-dependent functional never reaches this point.
    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaKernelOutput],
    ) -> Result<()> {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), tau_total.len());
        assert_eq!(density.len(), output.len());
        if !self.supports_kernel() {
            bail!(
                "LibXC functional `{}` does not provide analytical meta-GGA fxc",
                self.name
            );
        }
        let points = output.len();
        if points == 0 {
            return Ok(());
        }
        let laplacian = vec![0.0; points];
        let mut v2rho2 = vec![0.0; points];
        let mut v2rhosigma = vec![0.0; points];
        let mut v2rholapl = vec![0.0; points];
        let mut v2rhotau = vec![0.0; points];
        let mut v2sigma2 = vec![0.0; points];
        let mut v2sigmalapl = vec![0.0; points];
        let mut v2sigmatau = vec![0.0; points];
        let mut v2lapl2 = vec![0.0; points];
        let mut v2lapltau = vec![0.0; points];
        let mut v2tau2 = vec![0.0; points];

        // Safety: the spin-unpolarized handle reads one rho, one sigma, one
        // Laplacian and one tau per point, and writes one value into each of
        // the ten second-derivative arrays per point.
        let sigma_total = self.restricted_tpss_sigma(density, sigma_total, tau_total);
        unsafe {
            ffi::xc_mgga_fxc(
                self.unpolarized_handle.pointer,
                points,
                density.as_ptr(),
                sigma_total.as_ptr(),
                laplacian.as_ptr(),
                tau_total.as_ptr(),
                v2rho2.as_mut_ptr(),
                v2rhosigma.as_mut_ptr(),
                v2rholapl.as_mut_ptr(),
                v2rhotau.as_mut_ptr(),
                v2sigma2.as_mut_ptr(),
                v2sigmalapl.as_mut_ptr(),
                v2sigmatau.as_mut_ptr(),
                v2lapl2.as_mut_ptr(),
                v2lapltau.as_mut_ptr(),
                v2tau2.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let value = RestrictedMggaKernelOutput {
                density_density: v2rho2[point],
                density_sigma: v2rhosigma[point],
                density_tau: v2rhotau[point],
                sigma_sigma: v2sigma2[point],
                sigma_tau: v2sigmatau[point],
                tau_tau: v2tau2[point],
            };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite restricted meta-GGA second \
                     derivative at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }
}

impl MggaThirdDerivativeFunctional for LibxcMgga {
    /// The r²SCAN implementations have separate charge and spin Taylor
    /// expansions for the orders unavailable through the C interface.
    fn supports_restricted_third_derivatives(&self) -> bool {
        self.supports_third_derivatives()
    }

    /// The spin-unpolarized meta-GGA third derivatives in atomic units.
    ///
    /// One value per point per array, and the ten Laplacian families are
    /// allocated and discarded exactly as the polarized path does.
    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaThirdDerivativeOutput],
    ) -> Result<()> {
        assert_eq!(density.len(), sigma_total.len());
        assert_eq!(density.len(), tau_total.len());
        assert_eq!(density.len(), output.len());
        if self.has_restricted_r2scan() {
            return self.r2scan_kxc(density, sigma_total, tau_total, output);
        }
        if !self.supports_third_derivatives() {
            bail!(
                "LibXC functional `{}` does not provide analytical meta-GGA kxc",
                self.name
            );
        }
        let points = output.len();
        if points == 0 {
            return Ok(());
        }
        let laplacian = vec![0.0; points];
        let mut v3rho3 = vec![0.0; points];
        let mut v3rho2sigma = vec![0.0; points];
        let mut v3rho2lapl = vec![0.0; points];
        let mut v3rho2tau = vec![0.0; points];
        let mut v3rhosigma2 = vec![0.0; points];
        let mut v3rhosigmalapl = vec![0.0; points];
        let mut v3rhosigmatau = vec![0.0; points];
        let mut v3rholapl2 = vec![0.0; points];
        let mut v3rholapltau = vec![0.0; points];
        let mut v3rhotau2 = vec![0.0; points];
        let mut v3sigma3 = vec![0.0; points];
        let mut v3sigma2lapl = vec![0.0; points];
        let mut v3sigma2tau = vec![0.0; points];
        let mut v3sigmalapl2 = vec![0.0; points];
        let mut v3sigmalapltau = vec![0.0; points];
        let mut v3sigmatau2 = vec![0.0; points];
        let mut v3lapl3 = vec![0.0; points];
        let mut v3lapl2tau = vec![0.0; points];
        let mut v3lapltau2 = vec![0.0; points];
        let mut v3tau3 = vec![0.0; points];

        // Safety: the spin-unpolarized handle reads one rho, one sigma, one
        // Laplacian and one tau per point, and writes one value into each of
        // the twenty third-derivative arrays per point.
        let sigma_total = self.restricted_tpss_sigma(density, sigma_total, tau_total);
        unsafe {
            ffi::xc_mgga_kxc(
                self.unpolarized_handle.pointer,
                points,
                density.as_ptr(),
                sigma_total.as_ptr(),
                laplacian.as_ptr(),
                tau_total.as_ptr(),
                v3rho3.as_mut_ptr(),
                v3rho2sigma.as_mut_ptr(),
                v3rho2lapl.as_mut_ptr(),
                v3rho2tau.as_mut_ptr(),
                v3rhosigma2.as_mut_ptr(),
                v3rhosigmalapl.as_mut_ptr(),
                v3rhosigmatau.as_mut_ptr(),
                v3rholapl2.as_mut_ptr(),
                v3rholapltau.as_mut_ptr(),
                v3rhotau2.as_mut_ptr(),
                v3sigma3.as_mut_ptr(),
                v3sigma2lapl.as_mut_ptr(),
                v3sigma2tau.as_mut_ptr(),
                v3sigmalapl2.as_mut_ptr(),
                v3sigmalapltau.as_mut_ptr(),
                v3sigmatau2.as_mut_ptr(),
                v3lapl3.as_mut_ptr(),
                v3lapl2tau.as_mut_ptr(),
                v3lapltau2.as_mut_ptr(),
                v3tau3.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let value = RestrictedMggaThirdDerivativeOutput {
                rrr: v3rho3[point],
                rrs: v3rho2sigma[point],
                rrt: v3rho2tau[point],
                rss: v3rhosigma2[point],
                rst: v3rhosigmatau[point],
                rtt: v3rhotau2[point],
                sss: v3sigma3[point],
                sst: v3sigma2tau[point],
                stt: v3sigmatau2[point],
                ttt: v3tau3[point],
            };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite restricted meta-GGA third \
                     derivative at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }
    fn supports_third_derivatives(&self) -> bool {
        self.flags & ffi::XC_FLAGS_HAVE_KXC != 0 || self.has_restricted_r2scan()
    }

    /// The polarized meta-GGA third derivatives, with a direct spin
    /// expansion for r²SCAN where LibXC only supplies the kernel.
    ///
    /// LibXC fills twenty arrays; the ten involving the density Laplacian are
    /// allocated and discarded, exactly as the second-derivative evaluation
    /// next door does, because a Laplacian-dependent functional is rejected at
    /// construction and its input is zero.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaThirdDerivativeOutput],
    ) -> Result<()> {
        let points = output.len();
        for (label, slice) in [
            ("rho_alpha", rho_alpha),
            ("rho_beta", rho_beta),
            ("sigma_aa", sigma_aa),
            ("sigma_ab", sigma_ab),
            ("sigma_bb", sigma_bb),
            ("tau_alpha", tau_alpha),
            ("tau_beta", tau_beta),
        ] {
            if slice.len() != points {
                bail!(
                    "polarized meta-GGA third-derivative input `{label}` has {} points, \
                     expected {points}",
                    slice.len()
                );
            }
        }
        if self.has_restricted_r2scan() {
            for (p, value) in output.iter_mut().enumerate() {
                *value = self.r2scan_spin_kxc([
                    rho_alpha[p],
                    rho_beta[p],
                    sigma_aa[p],
                    sigma_ab[p],
                    sigma_bb[p],
                    tau_alpha[p],
                    tau_beta[p],
                ])?;
            }
            return Ok(());
        }
        if !self.supports_third_derivatives() {
            bail!(
                "LibXC functional `{}` does not provide analytical meta-GGA kxc, so it cannot \
                 supply the third derivatives an excited-state gradient needs",
                self.name
            );
        }
        if points == 0 {
            return Ok(());
        }

        let mut rho = vec![0.0; 2 * points];
        let mut sigma = vec![0.0; 3 * points];
        let mut tau = vec![0.0; 2 * points];
        for point in 0..points {
            rho[2 * point] = rho_alpha[point];
            rho[2 * point + 1] = rho_beta[point];
            sigma[3 * point] = sigma_aa[point];
            sigma[3 * point + 1] = sigma_ab[point];
            sigma[3 * point + 2] = sigma_bb[point];
            tau[2 * point] = tau_alpha[point];
            tau[2 * point + 1] = tau_beta[point];
        }
        let laplacian = vec![0.0; 2 * points];
        let mut v3rho3 = vec![0.0; 4 * points];
        let mut v3rho2sigma = vec![0.0; 9 * points];
        let mut v3rho2lapl = vec![0.0; 6 * points];
        let mut v3rho2tau = vec![0.0; 6 * points];
        let mut v3rhosigma2 = vec![0.0; 12 * points];
        let mut v3rhosigmalapl = vec![0.0; 12 * points];
        let mut v3rhosigmatau = vec![0.0; 12 * points];
        let mut v3rholapl2 = vec![0.0; 6 * points];
        let mut v3rholapltau = vec![0.0; 8 * points];
        let mut v3rhotau2 = vec![0.0; 6 * points];
        let mut v3sigma3 = vec![0.0; 10 * points];
        let mut v3sigma2lapl = vec![0.0; 12 * points];
        let mut v3sigma2tau = vec![0.0; 12 * points];
        let mut v3sigmalapl2 = vec![0.0; 9 * points];
        let mut v3sigmalapltau = vec![0.0; 12 * points];
        let mut v3sigmatau2 = vec![0.0; 9 * points];
        let mut v3lapl3 = vec![0.0; 4 * points];
        let mut v3lapl2tau = vec![0.0; 6 * points];
        let mut v3lapltau2 = vec![0.0; 6 * points];
        let mut v3tau3 = vec![0.0; 4 * points];

        // Safety: every buffer has the LibXC-documented polarized meta-GGA
        // length and outlives the call.
        unsafe {
            ffi::xc_mgga_kxc(
                self.handle.pointer,
                points,
                rho.as_ptr(),
                sigma.as_ptr(),
                laplacian.as_ptr(),
                tau.as_ptr(),
                v3rho3.as_mut_ptr(),
                v3rho2sigma.as_mut_ptr(),
                v3rho2lapl.as_mut_ptr(),
                v3rho2tau.as_mut_ptr(),
                v3rhosigma2.as_mut_ptr(),
                v3rhosigmalapl.as_mut_ptr(),
                v3rhosigmatau.as_mut_ptr(),
                v3rholapl2.as_mut_ptr(),
                v3rholapltau.as_mut_ptr(),
                v3rhotau2.as_mut_ptr(),
                v3sigma3.as_mut_ptr(),
                v3sigma2lapl.as_mut_ptr(),
                v3sigma2tau.as_mut_ptr(),
                v3sigmalapl2.as_mut_ptr(),
                v3sigmalapltau.as_mut_ptr(),
                v3sigmatau2.as_mut_ptr(),
                v3lapl3.as_mut_ptr(),
                v3lapl2tau.as_mut_ptr(),
                v3lapltau2.as_mut_ptr(),
                v3tau3.as_mut_ptr(),
            );
        }

        for point in 0..points {
            let value = MggaThirdDerivativeOutput {
                v3rho3: std::array::from_fn(|i| v3rho3[4 * point + i]),
                v3rho2sigma: std::array::from_fn(|i| v3rho2sigma[9 * point + i]),
                v3rho2tau: std::array::from_fn(|i| v3rho2tau[6 * point + i]),
                v3rhosigma2: std::array::from_fn(|i| v3rhosigma2[12 * point + i]),
                v3rhosigmatau: std::array::from_fn(|i| v3rhosigmatau[12 * point + i]),
                v3rhotau2: std::array::from_fn(|i| v3rhotau2[6 * point + i]),
                v3sigma3: std::array::from_fn(|i| v3sigma3[10 * point + i]),
                v3sigma2tau: std::array::from_fn(|i| v3sigma2tau[12 * point + i]),
                v3sigmatau2: std::array::from_fn(|i| v3sigmatau2[9 * point + i]),
                v3tau3: std::array::from_fn(|i| v3tau3[4 * point + i]),
            };
            if !value.is_finite() {
                bail!(
                    "LibXC functional `{}` returned a non-finite polarized meta-GGA third \
                     derivative at point {point}",
                    self.name
                );
            }
            output[point] = value;
        }
        Ok(())
    }
}

impl MggaKernelFunctional for LibxcMggaPair {
    /// True only when **both** halves provide them.
    fn supports_kernel(&self) -> bool {
        self.exchange.supports_kernel() && self.correlation.supports_kernel()
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaKernelOutput],
    ) -> Result<()> {
        self.exchange.evaluate_spin_kernel_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
        )?;
        let mut correlation = vec![MggaKernelOutput::default(); output.len()];
        self.correlation.evaluate_spin_kernel_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            tau_alpha,
            tau_beta,
            &mut correlation,
        )?;
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
        Ok(())
    }
    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaKernelOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_restricted_kernel_batch(density, sigma_total, tau_total, output)?;
        let mut correlation = vec![RestrictedMggaKernelOutput::default(); output.len()];
        self.correlation.evaluate_restricted_kernel_batch(
            density,
            sigma_total,
            tau_total,
            &mut correlation,
        )?;
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
        Ok(())
    }
}

impl MggaThirdDerivativeFunctional for LibxcMggaPair {
    /// Both local components must support the same spin-summed derivative.
    fn supports_restricted_third_derivatives(&self) -> bool {
        self.exchange.supports_restricted_third_derivatives()
            && self.correlation.supports_restricted_third_derivatives()
    }

    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaThirdDerivativeOutput],
    ) -> Result<()> {
        self.exchange
            .evaluate_restricted_third_derivative_batch(density, sigma_total, tau_total, output)?;
        let mut correlation = vec![RestrictedMggaThirdDerivativeOutput::default(); output.len()];
        self.correlation.evaluate_restricted_third_derivative_batch(
            density,
            sigma_total,
            tau_total,
            &mut correlation,
        )?;
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
        Ok(())
    }
    /// True only when **both** halves provide them.
    fn supports_third_derivatives(&self) -> bool {
        self.exchange.supports_third_derivatives()
            && self.correlation.supports_third_derivatives()
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaThirdDerivativeOutput],
    ) -> Result<()> {
        self.exchange.evaluate_spin_third_derivative_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
        )?;
        let mut correlation = vec![MggaThirdDerivativeOutput::default(); output.len()];
        self.correlation.evaluate_spin_third_derivative_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            tau_alpha,
            tau_beta,
            &mut correlation,
        )?;
        for (value, correction) in output.iter_mut().zip(correlation) {
            *value = value.add(correction);
        }
        Ok(())
    }
}

impl MggaFunctional for LibxcMggaPair {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput {
        self.exchange
            .evaluate(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
            )
            .add(self.correlation.evaluate(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
            ))
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaOutput],
    ) {
        self.exchange.evaluate_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
        );
        let mut second = vec![MggaOutput::default(); output.len()];
        self.correlation.evaluate_batch(
            rho_alpha,
            rho_beta,
            sigma_aa,
            sigma_ab,
            sigma_bb,
            tau_alpha,
            tau_beta,
            &mut second,
        );
        for point in 0..output.len() {
            output[point] = output[point].add(second[point]);
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [MggaOutput],
    ) {
        self.exchange
            .evaluate_restricted_batch(density, sigma_total, tau_total, output);
        let mut second = vec![MggaOutput::default(); output.len()];
        self.correlation
            .evaluate_restricted_batch(density, sigma_total, tau_total, &mut second);
        for point in 0..output.len() {
            output[point] = output[point].add(second[point]);
        }
    }
}

/// A complete pure tau-meta-GGA selected by a runtime LibXC specification.
#[derive(Clone, Debug)]
pub enum LibxcAssembledMgga {
    Single(LibxcMgga),
    Pair(LibxcMggaPair),
}

impl LibxcAssembledMgga {
    pub fn parse(spec: &str) -> Result<Self> {
        let parts = spec.split('+').map(str::trim).collect::<Vec<_>>();
        match parts.as_slice() {
            [single] if !single.is_empty() => {
                let functional = LibxcMgga::new(single)?;
                if functional.role() != LibxcFunctionalRole::Complete {
                    let (supplied, missing) = if functional.role().supplies_exchange() {
                        ("exchange", "correlation")
                    } else {
                        ("correlation", "exchange")
                    };
                    bail!(
                        "`{single}` supplies only {supplied}, not a complete method; combine it with a {missing} functional using `+`"
                    );
                }
                Ok(Self::Single(functional))
            }
            [first, second] if !first.is_empty() && !second.is_empty() => {
                Ok(Self::Pair(LibxcMggaPair::new(first, second)?))
            }
            _ => bail!(
                "`{spec}` is not a valid LibXC meta-GGA specification; use one complete name or two names joined by `+`"
            ),
        }
    }
}

impl MggaThirdDerivativeFunctional for LibxcAssembledMgga {
    /// Share the Pauli-coordinate chain rule with the analytical Hessian.
    /// In SCAN tails, differentiating a raw tau partial before contracting
    /// both transition legs can corrupt the numerical gradient reference.
    fn evaluate_restricted_potential_curvature(
        &self,
        density: &[f64],
        sigma: &[f64],
        tau: &[f64],
        kernels: &[RestrictedMggaKernelOutput],
        fields: &dyn Fn(usize) -> ([f64; 3], [f64; 5]),
    ) -> Result<Vec<[f64; 5]>> {
        anyhow::ensure!(
            [sigma.len(), tau.len(), kernels.len()]
                .iter()
                .all(|&n| n == density.len()),
            "inconsistent restricted meta-GGA curvature batch lengths"
        );
        if let Some(partials) = self.orbital_partials(density, sigma, tau) {
            return partials
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let ([x, y, z], q) = fields(i);
                    let d = [density[i], x, y, z, tau[i]];
                    let kqq = a.changes::<0>(&d, &[0.; 5], &q).1;
                    if !kqq.iter().all(|v| v.is_finite()) {
                        bail!("non-finite SCAN singlet potential curvature at batch point {i}");
                    }
                    Ok(kqq)
                })
                .collect();
        }
        match self {
            Self::Single(f) => {
                f.evaluate_restricted_potential_curvature(density, sigma, tau, kernels, fields)
            }
            Self::Pair(f) => {
                f.evaluate_restricted_potential_curvature(density, sigma, tau, kernels, fields)
            }
        }
    }

    /// Select the unpolarized capability of the actual component set.
    fn supports_restricted_third_derivatives(&self) -> bool {
        match self {
            Self::Single(f) => f.supports_restricted_third_derivatives(),
            Self::Pair(f) => f.supports_restricted_third_derivatives(),
        }
    }

    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaThirdDerivativeOutput],
    ) -> Result<()> {
        match self {
            Self::Single(functional) => functional.evaluate_restricted_third_derivative_batch(
                density,
                sigma_total,
                tau_total,
                output,
            ),
            Self::Pair(pair) => pair.evaluate_restricted_third_derivative_batch(
                density,
                sigma_total,
                tau_total,
                output,
            ),
        }
    }
    fn supports_third_derivatives(&self) -> bool {
        match self {
            Self::Single(functional) => functional.supports_third_derivatives(),
            Self::Pair(pair) => pair.supports_third_derivatives(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaThirdDerivativeOutput],
    ) -> Result<()> {
        match self {
            Self::Single(functional) => functional.evaluate_spin_third_derivative_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
            Self::Pair(pair) => pair.evaluate_spin_third_derivative_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
        }
    }
}

impl MggaKernelFunctional for LibxcAssembledMgga {
    fn supports_kernel(&self) -> bool {
        match self {
            Self::Single(functional) => functional.supports_kernel(),
            Self::Pair(pair) => pair.supports_kernel(),
        }
    }

    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaKernelOutput],
    ) -> Result<()> {
        match self {
            Self::Single(functional) => functional.evaluate_spin_kernel_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
            Self::Pair(pair) => pair.evaluate_spin_kernel_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
        }
    }
    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaKernelOutput],
    ) -> Result<()> {
        match self {
            Self::Single(functional) => functional
                .evaluate_restricted_kernel_batch(density, sigma_total, tau_total, output),
            Self::Pair(pair) => {
                pair.evaluate_restricted_kernel_batch(density, sigma_total, tau_total, output)
            }
        }
    }
}

impl MggaFunctional for LibxcAssembledMgga {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Single(functional) => functional.name(),
            Self::Pair(pair) => pair.name(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput {
        match self {
            Self::Single(functional) => functional.evaluate(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
            ),
            Self::Pair(pair) => pair.evaluate(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaOutput],
    ) {
        match self {
            Self::Single(functional) => functional.evaluate_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
            Self::Pair(pair) => pair.evaluate_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [MggaOutput],
    ) {
        match self {
            Self::Single(functional) => {
                functional.evaluate_restricted_batch(density, sigma_total, tau_total, output)
            }
            Self::Pair(pair) => {
                pair.evaluate_restricted_batch(density, sigma_total, tau_total, output)
            }
        }
    }
}

/// A complete full-range hybrid tau-meta-GGA selected from either one fused
/// LibXC functional or a hybrid-exchange plus correlation pair.
#[derive(Clone, Debug)]
pub enum LibxcAssembledHybridMgga {
    Single(LibxcHybridMgga),
    Pair(LibxcMggaPair),
}

impl LibxcAssembledHybridMgga {
    /// Ground-state adapter shared by SCF, forces and CPKS. Keep the
    /// public `parse` path global-only for scalar-exchange response code.
    pub(crate) fn parse_for_scf(spec: &str) -> Result<Self> {
        match spec.split_once('+') {
            Some((x, c)) => Ok(Self::Pair(LibxcMggaPair::hybrid(x.trim(), c.trim(), true)?)),
            None => Ok(Self::Single(LibxcHybridMgga::new_for_scf(spec.trim())?)),
        }
    }

    /// The SR fraction alone does not determine the exchange operator.
    pub(crate) fn range_separation(&self) -> Option<crate::integrals::range_separated::CoulombKernel> {
        match self {
            Self::Single(f) => f.range_separation(),
            Self::Pair(f) => f.range_separation(),
        }
    }

    /// Only complete hybrid τ-meta-GGAs can carry VV10 in this adapter.
    pub(crate) fn vv10_parameters(&self) -> Result<Option<crate::correlation::dft::vv10::Vv10Parameters>> {
        match self {
            Self::Single(f) => f.vv10_parameters(),
            Self::Pair(_) => Ok(None),
        }
    }

    pub fn parse(spec: &str) -> Result<Self> {
        let parts = spec.split('+').map(str::trim).collect::<Vec<_>>();
        match parts.as_slice() {
            [single] if !single.is_empty() => {
                Ok(Self::Single(LibxcHybridMgga::new(single)?))
            }
            [first, second] if !first.is_empty() && !second.is_empty() => Ok(Self::Pair(
                LibxcMggaPair::new_global_hybrid(first, second)?,
            )),
            _ => bail!(
                "`{spec}` is not a valid LibXC hybrid meta-GGA specification; use one complete name or a hybrid-exchange and correlation pair joined by `+`"
            ),
        }
    }

    pub fn exact_exchange_fraction(&self) -> f64 {
        match self {
            Self::Single(functional) => functional.exact_exchange_fraction(),
            Self::Pair(pair) => pair.exact_exchange_fraction(),
        }
    }
}

/// Second derivatives of a hybrid meta-GGA, delegated to its semilocal part.
///
/// A global hybrid's exchange-correlation kernel *is* its semilocal kernel:
/// the exact-exchange fraction multiplies a separate Hartree-Fock-like term
/// that the response operator handles itself, and LibXC's `xc_mgga_fxc`
/// returns exactly the semilocal piece for a hybrid functional. So there is
/// nothing to add here beyond forwarding, and adding anything would
/// double-count the exchange.
impl MggaKernelFunctional for LibxcHybridMgga {
    fn supports_kernel(&self) -> bool {
        self.semilocal.supports_kernel()
    }

    fn evaluate_spin_kernel_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaKernelOutput],
    ) -> Result<()> {
        self.semilocal.evaluate_spin_kernel_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
        )
    }
    fn evaluate_restricted_kernel_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaKernelOutput],
    ) -> Result<()> {
        self.semilocal
            .evaluate_restricted_kernel_batch(density, sigma_total, tau_total, output)
    }
}

/// Third derivatives of a hybrid meta-GGA, delegated for the same reason.
impl MggaThirdDerivativeFunctional for LibxcHybridMgga {
    /// Fock exchange is differentiated separately from the local part.
    fn supports_restricted_third_derivatives(&self) -> bool {
        self.semilocal.supports_restricted_third_derivatives()
    }

    fn evaluate_restricted_third_derivative_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [RestrictedMggaThirdDerivativeOutput],
    ) -> Result<()> {
        self.semilocal.evaluate_restricted_third_derivative_batch(
            density,
            sigma_total,
            tau_total,
            output,
        )
    }
    fn supports_third_derivatives(&self) -> bool {
        self.semilocal.supports_third_derivatives()
    }

    fn evaluate_spin_third_derivative_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaThirdDerivativeOutput],
    ) -> Result<()> {
        self.semilocal.evaluate_spin_third_derivative_batch(
            rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
        )
    }
}

impl MggaFunctional for LibxcAssembledHybridMgga {
    /// This implementation has no adjustable parameters beyond its name.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        Some(Vec::new())
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Single(functional) => functional.name(),
            Self::Pair(pair) => pair.name(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        rho_alpha: f64,
        rho_beta: f64,
        sigma_aa: f64,
        sigma_ab: f64,
        sigma_bb: f64,
        tau_alpha: f64,
        tau_beta: f64,
    ) -> MggaOutput {
        match self {
            Self::Single(functional) => functional.evaluate(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
            ),
            Self::Pair(pair) => pair.evaluate(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_batch(
        &self,
        rho_alpha: &[f64],
        rho_beta: &[f64],
        sigma_aa: &[f64],
        sigma_ab: &[f64],
        sigma_bb: &[f64],
        tau_alpha: &[f64],
        tau_beta: &[f64],
        output: &mut [MggaOutput],
    ) {
        match self {
            Self::Single(functional) => functional.evaluate_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
            Self::Pair(pair) => pair.evaluate_batch(
                rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb, tau_alpha, tau_beta, output,
            ),
        }
    }

    fn evaluate_restricted_batch(
        &self,
        density: &[f64],
        sigma_total: &[f64],
        tau_total: &[f64],
        output: &mut [MggaOutput],
    ) {
        match self {
            Self::Single(functional) => {
                functional.evaluate_restricted_batch(density, sigma_total, tau_total, output)
            }
            Self::Pair(pair) => {
                pair.evaluate_restricted_batch(density, sigma_total, tau_total, output)
            }
        }
    }
}
