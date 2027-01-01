//! Names shared by the SCF driver and RI-JK derivative eligibility.
//! Keep one resolution for each electronic functional, including aliases
//! that supply a custom basis or empirical corrections in the job driver.

/// Return the LibXC name or exchange-correlation pair used for the given
/// input name. The caller handles native methods such as PBEh-3c and raw
/// LibXC IDs separately. The composite recipes also require their usual
/// basis, dispersion and nonlocal settings before evaluating the energy.
pub fn named_libxc_method(name: &str) -> Option<&'static str> {
    if let Some(method) = super::range_separated_methods::resolve(name) {
        return Some(method.libxc);
    }
    let normalized = name.to_ascii_lowercase().replace(['-', '_', '/'], "");
    Some(match normalized.as_str() {
        "camb3lyp" => "hyb_gga_xc_cam_b3lyp",
        "lcwpbe" => "hyb_gga_xc_lc_wpbe",
        "hse03" => "hyb_gga_xc_hse03",
        "hse06" => "hyb_gga_xc_hse06",
        "wb97" => "hyb_gga_xc_wb97",
        "wb97x" => "hyb_gga_xc_wb97x",
        "wb97xv" => "hyb_gga_xc_wb97x_v",
        "pbe" => "gga_x_pbe+gga_c_pbe",
        "blyp" => "gga_x_b88+gga_c_lyp",
        "pw91" => "gga_x_pw91+gga_c_pw91",
        "pbesol" => "gga_x_pbe_sol+gga_c_pbe_sol",
        "rpbe" => "gga_x_rpbe+gga_c_pbe",
        "revpbe" => "gga_x_pbe_r+gga_c_pbe",
        "olyp" => "gga_x_optx+gga_c_lyp",
        "am05" => "gga_x_am05+gga_c_am05",
        "pbeint" => "gga_x_pbeint+gga_c_pbeint",
        "bp86" => "gga_x_b88+gga_c_p86",
        "xlyp" => "gga_xc_xlyp",
        "hcth407" => "gga_xc_hcth_407",
        "hcth147" => "gga_xc_hcth_147",
        "hcth120" => "gga_xc_hcth_120",
        "hcth93" => "gga_xc_hcth_93",
        "mpwlyp1w" | "mpwlyp" => "gga_xc_mpwlyp1w",
        "sogga11" => "gga_x_sogga11+gga_c_sogga11",
        "n12" => "gga_x_n12+gga_c_n12",
        "gam" => "gga_x_gam+gga_c_gam",
        "mohlyp" => "gga_xc_mohlyp",
        "th1" => "gga_xc_th1",
        "th2" => "gga_xc_th2",
        "edf1" => "gga_xc_edf1",
        "vv10" => "gga_xc_vv10",
        "kt2" => "gga_xc_kt2",
        // B97-3c's refitted mB97 GGA. This alias only resolves the
        // *functional*; the composite method's basis and its two
        // semi-classical corrections are filled in by
        // `apply_b97_3c_composite_defaults`. Keeping the user-facing name
        // "b97-3c" (rather than the raw LibXC spec) also matters because the
        // D3 and gCP/SRB parameter lookups normalize the functional string to
        // "b973c" to find their published B97-3c entries.
        "b973c" => "gga_xc_b97_3c",
        // B3LYP-3c's exchange-correlation functional is *unmodified* B3LYP
        // (unlike PBEh-3c, which reparametrizes its inner PBE exchange and
        // correlation -- see `Pbeh3cGga`); the "3c" here is entirely the
        // def2-mSVP basis plus D3(BJ)+ATM plus a generic (non-damped) gCP
        // correction. See `apply_b3lyp_3c_composite_defaults` for the rest
        // of the recipe. Uses the VWN5 variant ("b3lyp5"), confirmed
        // against ORCA 6.1.1's own B3LYP-3c ("LDA part of GGA corr. ...
        // VWN-5" in its SCF settings block) -- LibXC's bare
        // `hyb_gga_xc_b3lyp` uses VWN_RPA instead and gave a ~0.1 Ha total
        // energy mismatch against ORCA on propanal, confirming they are not
        // interchangeable here.
        "b3lyp3c" => "hyb_gga_xc_b3lyp5",
        "pbe0" | "pbeh" => "hyb_gga_xc_pbeh",
        "b3lyp" => "hyb_gga_xc_b3lyp",
        "b3lyp3" => "hyb_gga_xc_b3lyp3",
        "b3lyp5" => "hyb_gga_xc_b3lyp5",
        "revb3lyp" => "hyb_gga_xc_revb3lyp",
        "b3lyps" => "hyb_gga_xc_b3lyps",
        "mb3lyprc04" => "hyb_gga_xc_mb3lyp_rc04",
        "b3lypmcm1" => "hyb_gga_xc_b3lyp_mcm1",
        "b3lypmcm2" => "hyb_gga_xc_b3lyp_mcm2",
        "b5050lyp" => "hyb_gga_xc_b5050lyp",
        "bhandhlyp" | "bhlyp" => "hyb_gga_xc_bhandhlyp",
        "b3pw91" => "hyb_gga_xc_b3pw91",
        "b3p86" => "hyb_gga_xc_b3p86",
        "mpw1pw" | "mpw1pw91" => "hyb_gga_xc_mpw1pw",
        "mpw1pbe" => "hyb_gga_xc_mpw1pbe",
        "mpw1lyp" => "hyb_gga_xc_mpw1lyp",
        "mpw1k" => "hyb_gga_xc_mpw1k",
        "x3lyp" => "hyb_gga_xc_x3lyp",
        "pbe013" => "hyb_gga_xc_pbe0_13",
        "pbe38" => "hyb_gga_xc_pbe38",
        "pbe50" => "hyb_gga_xc_pbe50",
        "pbe2x" => "hyb_gga_xc_pbe_2x",
        "b97" => "hyb_gga_xc_b97",
        "b971" => "hyb_gga_xc_b97_1",
        "b972" => "hyb_gga_xc_b97_2",
        "b973" => "hyb_gga_xc_b97_3",
        "b1lyp" => "hyb_gga_xc_b1lyp",
        "b1pw91" => "hyb_gga_xc_b1pw91",
        "scan" => "mgga_x_scan+mgga_c_scan",
        "scan0" => "hyb_mgga_x_scan0+mgga_c_scan",
        "revtpss" => "mgga_x_revtpss+mgga_c_revtpss",
        "b1b95" => "hyb_mgga_xc_b88b95",
        "pw6b95" => "hyb_mgga_xc_pw6b95",
        "r2scan" => "mgga_x_r2scan+mgga_c_r2scan",
        // r2SCAN-3c uses the SAME, unmodified r2SCAN functional as plain
        // r2SCAN (confirmed against Psi4's own r2scan-3c definition:
        // x_functionals MGGA_X_R2SCAN, c_functionals MGGA_C_R2SCAN, no
        // refitting) -- unlike B97-3c, the "3c" here is entirely about the
        // basis/D4/gCP recipe, not the functional itself. See
        // `apply_r2scan_3c_composite_defaults` for the rest of the recipe.
        "r2scan3c" => "mgga_x_r2scan+mgga_c_r2scan",
        "tpss" => "mgga_x_tpss+mgga_c_tpss",
        "m06l" => "mgga_x_m06_l+mgga_c_m06_l",
        "m05" => "hyb_mgga_x_m05+mgga_c_m05",
        "m052x" => "hyb_mgga_x_m05_2x+mgga_c_m05_2x",
        "m06" => "hyb_mgga_x_m06+mgga_c_m06",
        "m062x" => "hyb_mgga_x_m06_2x+mgga_c_m06_2x",
        "m06hf" => "hyb_mgga_x_m06_hf+mgga_c_m06_hf",
        "m08hx" => "hyb_mgga_x_m08_hx+mgga_c_m08_hx",
        "m08so" => "hyb_mgga_x_m08_so+mgga_c_m08_so",
        "revm06" => "hyb_mgga_x_revm06+mgga_c_revm06",
        "mn15" => "hyb_mgga_x_mn15+mgga_c_mn15",
        "tpssh" => "hyb_mgga_xc_tpssh",
        "revtpssh" => "hyb_mgga_xc_revtpssh",
        "tpss0" => "hyb_mgga_xc_tpss0",
        "r2scanh" => "hyb_mgga_xc_r2scanh",
        "r2scan0" => "hyb_mgga_xc_r2scan0",
        "r2scan50" => "hyb_mgga_xc_r2scan50",
        _ => return None,
    })
}
