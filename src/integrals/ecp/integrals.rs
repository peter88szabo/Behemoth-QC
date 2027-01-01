//! Shared scalar ECP API and safe ownership/normalization around libecpint.
use super::EcpBackend;
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
#[cfg(feature = "libecpint")]
use behemoth_libecpint_sys::{behemoth_ecp_compute, Center, Shell, Term};
use ndarray::Array2;

/// Return the scalar short-range/local-plus-projector ECP AO matrix in Hartree.
/// The effective-charge Coulomb tail is deliberately excluded to avoid counting
/// it twice when this matrix is added to ordinary nuclear attraction.
pub fn matrix(molecule: &Molecule) -> Result<Array2<f64>> {
    matrix_with_backend(molecule, molecule.method.ecp_backend)
}

/// Return dV_ECP/dR for each atom and axis, in Hartree/bohr, in Cartesian AOs.
/// Both Gaussian centres and the potential centre move with their owner atoms.
pub fn derivative_matrices(molecule: &Molecule) -> Result<Vec<Array2<f64>>> {
    derivative_matrices_with_backend(molecule, molecule.method.ecp_backend)
}

/// Evaluate values with an explicit engine, useful for independent validation
/// without modifying a molecular model or global process state.
pub fn matrix_with_backend(molecule: &Molecule, backend: EcpBackend) -> Result<Array2<f64>> {
    Ok(evaluate(molecule, false, backend)?.remove(0))
}

/// Evaluate dV/dR using an explicitly selected engine, in the same Cartesian
/// order and Hartree/bohr units as the default molecular gradient path.
pub fn derivative_matrices_with_backend(
    molecule: &Molecule,
    backend: EcpBackend,
) -> Result<Vec<Array2<f64>>> {
    evaluate(molecule, true, backend)
}

/// Dispatch values and forces through the SAME selected operator backend.
fn evaluate(
    molecule: &Molecule,
    derivative: bool,
    backend: EcpBackend,
) -> Result<Vec<Array2<f64>>> {
    match backend.resolved()? {
        EcpBackend::NativeRust => super::native::evaluate(molecule, derivative),
        EcpBackend::Libecpint => evaluate_libecpint(molecule, usize::from(derivative)),
        EcpBackend::Auto => unreachable!("resolved backend"),
    }
}

/// Analytical second nuclear derivatives of the scalar ECP matrix, in
/// Hartree/bohr². Matrix index is i*(3N)+j for coordinates i,j in atom/xyz
/// order. This is the operator Hessian; a total molecular energy Hessian
/// additionally needs all other integral derivatives and electronic response.
pub fn second_derivative_matrices(molecule: &Molecule) -> Result<Vec<Array2<f64>>> {
    second_derivative_matrices_with_backend(molecule, molecule.method.ecp_backend)
}

/// Explicit engine selection for independent scalar ECP Hessian validation.
pub fn second_derivative_matrices_with_backend(
    molecule: &Molecule,
    backend: EcpBackend,
) -> Result<Vec<Array2<f64>>> {
    match backend.resolved()? {
        EcpBackend::NativeRust => super::native::evaluate_order(molecule, 2),
        EcpBackend::Libecpint => evaluate_libecpint(molecule, 2),
        EcpBackend::Auto => unreachable!("resolved backend"),
    }
}

/// Contract a Cartesian spin-summed density/response weight with ECP derivatives.
/// The full matrix contraction includes both off-diagonal entries exactly once;
/// no extra factor of two for spin or symmetry is applied here.
pub fn contract_gradient(molecule: &Molecule, weight: &Array2<f64>) -> Result<Vec<[f64; 3]>> {
    let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
    if !molecule.has_ecp() {
        return Ok(gradient);
    }
    for (coordinate, derivative) in derivative_matrices(molecule)?.iter().enumerate() {
        ensure!(
            derivative.dim() == weight.dim(),
            "ECP derivative density must be in the Cartesian AO basis"
        );
        gradient[coordinate / 3][coordinate % 3] = derivative
            .iter()
            .zip(weight.iter())
            .map(|(v, p)| v * p)
            .sum();
    }
    Ok(gradient)
}

/// Prepare stable FFI buffers, evaluate, then transform to Behemoth's AO order.
///
/// libecpint consumes unnormalized Cartesian monomials with one radial
/// contraction per shell. We absorb primitive normalization for (L,0,0) into
/// that contraction and multiply each returned component by N(lx,ly,lz)/N(L,0,0).
/// This ratio is independent of the exponent. No contraction renormalization is
/// added: it must match Behemoth's other integrals exactly. All distances are
/// bohr. C++ exceptions are returned as errors, never unwound into Rust.
fn evaluate_libecpint(molecule: &Molecule, derivative: usize) -> Result<Vec<Array2<f64>>> {
    let nao: usize = molecule
        .atom
        .iter()
        .flat_map(|a| &a.basis.shells)
        .map(|s| s.lshells.len())
        .sum();
    let coordinates = 3 * molecule.atom.len();
    let planes = match derivative {
        0 => 1,
        1 => coordinates,
        _ => coordinates * coordinates,
    };
    // The FFI buffer and reordered ndarray matrices coexist. Account for both
    // before allocating a dense operator Hessian, whose size grows as Natom².
    let bytes = nao
        .checked_mul(nao)
        .and_then(|v| v.checked_mul(planes))
        .and_then(|v| v.checked_mul(16))
        .ok_or_else(|| anyhow::anyhow!("ECP derivative allocation overflow"))?;
    let budget = crate::numeric::memory::MemoryBudget::from_megabytes(
        crate::numeric::memory::default_max_memory_mb(),
    )?;
    ensure!(
        bytes <= budget.max_bytes(),
        "dense ECP derivatives exceed memory budget"
    );
    if !molecule.has_ecp() {
        return Ok((0..planes).map(|_| Array2::zeros((nao, nao))).collect());
    }
    #[cfg(not(feature = "libecpint"))]
    anyhow::bail!("ECP calculations require the default `libecpint` Cargo feature");
    #[cfg(feature = "libecpint")]
    {
        let mut normalized = Vec::new();
        let mut mapping = Vec::with_capacity(nao);
        let mut scales = Vec::with_capacity(nao);
        let mut offset = 0;
        for atom in &molecule.atom {
            ensure!(
                atom.coord.iter().all(|v| v.is_finite()),
                "nonfinite ECP/basis centre"
            );
            for shell in &atom.basis.shells {
                ensure!(!shell.lshells.is_empty(), "empty ECP Gaussian shell");
                let l: isize = shell.lshells[0].iter().sum();
                ensure!(
                    (0..=8 - derivative as isize).contains(&l),
                    "unsupported ECP Gaussian angular momentum"
                );
                ensure!(
                    shell.exponents.len() == shell.coefficients.len()
                        && !shell.exponents.is_empty(),
                    "invalid ECP contraction"
                );
                ensure!(
                    shell.exponents.iter().all(|a| a.is_finite() && *a > 0.0)
                        && shell.coefficients.iter().all(|c| c.is_finite()),
                    "invalid ECP Gaussian primitive"
                );
                let reference = [l, 0, 0];
                normalized.push(
                    shell
                        .exponents
                        .iter()
                        .zip(&shell.coefficients)
                        .map(|(&a, &c)| {
                            c * super::super::nuclear::normalize_prim_gau(a, &reference)
                        })
                        .collect::<Vec<_>>(),
                );
                let ncart = ((l + 1) * (l + 2) / 2) as usize;
                ensure!(
                    shell.lshells.len() == ncart,
                    "ECP requires complete Cartesian shells"
                );
                for component in &shell.lshells {
                    ensure!(
                        component.iter().all(|&x| x >= 0) && component.iter().sum::<isize>() == l,
                        "invalid Cartesian component"
                    );
                    let yz = component[1] + component[2];
                    mapping.push(offset + (yz * (yz + 1) / 2 + component[2]) as usize);
                    scales.push(
                        super::super::nuclear::normalize_prim_gau(1.0, component)
                            / super::super::nuclear::normalize_prim_gau(1.0, &reference),
                    );
                }
                offset += ncart;
            }
        }
        let mut shells = Vec::new();
        let mut centers = Vec::new();
        // Keep the domain types independent of the optional C ABI. Each
        // inner vector owns its allocation until the bridge returns.
        let mut terms_by_center = Vec::new();
        for (index, atom) in molecule.atom.iter().enumerate() {
            for s in &atom.basis.shells {
                let coefficients = &normalized[shells.len()];
                shells.push(Shell {
                    center: atom.coord,
                    angular: s.lshells[0].iter().sum::<isize>() as i32,
                    atom: index,
                    count: s.exponents.len(),
                    exponents: s.exponents.as_ptr(),
                    coefficients: coefficients.as_ptr(),
                });
            }
            if let Some(ecp) = &atom.ecp {
                ensure!(!atom.ghost, "ghost centres cannot carry an ECP operator");
                ensure!(
                    ecp.local_angular <= 8
                        && !ecp.terms.is_empty()
                        && ecp
                            .terms
                            .iter()
                            .any(|t| t.angular == ecp.local_angular as i32),
                    "ECP must include its local channel, even if its coefficient is zero"
                );
                ensure!(
                    ecp.terms.iter().all(|t| (0..=4).contains(&t.power)
                        && (0..=ecp.local_angular as i32).contains(&t.angular)
                        && t.exponent.is_finite()
                        && t.exponent > 0.0
                        && t.coefficient.is_finite()),
                    "invalid scalar ECP primitive"
                );
                let terms: Vec<Term> = ecp
                    .terms
                    .iter()
                    .map(|t| Term {
                        power: t.power,
                        angular: t.angular,
                        exponent: t.exponent,
                        coefficient: t.coefficient,
                    })
                    .collect();
                centers.push(Center {
                    center: atom.coord,
                    atom: index,
                    count: terms.len(),
                    terms: terms.as_ptr(),
                });
                terms_by_center.push(terms);
            }
        }
        let length = nao
            .checked_mul(nao)
            .and_then(|n| n.checked_mul(planes))
            .ok_or_else(|| anyhow::anyhow!("ECP matrix size overflow"))?;
        let mut values = vec![0.0; length];
        let mut error = vec![0 as std::ffi::c_char; 1024];
        // All pointers refer to immutable owned buffers alive throughout this
        // synchronous call. The native code writes only the exact allocated
        // output length and bounded error buffer, and retains no pointers.
        let status = unsafe {
            behemoth_ecp_compute(
                shells.len(),
                shells.as_ptr(),
                centers.len(),
                centers.as_ptr(),
                molecule.atom.len(),
                nao,
                derivative as i32,
                values.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            let message = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            anyhow::bail!("libecpint: {message}");
        }
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite ECP matrix returned by native library"
        );
        Ok((0..planes)
            .map(|p| {
                Array2::from_shape_fn((nao, nao), |(i, j)| {
                    values[(p * nao + mapping[i]) * nao + mapping[j]] * scales[i] * scales[j]
                })
            })
            .collect())
    }
}
