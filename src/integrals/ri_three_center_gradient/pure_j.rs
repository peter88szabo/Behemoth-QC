//! Product-form pure-Coulomb adjoints on the optimized RI-JK derivative path.
use super::*;

/// dE/dA_(mu nu),P = packed_D_(mu nu) d_P. Stream this separable coefficient
/// directly, avoiding a dense AO-pair/auxiliary adjoint and repeated panels.
pub(crate) fn contract_pure_j_three_center(
    molecule: &Molecule, auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation, pair_density: &[f64],
    fitted_density: &Array1<f64>,
) -> Result<Vec<[f64; 3]>> {
    let nao = number_of_orbital_functions(molecule, representation)?;
    if pair_density.len() != nao*(nao+1)/2
        || fitted_density.len() != auxiliary_basis.number_of_functions() {
        bail!("pure-J derivative coefficient dimensions do not match the basis");
    }
    let active = pair_density.iter().map(|&x| x != 0.0).collect::<Vec<_>>();
    contract_three_center_with_coefficients(
        molecule, auxiliary_basis, representation,
        |pair,p| pair_density[pair]*fitted_density[p],
        0.0, None, Some(0..auxiliary_basis.shells().len()), Some(&active),
        Some((pair_density, fitted_density)),
    )
}

/// Full-rank Coulomb metric adjoint -d d^T/2, without forming that matrix.
pub(crate) fn contract_pure_j_metric(
    molecule: &Molecule, auxiliary_basis: &RiAuxiliaryBasis,
    representation: RhfBasisRepresentation, fitted_density: &Array1<f64>,
) -> Result<Vec<[f64; 3]>> {
    if fitted_density.len() != auxiliary_basis.number_of_functions() {
        bail!("pure-J metric derivative dimensions do not match the basis");
    }
    Ok(contract_metric_with_coefficients(molecule, auxiliary_basis, representation,
        |p,q| (if p == q { -0.5 } else { -1.0 })*fitted_density[p]*fitted_density[q], true))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_j_streamed_adjoint_matches_dense_derivative() {
        let molecule = Molecule::new("2
HCl
Cl .13 -.17 .09
H .27 .11 1.36
").basis("def2-tzvp");
        for rep in [RhfBasisRepresentation::Spherical, RhfBasisRepresentation::Cartesian] {
            let aux = RiAuxiliaryBasis::load_coulomb_exchange(&molecule, "def2-universal-jkfit", rep).unwrap();
            let n = number_of_orbital_functions(&molecule, rep).unwrap();
            let m = aux.number_of_functions();
            let p = (0..n*(n+1)/2).map(|i| if i%11 == 0 {0.0} else {(i as f64).sin()*0.03}).collect::<Vec<_>>();
            let d = Array1::from_shape_fn(m, |i| (i as f64).cos()*0.05);
            let bar = Array2::from_shape_fn((p.len(),m), |(i,j)| p[i]*d[j]);
            let vbar = Array2::from_shape_fn((m,m), |(i,j)| -0.5*d[i]*d[j]);
            let old = contract_ri_coulomb_derivatives(&molecule,&aux,rep,&bar,&vbar).unwrap();
            let three = contract_pure_j_three_center(&molecule,&aux,rep,&p,&d).unwrap();
            let metric = contract_pure_j_metric(&molecule,&aux,rep,&d).unwrap();
            for (a,b) in [(&three,&old.three_center), (&metric,&old.metric)] {
                assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(x,y)| (x-y).abs()<1e-10));
            }
        }
    }
}
