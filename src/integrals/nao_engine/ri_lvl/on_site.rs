//! Same-center Coulomb integrals in real radial space. There is no Fourier
//! cutoff here: angular orthogonality/Gaunt algebra reduces each integral to
//! one radial quadrature. Cache by shared radial identity, not atom number.
use super::super::grid::radial_rules::gauss_legendre_unit_interval;
use super::super::{auxiliary_basis::PlacedAuxiliary, basis::PlacedShell, gaunt::real_gaunt};
use std::{collections::HashMap, sync::Arc};

pub(super) struct OnSiteIntegrals {
    unit_rule: Vec<(f64, f64)>,
    metric: HashMap<(usize, usize), f64>,
    triples: HashMap<(usize, usize, usize), f64>,
}

impl OnSiteIntegrals {
    pub fn new(points: usize) -> Self {
        Self {
            unit_rule: gauss_legendre_unit_interval(points),
            metric: HashMap::new(),
            triples: HashMap::new(),
        }
    }

    pub fn metric(
        &mut self,
        left: &PlacedAuxiliary,
        lc: usize,
        right: &PlacedAuxiliary,
        rc: usize,
    ) -> f64 {
        debug_assert_eq!(left.atom_index, right.atom_index);
        if left.angular_momentum() != right.angular_momentum() || lc != rc {
            return 0.0;
        }
        let a = Arc::as_ptr(&left.channel) as usize;
        let b = Arc::as_ptr(&right.channel) as usize;
        let key = (a.min(b), a.max(b));
        *self.metric.entry(key).or_insert_with(|| {
            let cutoff = left.channel.r_cut().max(right.channel.r_cut());
            self.unit_rule
                .iter()
                .map(|&(x, w)| {
                    let r = cutoff * x;
                    // Symmetrize the two numerically interpolated radial forms.
                    0.5 * cutoff
                        * w
                        * r
                        * r
                        * (left.channel.radial_value(r) * right.channel.radial_potential(r)
                            + right.channel.radial_value(r) * left.channel.radial_potential(r))
                })
                .sum()
        })
    }

    pub fn triple(
        &mut self,
        a: &PlacedShell,
        ac: usize,
        b: &PlacedShell,
        bc: usize,
        p: &PlacedAuxiliary,
        pc: usize,
    ) -> f64 {
        debug_assert_eq!(a.atom_index, b.atom_index);
        debug_assert_eq!(a.atom_index, p.atom_index);
        let angular = real_gaunt(
            a.angular_momentum(),
            ac,
            b.angular_momentum(),
            bc,
            p.angular_momentum(),
            pc,
        );
        if angular == 0.0 {
            return 0.0;
        }
        let ai = Arc::as_ptr(&a.shell.radial) as usize;
        let bi = Arc::as_ptr(&b.shell.radial) as usize;
        let key = (ai.min(bi), ai.max(bi), Arc::as_ptr(&p.channel) as usize);
        let radial = self.triples.entry(key).or_insert_with(|| {
            let cutoff = a.r_cut().min(b.r_cut());
            self.unit_rule
                .iter()
                .map(|&(x, w)| {
                    let r = cutoff * x;
                    cutoff
                        * w
                        * a.shell.radial.eval_u(r).0
                        * b.shell.radial.eval_u(r).0
                        * p.channel.radial_potential(r)
                })
                .sum::<f64>()
        });
        angular * *radial
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };
    use crate::integrals::nao_engine::{
        auxiliary::{generate_species_auxiliary, AuxiliaryOptions},
        auxiliary_basis::MolecularAuxiliary,
        NaoBasis,
    };
    #[test]
    fn on_site_core_gaussian_eri_matches_analytic_value() {
        // Compact core: deliberately sensitive to a finite k=60 cutoff.
        let alpha: f64 = 40.0;
        let orbital = species_from_gaussian_shells(
            1,
            "oracle",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![alpha],
                coefficients: vec![1.0],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let aux =
            Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap());
        let basis = NaoBasis::new(&[[0.0; 3]], &[orbital]).unwrap();
        let auxiliary = MolecularAuxiliary::new(&[[0.0; 3]], &[aux]).unwrap();
        assert_eq!(auxiliary.function_count(), 1);
        let mut radial = OnSiteIntegrals::new(360);
        let p = &auxiliary.placed()[0];
        let s = &basis.shells()[0];
        let metric = radial.metric(p, 0, p, 0);
        let triple = radial.triple(s, 0, s, 0, p, 0);
        let eri = triple * triple / metric;
        let exact = 2.0 * (alpha / std::f64::consts::PI).sqrt();
        assert!((eri - exact).abs() < 2e-5, "radial {eri}, analytic {exact}");
    }
}
