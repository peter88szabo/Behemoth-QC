//! Fused Obara-Saika ERI values and analytical centre derivatives.
//!
//! This engine is entered only for gradient requests. Every intermediate is a
//! value accompanied by derivatives for centres A, B, C, and D. The primitive
//! source, vertical recurrence, contraction, and horizontal recurrence are
//! therefore performed once rather than repeating complete ERI calculations
//! for displaced or angular-momentum-shifted functions.

use crate::integrals::eri_gradient::{
    center_displacement, EriJet, GradientPrimitivePair, PreparedGradientShellPair,
};
use crate::integrals::eri_obara_saika_primitive::{
    n_cart, n_cart_cum, CartTable, KetRoute, OsShell, PreparedOsShellPair,
};
use crate::numeric::boys::BoysEvaluator;

const TWO_PI_POW_5_2: f64 = 34.986_836_655_249_725_f64;
const SEPARABLE_SOURCE_BOUND_FACTOR: f64 = 24.739_429_451_193_146_f64;
const NONE: u32 = u32::MAX;

/// Reusable scratch storage for the analytical-gradient OS path.
#[derive(Clone, Debug, Default)]
pub struct OsGradientEngine {
    pub route: KetRoute,
    boys_evaluator: BoysEvaluator,
    table: Option<CartTable>,
    bra_vertical: Vec<EriJet>,
    ket_vertical: Vec<EriJet>,
    contracted: Vec<EriJet>,
    hrr_scratch: Vec<EriJet>,
    hrr_weights: Vec<(EriJet, u32)>,
}

impl OsGradientEngine {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_table(&mut self, maximum_angular_momentum: usize) {
        let needs_table = self
            .table
            .as_ref()
            .map(|table| table.lmax < maximum_angular_momentum)
            .unwrap_or(true);
        if needs_table {
            self.table = Some(CartTable::new(maximum_angular_momentum));
        }
    }

    /// Evaluates a shell block and all independent centre derivatives.
    pub(crate) fn eri_shell_block(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        output: &mut [EriJet],
    ) {
        let raw_bra_pairs = PreparedOsShellPair::from_shells(a, b);
        let raw_ket_pairs = PreparedOsShellPair::from_shells(c, d);
        let bra_pairs = PreparedGradientShellPair::from_energy_pair(&raw_bra_pairs, 0, 1);
        let ket_pairs = PreparedGradientShellPair::from_energy_pair(&raw_ket_pairs, 2, 3);
        self.eri_shell_block_prepared_screened(a, b, c, d, &bra_pairs, &ket_pairs, 0.0, output);
    }

    /// Evaluates a prepared shell block with the same primitive screening rule
    /// as the energy-only OS engine.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eri_shell_block_prepared_screened(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedGradientShellPair,
        ket_pairs: &PreparedGradientShellPair,
        primitive_tolerance: f64,
        output: &mut [EriJet],
    ) {
        let (la, lb, lc, ld) = (a.l, b.l, c.l, d.l);
        let (lab, lcd) = (la + lb, lc + ld);
        let total_angular_momentum = lab + lcd;
        self.ensure_table(total_angular_momentum);
        // Move the cached table out temporarily so the recurrence can mutate
        // its reusable buffers without cloning the Cartesian neighbour maps.
        let table = self.table.take().expect("OS Cartesian table is present");

        let combined_bra_components = n_cart_cum(lab);
        let combined_ket_components = n_cart_cum(lcd);
        let electron_transfer_possible = self.route != KetRoute::Vertical && lcd > 0;
        let vertical_bra_components = if electron_transfer_possible {
            n_cart_cum(total_angular_momentum)
        } else {
            combined_bra_components
        };
        let auxiliary_orders = total_angular_momentum + 1;

        let shell_block_length = n_cart(la) * n_cart(lb) * n_cart(lc) * n_cart(ld);
        assert_eq!(output.len(), shell_block_length);

        let bra_vertical_length = vertical_bra_components * auxiliary_orders;
        if self.bra_vertical.len() < bra_vertical_length {
            self.bra_vertical.resize(bra_vertical_length, EriJet::ZERO);
        }
        let ket_vertical_length = if electron_transfer_possible {
            (vertical_bra_components * combined_ket_components)
                .max(combined_bra_components * combined_ket_components * auxiliary_orders)
        } else {
            combined_bra_components * combined_ket_components * auxiliary_orders
        };
        if self.ket_vertical.len() < ket_vertical_length {
            self.ket_vertical.resize(ket_vertical_length, EriJet::ZERO);
        }
        let contracted_length = combined_bra_components * combined_ket_components;
        if self.contracted.len() < contracted_length {
            self.contracted.resize(contracted_length, EriJet::ZERO);
        }
        self.contracted[..contracted_length].fill(EriJet::ZERO);

        let xab = center_displacement(a, b, 0, 1);
        let xcd = center_displacement(c, d, 2, 3);
        let mut boys_values = [0.0_f64; 4 * 8 + 2];
        assert!(total_angular_momentum + 1 < boys_values.len());
        let largest_ket_rank = ket_pairs
            .primitive_pairs
            .first()
            .map(|pair| pair.screening_rank)
            .unwrap_or(0.0);

        for bra_pair in &bra_pairs.primitive_pairs {
            let bra_screening_factor = SEPARABLE_SOURCE_BOUND_FACTOR * bra_pair.screening_rank;
            if primitive_tolerance > 0.0
                && bra_screening_factor * largest_ket_rank <= primitive_tolerance
            {
                break;
            }

            let p = bra_pair.exponent_sum;
            let inverse_p = bra_pair.inverse_exponent_sum;
            let bra_source_factor =
                TWO_PI_POW_5_2 * bra_pair.coefficient_times_inverse_exponent_sum;

            for ket_pair in &ket_pairs.primitive_pairs {
                if primitive_tolerance > 0.0
                    && bra_screening_factor * ket_pair.screening_rank <= primitive_tolerance
                {
                    break;
                }

                self.accumulate_primitive_quartet(
                    &table,
                    bra_pair,
                    ket_pair,
                    bra_source_factor,
                    &xab,
                    &xcd,
                    lab,
                    lcd,
                    total_angular_momentum,
                    combined_bra_components,
                    combined_ket_components,
                    table.shell(la).start,
                    table.shell(lc).start,
                    vertical_bra_components,
                    auxiliary_orders,
                    electron_transfer_possible,
                    primitive_tolerance,
                    inverse_p,
                    &mut boys_values,
                );
            }
        }

        let bra_rows = n_cart(la) * n_cart(lb);
        let scratch_length = bra_rows * combined_ket_components;
        if self.hrr_scratch.len() < scratch_length {
            self.hrr_scratch.resize(scratch_length, EriJet::ZERO);
        }
        apply_hrr_left(
            &table,
            a,
            b,
            0,
            1,
            &self.contracted[..contracted_length],
            combined_ket_components,
            table.shell(lc).start,
            &mut self.hrr_scratch[..scratch_length],
            &mut self.hrr_weights,
        );
        apply_hrr_right(
            &table,
            c,
            d,
            2,
            3,
            &self.hrr_scratch[..scratch_length],
            bra_rows,
            output,
            &mut self.hrr_weights,
        );
        self.table = Some(table);
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_primitive_quartet(
        &mut self,
        table: &CartTable,
        bra_pair: &GradientPrimitivePair,
        ket_pair: &GradientPrimitivePair,
        bra_source_factor: EriJet,
        xab: &[EriJet; 3],
        xcd: &[EriJet; 3],
        lab: usize,
        lcd: usize,
        total_angular_momentum: usize,
        combined_bra_components: usize,
        combined_ket_components: usize,
        first_bra_component: usize,
        first_ket_component: usize,
        vertical_bra_components: usize,
        auxiliary_orders: usize,
        electron_transfer_possible: bool,
        primitive_tolerance: f64,
        inverse_p: f64,
        boys_values: &mut [f64; 4 * 8 + 2],
    ) {
        let p = bra_pair.exponent_sum;
        let q = ket_pair.exponent_sum;
        let inverse_q = ket_pair.inverse_exponent_sum;
        let inverse_pq_sum = (p + q).recip();
        let prefactor = bra_source_factor
            * ket_pair.coefficient_times_inverse_exponent_sum
            * inverse_pq_sum.sqrt();
        if primitive_tolerance > 0.0 && prefactor.value.abs() <= primitive_tolerance {
            return;
        }

        let xpq = [
            bra_pair.product_center[0] - ket_pair.product_center[0],
            bra_pair.product_center[1] - ket_pair.product_center[1],
            bra_pair.product_center[2] - ket_pair.product_center[2],
        ];
        let boys_argument =
            p * q * inverse_pq_sum * (xpq[0] * xpq[0] + xpq[1] * xpq[1] + xpq[2] * xpq[2]);
        self.boys_evaluator.sequence_eri(
            total_angular_momentum + 1,
            boys_argument.value,
            &mut boys_values[..=total_angular_momentum + 1],
        );
        if primitive_tolerance > 0.0
            && prefactor.value.abs() * boys_values[0].abs() <= primitive_tolerance
        {
            return;
        }

        let use_electron_transfer = match self.route {
            KetRoute::Vertical => false,
            KetRoute::ElectronTransfer => electron_transfer_possible,
            KetRoute::Auto => electron_transfer_possible && p <= q,
        };
        let vertical_bra_angular_momentum = if use_electron_transfer {
            total_angular_momentum
        } else {
            lab
        };

        for order in 0..auxiliary_orders {
            self.bra_vertical[order] =
                prefactor * EriJet::boys(boys_values[order], boys_values[order + 1], boys_argument);
        }

        let rho_p = q * inverse_pq_sum;
        let half_p = 0.5 * inverse_p;
        let bra_transfer = xpq.map(|coordinate| rho_p * coordinate);
        // With a zero-exponent second partner, P-A and every derivative
        // of P-A are exactly zero. This is a structural constant-partner
        // identity, not screening by integral value or coincident centers.
        let constant_bra_partner = bra_pair.second_exponent == 0.0;
        for angular_momentum in 1..=vertical_bra_angular_momentum {
            for bra_component in table.shell(angular_momentum) {
                let axis = first_nonzero(&table.comp[bra_component]);
                let lowered = table.down[bra_component][axis] as usize;
                let lowered_twice = table.down[lowered][axis];
                let lowering_coefficient = (table.comp[bra_component][axis] - 1) as f64 * half_p;
                let maximum_order = total_angular_momentum - angular_momentum;
                for order in 0..=maximum_order {
                    let transferred = bra_transfer[axis]
                        * self.bra_vertical[lowered * auxiliary_orders + order + 1];
                    let mut value = if constant_bra_partner {
                        -transferred
                    } else {
                        bra_pair.product_minus_first_center[axis]
                            * self.bra_vertical[lowered * auxiliary_orders + order] - transferred
                    };
                    if lowered_twice != NONE {
                        let lower_offset = lowered_twice as usize * auxiliary_orders;
                        value += lowering_coefficient
                            * (self.bra_vertical[lower_offset + order]
                                - rho_p * self.bra_vertical[lower_offset + order + 1]);
                    }
                    self.bra_vertical[bra_component * auxiliary_orders + order] = value;
                }
            }
        }

        if use_electron_transfer {
            let half_q = 0.5 * inverse_q;
            let p_over_q = p * inverse_q;
            let transfer = [
                (bra_pair.second_exponent * xab[0] + ket_pair.second_exponent * xcd[0]) * inverse_q,
                (bra_pair.second_exponent * xab[1] + ket_pair.second_exponent * xcd[1]) * inverse_q,
                (bra_pair.second_exponent * xab[2] + ket_pair.second_exponent * xcd[2]) * inverse_q,
            ];
            for bra_component in 0..vertical_bra_components {
                self.ket_vertical[bra_component * combined_ket_components] =
                    self.bra_vertical[bra_component * auxiliary_orders];
            }
            for angular_momentum in 1..=lcd {
                let available_bra_components =
                    n_cart_cum(total_angular_momentum - angular_momentum);
                for ket_component in table.shell(angular_momentum) {
                    let axis = first_nonzero(&table.comp[ket_component]);
                    let lowered = table.down[ket_component][axis] as usize;
                    let lowered_twice = table.down[lowered][axis];
                    let lowering_coefficient =
                        (table.comp[ket_component][axis] - 1) as f64 * half_q;
                    for bra_component in 0..available_bra_components {
                        let raised_bra = table.up[bra_component][axis] as usize;
                        let mut value = -p_over_q
                            * self.ket_vertical[raised_bra * combined_ket_components + lowered]
                            - transfer[axis]
                                * self.ket_vertical
                                    [bra_component * combined_ket_components + lowered];
                        let lowered_bra = table.down[bra_component][axis];
                        if lowered_bra != NONE {
                            value += table.comp[bra_component][axis] as f64
                                * half_q
                                * self.ket_vertical
                                    [lowered_bra as usize * combined_ket_components + lowered];
                        }
                        if lowered_twice != NONE {
                            value += lowering_coefficient
                                * self.ket_vertical[bra_component * combined_ket_components
                                    + lowered_twice as usize];
                        }
                        self.ket_vertical
                            [bra_component * combined_ket_components + ket_component] = value;
                    }
                }
            }
        } else {
            for bra_component in 0..combined_bra_components {
                let maximum_order = total_angular_momentum - table.lsum[bra_component] as usize;
                let source = bra_component * auxiliary_orders;
                let destination = bra_component * combined_ket_components * auxiliary_orders;
                self.ket_vertical[destination..destination + maximum_order + 1]
                    .copy_from_slice(&self.bra_vertical[source..source + maximum_order + 1]);
            }

            let rho_q = p * inverse_pq_sum;
            let half_q = 0.5 * inverse_q;
            let half_pq = 0.5 * inverse_pq_sum;
            let ket_transfer = xpq.map(|coordinate| rho_q * coordinate);
            let constant_ket_partner = ket_pair.second_exponent == 0.0;
            for angular_momentum in 1..=lcd {
                for ket_component in table.shell(angular_momentum) {
                    let axis = first_nonzero(&table.comp[ket_component]);
                    let lowered = table.down[ket_component][axis] as usize;
                    let lowered_twice = table.down[lowered][axis];
                    let lowering_coefficient =
                        (table.comp[ket_component][axis] - 1) as f64 * half_q;
                    for bra_component in 0..combined_bra_components {
                        let bra_angular_momentum = table.lsum[bra_component] as usize;
                        let maximum_order =
                            total_angular_momentum - bra_angular_momentum - angular_momentum;
                        let destination = (bra_component * combined_ket_components + ket_component)
                            * auxiliary_orders;
                        let first_source =
                            (bra_component * combined_ket_components + lowered) * auxiliary_orders;
                        let second_source = (lowered_twice != NONE).then_some(
                            (bra_component * combined_ket_components + lowered_twice as usize)
                                * auxiliary_orders,
                        );
                        let lowered_bra = table.down[bra_component][axis];
                        let third_source = (lowered_bra != NONE).then_some(
                            (lowered_bra as usize * combined_ket_components + lowered)
                                * auxiliary_orders,
                        );
                        let cross_coefficient = table.comp[bra_component][axis] as f64 * half_pq;

                        for order in 0..=maximum_order {
                            let transferred = ket_transfer[axis]
                                * self.ket_vertical[first_source + order + 1];
                            let mut value = if constant_ket_partner {
                                transferred
                            } else {
                                ket_pair.product_minus_first_center[axis]
                                    * self.ket_vertical[first_source + order] + transferred
                            };
                            if let Some(source) = second_source {
                                value += lowering_coefficient
                                    * (self.ket_vertical[source + order]
                                        - rho_q * self.ket_vertical[source + order + 1]);
                            }
                            if let Some(source) = third_source {
                                value += cross_coefficient * self.ket_vertical[source + order + 1];
                            }
                            self.ket_vertical[destination + order] = value;
                        }
                    }
                }
            }
        }

        // HRR transfers angular momentum from B to A and D to C: it reads
        // only A..A+B and C..C+D. Lower states remain necessary inside VRR,
        // but need not be summed over primitives into the contracted block.
        for bra_component in first_bra_component..combined_bra_components {
            let start = bra_component * combined_ket_components + first_ket_component;
            let end = (bra_component + 1) * combined_ket_components;
            if use_electron_transfer {
                for index in start..end {
                    self.contracted[index] += self.ket_vertical[index];
                }
            } else {
                for index in start..end {
                    self.contracted[index] += self.ket_vertical[index * auxiliary_orders];
                }
            }
        }
    }
}

#[inline(always)]
fn first_nonzero(component: &[u8; 3]) -> usize {
    if component[0] > 0 {
        0
    } else if component[1] > 0 {
        1
    } else {
        2
    }
}

fn hrr_weights(
    first: &[u8; 3],
    second: &[u8; 3],
    displacement: &[EriJet; 3],
    output: &mut Vec<(EriJet, u32)>,
) {
    output.clear();
    let mut axis_weights = [[EriJet::ZERO; 8]; 3];
    for axis in 0..3 {
        let degree = second[axis] as usize;
        for transferred in 0..=degree {
            axis_weights[axis][transferred] =
                binomial(degree, transferred) * displacement[axis].powi(degree - transferred);
        }
    }
    for x in 0..=second[0] as usize {
        for y in 0..=second[1] as usize {
            for z in 0..=second[2] as usize {
                let weight = axis_weights[0][x] * axis_weights[1][y] * axis_weights[2][z];
                let target = crate::integrals::eri_obara_saika_primitive::dense(
                    first[0] as usize + x,
                    first[1] as usize + y,
                    first[2] as usize + z,
                );
                output.push((weight, target as u32));
            }
        }
    }
}

#[inline]
fn binomial(n: usize, k: usize) -> f64 {
    let mut result = 1.0;
    for index in 0..k {
        result = result * (n - index) as f64 / (index + 1) as f64;
    }
    result
}

#[cfg(test)]
mod rijk_hrr_tests {
    use super::*;

    #[test]
    fn rijk_hrr_unused_angular_states_can_be_poisoned() {
        let poison = EriJet { value: f64::NAN, derivative: [f64::NAN; 9] };
        for angular in [[0, 0, 0, 0], [1, 1, 2, 0], [2, 1, 2, 0],
            [3, 0, 2, 1], [2, 2, 3, 1], [0, 2, 0, 2], [4, 0, 3, 0], [0, 0, 2, 3]] {
            let table = CartTable::new(angular.iter().sum());
            let shells: [OsShell; 4] = std::array::from_fn(|i| OsShell {
                cent: [0.1 + 0.2 * i as f64, -0.3 + 0.1 * i as f64, 0.5 - 0.3 * i as f64],
                l: angular[i], expos: vec![0.8], coefs: vec![1.0],
                scale: (0..n_cart(angular[i])).map(|j| 0.6 + 0.01 * j as f64).collect(),
            });
            let rows = n_cart_cum(angular[0] + angular[1]);
            let columns = n_cart_cum(angular[2] + angular[3]);
            let output_rows = n_cart(angular[0]) * n_cart(angular[1]);
            let output_columns = n_cart(angular[2]) * n_cart(angular[3]);
            let source: Vec<_> = (0..rows * columns).map(|i| EriJet {
                value: (i as f64 + 0.2).sin(),
                derivative: std::array::from_fn(|d| ((13 * i + d) as f64 + 0.3).cos()),
            }).collect();
            let mut weights = Vec::new();
            let mut full_middle = vec![EriJet::ZERO; output_rows * columns];
            let mut expected = vec![EriJet::ZERO; output_rows * output_columns];
            apply_hrr_left(&table, &shells[0], &shells[1], 0, 1, &source, columns, 0,
                &mut full_middle, &mut weights);
            apply_hrr_right(&table, &shells[2], &shells[3], 2, 3, &full_middle, output_rows,
                &mut expected, &mut weights);
            let mut pruned = source;
            for row in 0..rows {
                for column in 0..columns {
                    if row < table.shell(angular[0]).start || column < table.shell(angular[2]).start {
                        pruned[row * columns + column] = poison;
                    }
                }
            }
            let mut middle = vec![poison; output_rows * columns];
            let mut actual = vec![poison; output_rows * output_columns];
            apply_hrr_left(&table, &shells[0], &shells[1], 0, 1, &pruned, columns,
                table.shell(angular[2]).start, &mut middle, &mut weights);
            apply_hrr_right(&table, &shells[2], &shells[3], 2, 3, &middle, output_rows,
                &mut actual, &mut weights);
            for (a, b) in actual.iter().zip(expected) {
                assert_eq!(a.value, b.value, "{angular:?}");
                assert_eq!(a.derivative, b.derivative, "{angular:?}");
            }
        }
    }

    #[test]
    fn rijk_s_partner_hrr_matches_general_weight_contraction() {
        let table = CartTable::new(6);
        let other = OsShell { cent: [-0.2, 0.7, -0.4], l: 0,
            expos: vec![0.4], coefs: vec![1.0], scale: vec![0.73] };
        for angular in 0..=6 {
            let first = OsShell { cent: [0.1, -0.3, 0.5], l: angular,
                expos: vec![0.8], coefs: vec![1.0],
                scale: (0..n_cart(angular)).map(|i| 0.6 + 0.01 * i as f64).collect() };
            let source: Vec<_> = (0..7 * n_cart_cum(angular)).map(|i| EriJet {
                value: (i as f64 + 0.2).sin(),
                derivative: std::array::from_fn(|d| ((13 * i + d) as f64 + 0.3).cos()),
            }).collect();
            let mut scratch = Vec::new();
            for left in [true, false] {
                let mut actual = vec![EriJet::ZERO; 7 * n_cart(angular)];
                if left {
                    apply_hrr_left(&table, &first, &other, 0, 1, &source, 7, 0, &mut actual, &mut scratch);
                } else {
                    apply_hrr_right(&table, &first, &other, 2, 3, &source, 7, &mut actual, &mut scratch);
                }
                let displacement = center_displacement(&first, &other, if left { 0 } else { 2 }, if left { 1 } else { 3 });
                for (component, dense) in table.shell(angular).enumerate() {
                    hrr_weights(&table.comp[dense], &[0, 0, 0], &displacement, &mut scratch);
                    for inner in 0..7 {
                        let mut expected = EriJet::ZERO;
                        for &(weight, index) in &scratch {
                            let source_index = if left { index as usize * 7 + inner }
                                else { inner * n_cart_cum(angular) + index as usize };
                            expected += weight * source[source_index];
                        }
                        expected *= first.scale[component] * other.scale[0];
                        let index = if left { component * 7 + inner }
                            else { inner * n_cart(angular) + component };
                        assert!((actual[index].value - expected.value).abs() < 1e-12);
                        assert!(actual[index].derivative.iter().zip(expected.derivative)
                            .all(|(a, b)| (a - b).abs() < 1e-12));
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_hrr_left(
    table: &CartTable,
    first: &OsShell,
    second: &OsShell,
    first_center: usize,
    second_center: usize,
    source: &[EriJet],
    source_columns: usize,
    first_column: usize,
    destination: &mut [EriJet],
    weights: &mut Vec<(EriJet, u32)>,
) {
    // No angular momentum is transferred to an s shell. Its HRR weight is
    // the constant one, including zero coordinate derivatives. RI always has
    // one such constant partner, so avoid constructing and multiplying jets
    // for this identity map; retain both shells' normalization factors.
    if second.l == 0 {
        for (row, dense) in table.shell(first.l).enumerate() {
            let scale = first.scale[row] * second.scale[0];
            for column in first_column..source_columns {
                destination[row * source_columns + column] =
                    source[dense * source_columns + column] * scale;
            }
        }
        return;
    }
    let displacement = center_displacement(first, second, first_center, second_center);
    let mut row = 0usize;
    for (first_index, first_dense) in table.shell(first.l).enumerate() {
        for (second_index, second_dense) in table.shell(second.l).enumerate() {
            hrr_weights(
                &table.comp[first_dense],
                &table.comp[second_dense],
                &displacement,
                weights,
            );
            let scale = first.scale[first_index] * second.scale[second_index];
            for column in first_column..source_columns {
                let mut value = EriJet::ZERO;
                for &(weight, source_row) in weights.iter() {
                    value += weight * source[source_row as usize * source_columns + column];
                }
                destination[row * source_columns + column] = value * scale;
            }
            row += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_hrr_right(
    table: &CartTable,
    first: &OsShell,
    second: &OsShell,
    first_center: usize,
    second_center: usize,
    source: &[EriJet],
    source_rows: usize,
    destination: &mut [EriJet],
    weights: &mut Vec<(EriJet, u32)>,
) {
    let combined_columns = n_cart_cum(first.l + second.l);
    let physical_columns = n_cart(first.l) * n_cart(second.l);
    assert_eq!(source.len(), source_rows * combined_columns);
    assert_eq!(destination.len(), source_rows * physical_columns);
    if second.l == 0 {
        for row in 0..source_rows {
            for (column, dense) in table.shell(first.l).enumerate() {
                let scale = first.scale[column] * second.scale[0];
                destination[row * physical_columns + column] =
                    source[row * combined_columns + dense] * scale;
            }
        }
        return;
    }
    let displacement = center_displacement(first, second, first_center, second_center);

    let mut physical_column = 0usize;
    for (first_index, first_dense) in table.shell(first.l).enumerate() {
        for (second_index, second_dense) in table.shell(second.l).enumerate() {
            hrr_weights(
                &table.comp[first_dense],
                &table.comp[second_dense],
                &displacement,
                weights,
            );
            let scale = first.scale[first_index] * second.scale[second_index];
            for row in 0..source_rows {
                let mut value = EriJet::ZERO;
                for &(weight, source_column) in weights.iter() {
                    value += weight * source[row * combined_columns + source_column as usize];
                }
                destination[row * physical_columns + physical_column] = value * scale;
            }
            physical_column += 1;
        }
    }
}
