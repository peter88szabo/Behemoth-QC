//! Reporting of signed frequencies and dipole derivatives for projected
//! Cartesian Hessians. Keep the eigensolver order intact for other consumers.

use super::freq_to_cm1;
use anyhow::{ensure, Result};
use std::fmt::Write;

/// Indices into the original modes in the order used in the frequency table.
///
/// For an Eckart-projected Hessian there are six external modes for a
/// nonlinear molecule and five for a linear molecule. For one atom there
/// are just the three translations. Select that many modes closest to
/// zero in absolute frequency. A signed eigenvalue sort puts negative
/// curvatures *before* these modes, so the first six columns can include
/// real internal displacements. A fixed frequency cutoff would also lose
/// soft vibrations. Retain the input order within each group.
///
/// The input is the complete, signed 3N spectrum, including projected
/// modes. Units cancel in this ranking. Exact degeneracy of an internal
/// zero mode with the rigid subspace cannot be resolved from frequencies
/// alone. The stable sort retains the original tie order in that case.
pub fn frequency_display_order(frequencies: &[f64], linear: bool) -> Vec<usize> {
    let mut order: Vec<_> = (0..frequencies.len()).collect();
    order.sort_by(|&i, &j| frequencies[i].abs().total_cmp(&frequencies[j].abs()));
    let (external, internal) = order.split_at_mut(external_count(frequencies.len(), linear));
    external.sort_unstable();
    internal.sort_unstable();
    order
}

/// Number of external columns. Clamping also makes index selection safe
/// for an isolated atom, which has no internal vibrations.
fn external_count(n: usize, linear: bool) -> usize {
    n.min(6 - usize::from(linear))
}

/// The low-frequency list must use exactly the same columns as the table,
/// even if a soft internal vibration is inside the thermochemistry cutoff.
pub(super) fn rigid_frequencies(frequencies: &[f64], linear: bool) -> Vec<f64> {
    frequency_display_order(frequencies, linear)
        .into_iter()
        .take(external_count(frequencies.len(), linear))
        .map(|column| frequencies[column])
        .collect()
}

/// Build the shared console and file table. The first index counts display
/// rows, the second counts internal modes from zero. Each row samples all
/// observables from *one* eigencolumn. The IR response is proportional to
/// the squared norm of d(mu)/dQ and is well-defined for a negative curvature.
/// Its value there is a formal derivative strength, not a spectral line.
fn frequency_table(
    frequencies_au: &[f64],
    linear: bool,
    reduced_masses: Option<&[f64]>,
    ir_intensities: Option<&[f64]>,
) -> Result<String> {
    let n = frequencies_au.len();
    ensure!(
        n == 3 || n >= 6 - usize::from(linear),
        "not enough frequencies to print"
    );
    ensure!(
        frequencies_au.iter().all(|v| v.is_finite()),
        "non-finite frequency"
    );
    ensure!(
        reduced_masses.is_none_or(|a| a.len() == n),
        "reduced_masses length must match frequencies"
    );
    ensure!(
        ir_intensities.is_none_or(|a| a.len() == n),
        "ir_intensities length must match frequencies"
    );
    let nlow = external_count(n, linear);
    let mut out = String::new();
    writeln!(out, "---------- Low Frequencies ----------")?;
    writeln!(
        out,
        "{:6} {:6} {:12} {:12} {:12}",
        "index1", "index2", "freq[cm-1]", "mu_red[amu]", "IR[km/mol]"
    )?;
    let mut imaginary_ir = false;
    for (row, source) in frequency_display_order(frequencies_au, linear)
        .into_iter()
        .enumerate()
    {
        if row == nlow {
            writeln!(out, "---------- High Frequencies ---------")?;
        }
        let internal = row >= nlow;
        let omega = frequencies_au[source];
        let value = |data: Option<&[f64]>| match data {
            Some(data) => format!("{:12.4}", data[source]),
            None => format!("{:>12}", "n/a"),
        };
        let mu = value(reduced_masses);
        let ir = value(if internal { ir_intensities } else { None });
        let index = row as isize - nlow as isize;
        write!(
            out,
            "{row:6} {index:6} {:12.2} {mu} {ir}",
            freq_to_cm1(omega)
        )?;
        if internal && omega < 0. {
            write!(out, " {:>10}", "<-- Imag")?;
            imaginary_ir |= ir_intensities.is_some();
        }
        writeln!(out)?;
    }
    writeln!(out, "-----------------------------------")?;
    if imaginary_ir {
        writeln!(out, "  IR values on imaginary modes are formal dipole derivatives squared. They have no absorption line assignment.")?;
    }
    Ok(out)
}

/// Print frequencies (signed angular frequency in atomic units), optional
/// reduced masses (amu) and IR strengths (km/mol). Write that exact table
/// to the conventional vibrational_freq_<name>.dat output as well.
pub fn print_frequencies(
    name: &str,
    frequencies_au: &[f64],
    linear: bool,
    reduced_masses: Option<&[f64]>,
    ir_intensities: Option<&[f64]>,
) -> Result<()> {
    let table = frequency_table(frequencies_au, linear, reduced_masses, ir_intensities)?;
    println!("\n{table}");
    std::fs::write(format!("vibrational_freq_{name}.dat"), table)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A saddle with two imaginary modes has the same number of external
    /// degrees of freedom as a minimum. Labels identify each source column.
    #[test]
    fn two_negative_curvatures_keep_their_own_ir_and_mass() {
        let w = [-0.001, -0.0007, -1e-13, -2e-14, 0., 0., 1e-14, 1e-13, 0.003];
        let ir: Vec<_> = (0..9).map(|i| 30. + i as f64).collect();
        let mass: Vec<_> = (0..9).map(|i| 10. + i as f64).collect();
        let table = frequency_table(&w, false, Some(&mass), Some(&ir)).unwrap();
        let rows: Vec<_> = table
            .lines()
            .filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit()))
            .map(|line| line.split_whitespace().collect::<Vec<_>>())
            .collect();
        assert_eq!(rows.len(), 9);
        for (row, src) in [2, 3, 4, 5, 6, 7, 0, 1, 8].into_iter().enumerate() {
            assert_eq!(rows[row][3].parse::<f64>().unwrap(), mass[src]);
            if row < 6 {
                assert_eq!(rows[row][4], "n/a");
            } else {
                assert_eq!(rows[row][4].parse::<f64>().unwrap(), ir[src]);
            }
        }
        assert_eq!(table.matches("<-- Imag").count(), 2);
        assert!(table.contains("no absorption line assignment"));
        assert_eq!(rigid_frequencies(&w, false), w[2..8]);
    }

    #[test]
    fn linear_soft_internal_mode_survives_without_fabricated_intensity() {
        let w = [-0.01, -1e-13, 0., 0., 0., 1e-13, 1e-10, 0.01, 0.02];
        assert_eq!(
            frequency_display_order(&w, true),
            [1, 2, 3, 4, 5, 0, 6, 7, 8]
        );
        let table = frequency_table(&w, true, None, None).unwrap();
        assert_eq!(table.matches("n/a").count(), 18);
        assert_eq!(table.matches("<-- Imag").count(), 1);
        assert!(!table.contains("no absorption line assignment"));
    }

    #[test]
    fn minima_atoms_and_input_shape() {
        let w = [-1e-14, 0., 0., 0., 0., 0., 0.001, 0.002, 0.003];
        let table = frequency_table(&w, false, Some(&[1.; 9]), Some(&[0.; 9])).unwrap();
        assert_eq!(table.matches("n/a").count(), 6);
        assert!(!table.contains("Imag"));
        assert!(frequency_table(&w, false, Some(&[1.; 8]), None).is_err());
        assert!(frequency_table(&w, false, None, Some(&[1.; 4])).is_err());
        let atom = frequency_table(&[0.; 3], false, None, Some(&[10.; 3])).unwrap();
        assert_eq!(atom.matches("n/a").count(), 6);
        assert!(!atom.contains("10.0000"));
    }
}
