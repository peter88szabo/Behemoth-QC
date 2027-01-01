//! Sparse CSR storage for determinant CASCI Hamiltonians.
//!
//! This is primarily a validation and moderate-size storage path. Large active spaces should use the direct Hamiltonian application in CasciHamiltonian so the full matrix is never materialized.

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use super::hamiltonian::CasciHamiltonian;

#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_ind: Vec<usize>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    pub fn matvec(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        ensure!(x.len() == self.ncols, "CSR matvec dimension mismatch");
        let mut y = Array1::<f64>::zeros(self.nrows);
        for row in 0..self.nrows {
            for idx in self.row_ptr[row]..self.row_ptr[row + 1] {
                y[row] += self.values[idx] * x[self.col_ind[idx]];
            }
        }
        Ok(y)
    }

    pub fn to_dense(&self) -> Array2<f64> {
        let mut dense = Array2::<f64>::zeros((self.nrows, self.ncols));
        for row in 0..self.nrows {
            for idx in self.row_ptr[row]..self.row_ptr[row + 1] {
                dense[(row, self.col_ind[idx])] = self.values[idx];
            }
        }
        dense
    }
}

pub fn build_csr_hamiltonian(hamiltonian: &CasciHamiltonian, drop_tolerance: f64) -> CsrMatrix {
    let n = hamiltonian.dimension();
    let mut row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    for col in 0..n {
        let mut unit = Array1::<f64>::zeros(n);
        unit[col] = 1.0;
        let sigma = hamiltonian.apply_ci_vector(&unit);
        for row in 0..n {
            let value = sigma[row];
            if value.abs() > drop_tolerance {
                row_entries[row].push((col, value));
            }
        }
    }

    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0);
    for row in &mut row_entries {
        row.sort_by_key(|entry| entry.0);
        for &(col, value) in row.iter() {
            col_ind.push(col);
            values.push(value);
        }
        row_ptr.push(col_ind.len());
    }

    CsrMatrix {
        nrows: n,
        ncols: n,
        row_ptr,
        col_ind,
        values,
    }
}
