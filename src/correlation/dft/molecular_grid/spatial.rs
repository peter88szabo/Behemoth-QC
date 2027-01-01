//! Deterministic spatial grouping; quadrature points and weights are unchanged.
use super::MolecularGrid;

impl MolecularGrid {
    /// Groups nearby points into balanced leaves to make batch AO screening
    /// local in Cartesian space, rather than spanning whole angular shells.
    pub(crate) fn spatially_ordered(mut self, leaf_size: usize) -> Self {
        assert!(leaf_size > 0);
        let mut order: Vec<usize> = (0..self.len()).collect();
        partition(&mut order, [&self.x, &self.y, &self.z], leaf_size);
        for values in [
            &mut self.x,
            &mut self.y,
            &mut self.z,
            &mut self.weights,
            &mut self.base_weights,
        ] {
            *values = order.iter().map(|&i| values[i]).collect();
        }
        self.owners = order.iter().map(|&i| self.owners[i]).collect();
        self
    }
}

fn partition(order: &mut [usize], coordinates: [&[f64]; 3], leaf: usize) {
    if order.len() <= leaf {
        order.sort_unstable();
        return;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in order.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(coordinates[k][i]);
            hi[k] = hi[k].max(coordinates[k][i]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap();
    let mid = (order.len() / (2 * leaf)).max(1) * leaf;
    order.select_nth_unstable_by(mid, |&a, &b| {
        coordinates[axis][a]
            .total_cmp(&coordinates[axis][b])
            .then(a.cmp(&b))
    });
    let parallel = order.len() > 16384;
    let (left, right) = order.split_at_mut(mid);
    if parallel {
        rayon::join(
            || partition(left, coordinates, leaf),
            || partition(right, coordinates, leaf),
        );
    } else {
        partition(left, coordinates, leaf);
        partition(right, coordinates, leaf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{correlation::dft::MolecularGridOptions, molecule::Molecule};

    #[test]
    fn uks_spatial_grid_preserves_complete_quadrature_tuples() {
        let molecule = Molecule::new(
            "3
water
O 0 0 0
H 0 .8 .6
H 0 -.8 .6
",
        )
        .basis("sto-3g");
        let original = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let tuples = |grid: &MolecularGrid| {
            let mut tuples: Vec<_> = (0..grid.len())
                .map(|i| {
                    (
                        grid.point(i).map(f64::to_bits),
                        grid.weights[i].to_bits(),
                        grid.base_weights[i].to_bits(),
                        grid.owners[i],
                    )
                })
                .collect();
            tuples.sort_unstable();
            tuples
        };
        let expected = tuples(&original);
        for leaf in [64, 128, 256] {
            let ordered = original.clone().spatially_ordered(leaf);
            assert_eq!(tuples(&ordered), expected);
            let repeated = original.clone().spatially_ordered(leaf);
            assert_eq!(ordered.x, repeated.x);
            assert_eq!(ordered.y, repeated.y);
            assert_eq!(ordered.z, repeated.z);
            assert_eq!(ordered.weights, repeated.weights);
            assert_eq!(ordered.base_weights, repeated.base_weights);
            assert_eq!(ordered.owners, repeated.owners);
        }
    }

    #[test]
    fn spatial_grid_preserves_points_weights_owners_and_is_deterministic() {
        let molecule = Molecule::new(
            "3
water
O 0 0 0
H 0 .8 .6
H 0 -.8 .6
",
        )
        .basis("sto-3g");
        let original = MolecularGrid::build(&molecule, &MolecularGridOptions::default()).unwrap();
        let tuples = |grid: &MolecularGrid| {
            let mut entries: Vec<_> = (0..grid.len())
                .map(|i| {
                    (
                        grid.point(i).map(f64::to_bits),
                        grid.weights[i].to_bits(),
                        grid.base_weights[i].to_bits(),
                        grid.owners[i],
                    )
                })
                .collect();
            entries.sort_unstable();
            entries
        };
        let expected = tuples(&original);
        for leaf in [128, 512] {
            let one = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap()
                .install(|| original.clone().spatially_ordered(leaf));
            let many = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap()
                .install(|| original.clone().spatially_ordered(leaf));
            assert_eq!(tuples(&one), expected);
            assert_eq!(one.x, many.x);
            assert_eq!(one.y, many.y);
            assert_eq!(one.z, many.z);
            assert_eq!(one.weights, many.weights);
            assert_eq!(one.owners, many.owners);
        }
    }
}
