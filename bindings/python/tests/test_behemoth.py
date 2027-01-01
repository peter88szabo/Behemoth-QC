"""Run from outside the source tree against an installed Behemoth-QC wheel."""

import math
import unittest
from importlib.metadata import version

import behemoth

WATER = """
O  0.000000  0.000000   0.000000
H  0.000000  0.000000   0.950000
H  0.895670  0.000000  -0.316663
"""

HYDROGEN = """
H  0.000  0.000  0.000
H  0.000  0.000  0.740
"""


class InstalledExtension(unittest.TestCase):
    def test_multiline_coordinates_match_standard_xyz(self):
        standard = """2
Hydrogen
H  0.000  0.000  0.000
H  0.000  0.000  0.740
"""
        self.assertAlmostEqual(
            behemoth.xtb_energy(HYDROGEN), behemoth.xtb_energy(standard), places=12
        )

    def test_energy_and_forces_match_the_original_cli(self):
        # GFN1 defaults from examples/xtb/water_gfn1.inp before the split.
        self.assertEqual(behemoth.__version__, version("behemoth-qc"))
        energy, gradient = behemoth.xtb_gradient(WATER)
        self.assertAlmostEqual(energy, -5.768585308008781, places=10)
        self.assertAlmostEqual(behemoth.xtb_energy(WATER, spinpol="rhf"), energy, places=11)
        expected = (
            (0.00954597805235, 0.0, 0.00675016407210),
            (-0.00230178012087, 0.0, -0.00686993847013),
            (-0.00724419793148, 0.0, 0.00011977439803),
        )
        self.assertEqual(len(gradient), 3)
        for actual, reference in zip(gradient, expected):
            self.assertEqual(len(actual), 3)
            for value, target in zip(actual, reference):
                self.assertAlmostEqual(value, target, places=9)

    def test_finite_field(self):
        dipole, debye, magnitude, magnitude_debye = behemoth.xtb_finite_field_dipole(HYDROGEN)
        self.assertEqual((len(dipole), len(debye)), (3, 3))
        self.assertAlmostEqual(magnitude, 0.0, places=8)
        self.assertAlmostEqual(magnitude_debye, 0.0, places=8)
        mean, tensor, principal, _ = behemoth.xtb_finite_field_polarizability(HYDROGEN)
        self.assertGreater(mean, 0.0)
        self.assertEqual(len(principal), 3)
        self.assertAlmostEqual(mean, sum(principal) / 3.0, places=9)
        self.assertAlmostEqual(mean, sum(tensor[i][i] for i in range(3)) / 3.0, places=9)

    def test_optimization(self):
        energy, converged, steps, atoms = behemoth.xtb_optimize(HYDROGEN, max_cycles=30)
        self.assertTrue(converged)
        self.assertTrue(math.isfinite(energy))
        self.assertLessEqual(steps, 30)
        self.assertEqual([atom[0] for atom in atoms], ["H", "H"])
        self.assertLess(math.dist(atoms[0][1:], atoms[1][1:]), 1.0)

    def test_invalid_input_returns_python_exception(self):
        with self.assertRaises(RuntimeError):
            behemoth.xtb_energy("not a geometry")
        with self.assertRaisesRegex(RuntimeError, "spinpol"):
            behemoth.xtb_energy(HYDROGEN, spinpol="invalid")


if __name__ == "__main__":
    unittest.main()
