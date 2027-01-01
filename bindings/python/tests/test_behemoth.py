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

    def test_invalid_multiplicity_is_rejected_by_all_five_calls(self):
        for function in (behemoth.xtb_energy, behemoth.xtb_gradient, behemoth.xtb_optimize,
                         behemoth.xtb_finite_field_polarizability, behemoth.xtb_finite_field_dipole):
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(RuntimeError, "multiplicity"):
                    function(HYDROGEN, multiplicity=2)
        with self.assertRaisesRegex(RuntimeError, "explicit electrons"):
            behemoth.xtb_energy(HYDROGEN, charge=2)
        with self.assertRaisesRegex(RuntimeError, "multiplicity"):
            behemoth.xtb_energy(HYDROGEN, multiplicity=3, spinpol="rhf")

    def test_fractional_occupations_energy_pair(self):
        oh = """
O  0.000  0.000  0.000
H  0.000  0.000  0.970
"""
        # The CLI single point returns U. Its nuclear gradient follows F.
        for spin, internal, free in [
            ("rohf", -5.067343195947, -5.068660235850),
            ("uhf", -4.937100332594, -4.938417372497),
            ("total-charge-uhf", -5.067343195947, -5.068660235850),
        ]:
            with self.subTest(spin=spin):
                settings = dict(multiplicity=2, spinpol=spin)
                u = behemoth.xtb_energy(oh, **settings)
                f, _ = behemoth.xtb_gradient(oh, **settings)
                self.assertAlmostEqual(u, internal, places=9)
                self.assertAlmostEqual(f, free, places=9)
                self.assertAlmostEqual(u - f, 2 * 3.166811563e-6 * 300 * math.log(2), places=10)

    def test_free_energy_slope(self):
        # Near-linear H2O+ distinguishes dF/dR from dU/dR because TS varies.
        x = 0.95 * math.sin(math.radians(82.5))
        z = 0.95 * math.cos(math.radians(82.5))

        def evaluate(displacement_bohr):
            shifted = z + displacement_bohr * 0.5291772109
            return behemoth.xtb_gradient(f"""
O   0.000  0.000  0.000
H   {x}    0.000  {shifted}
H   {-x}   0.000  {z}
""", charge=1, multiplicity=2)

        h = 1e-4
        analytical = evaluate(0)[1][1][2]
        slope = (evaluate(h)[0] - evaluate(-h)[0]) / (2 * h)
        self.assertAlmostEqual(analytical, slope, delta=1e-7)

    def test_invalid_field_and_optimizer_steps(self):
        with self.assertRaisesRegex(RuntimeError, "max_cycles"):
            behemoth.xtb_optimize(HYDROGEN, max_cycles=0)
        for f in (behemoth.xtb_finite_field_dipole, behemoth.xtb_finite_field_polarizability):
            with self.assertRaisesRegex(RuntimeError, "delta_field"):
                f(HYDROGEN, delta_field=0.0)

    def test_invalid_input_returns_python_exception(self):
        with self.assertRaises(RuntimeError):
            behemoth.xtb_energy("not a geometry")
        with self.assertRaisesRegex(RuntimeError, "spinpol"):
            behemoth.xtb_energy(HYDROGEN, spinpol="invalid")


if __name__ == "__main__":
    unittest.main()
