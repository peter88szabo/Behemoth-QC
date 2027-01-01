"""Public wheel tests. Use only a temporary job directory and the standard library."""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import behemoth as bh


H2 = """
H 0.000 0.000 0.000
H 0.000 0.000 0.740
"""
WATER = """
O 0.0000  0.0000 0.0000
H 0.0000  0.7570 0.5860
H 0.0000 -0.7570 0.5860
"""
HF = dict(nproc=1, memory=1024, method="HF", basis="sto-3g", xyz=H2)
REFERENCE = -1.1167593102925584


class OrdinaryJobs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Behemoth tests ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_keywords_text_and_file_agree_with_released_cli(self):
        job = dict(HF, todo="Gradient", scf={"max_iterations": 150, "direct_scf": True})
        text = bh.make_input(**job)
        self.assertIn("@scf\n  max_iterations = 150\n  direct_scf = true\nend", text)
        self.assertTrue(bh.check(text, workdir=self.root).check_only)
        self.assertEqual(list(self.root.iterdir()), [])
        path = self.root / "job.inp"
        path.write_text(text)
        for result in (bh.run(**job, workdir=self.root), bh.run(text, workdir=self.root),
                       bh.run_file(path, workdir=self.root)):
            self.assertEqual(result.driver, "engine")
            self.assertFalse(result.check_only)
            self.assertAlmostEqual(result["energy_hartree"], REFERENCE, places=10)
            g = result["gradient_hartree_per_bohr"]
            self.assertEqual(len(g), 2)
            self.assertAlmostEqual(g[0][2], -g[1][2], places=9)
            self.assertIn("Final RHF energy", result.stdout)
            self.assertIn("SCF total energy:", result.stdout)
            self.assertIn("Analytical RHF nuclear gradient", result.stdout)
            self.assertNotIn("SCF cycles:", result.stdout)
            self.assertEqual(result.files, ())
        self.assertEqual(path.read_text(), text)

    def test_file_relative_xyz_and_isolation(self):
        source = self.root / "source"
        output = self.root / "different output"
        source.mkdir()
        output.mkdir()
        # A file in the calculation directory must never shadow the package.
        (output / "behemoth.py").write_text("raise RuntimeError('wrong package')")
        (source / "my #1 geometry.xyz").write_text("2\nHydrogen\n" + H2)
        text = bh.make_input(method="HF", basis="sto-3g", nproc=1,
                             xyzfile=Path("my #1 geometry.xyz"), scf={"guess": "sad"},
                             todo="Gradient")
        path = source / "my job.inp"
        path.write_text(text)
        original = (os.getcwd(), os.environ.get("OMP_NUM_THREADS"))
        self.assertTrue(bh.check_file(path, workdir=output).check_only)
        result = bh.run_file(path, workdir=output)
        self.assertAlmostEqual(result["energy_hartree"], REFERENCE, places=10)
        self.assertEqual(original, (os.getcwd(), os.environ.get("OMP_NUM_THREADS")))
        self.assertEqual(result.workdir, output)

    def test_nested_blocks_and_basis_selectors(self):
        text = bh.make_input(method="HF CASSCF[2e,2o]", basis="sto-3g", **{"basis[1]": "6-31g"},
                             xyz=[("H", 0, 0, 0), ("H", 0, 0, 0.74)],
                             blocks={"@casscf": {"weights": [0.5, 0.5], "spin_shift": 0.2}})
        self.assertIn("basis[1] = 6-31g", text)
        self.assertIn("weights = 0.5,0.5", text)
        self.assertIn("H 0 0 0.74", text)
        self.assertIn("@casscf", text)
        for args in (dict(method="HF\nmulti = 3"), dict(basis="cc-pVDZ", xyz="H 0 0 0\n]"),
                     dict(memory=float("nan")), dict(scf={}, blocks={"@scf": {}})):
            with self.assertRaises(ValueError):
                bh.make_input(**args)
        with self.assertRaises(TypeError):
            bh.run("method = HF", method="MP2", workdir=self.root)

    def test_geometry_optimization_and_frequencies(self):
        result = bh.run(dict(HF, todo=["Opt", "Freq"]), workdir=self.root, timeout=60)
        self.assertLess(result["energy_hartree"], REFERENCE)
        self.assertEqual(len(result["hessian_hartree_per_bohr2"]), 6)
        self.assertAlmostEqual(result["vibrations"]["frequencies_cm1"][0], 5480.00574, delta=0.1)
        geometry = self.root / "optimized_geometry.xyz"
        self.assertIn(geometry, result.files)
        saved = geometry.read_bytes()
        with self.assertRaisesRegex(bh.CalculationError, "already exists"):
            bh.run(dict(HF, todo="Opt"), workdir=self.root)
        self.assertEqual(saved, geometry.read_bytes())

    def test_specialized_scf_energies_use_the_same_field(self):
        for keyword, energy in (("pbe-legacy", -75.2203820182), ("spw92-lda", -74.7244223999),
                                ("spw92-legacy", -74.7244223999), ("svwn5-legacy", -74.7273472826)):
            with self.subTest(keyword=keyword):
                result = bh.run(method=["RKS", keyword], basis="sto-3g", nproc=1, xyz="""
                O  0.000000  0.000000  0.000000
                H  0.000000  0.000000  0.950000
                H  0.895670  0.000000 -0.316663
                """, workdir=self.root / keyword)
                self.assertAlmostEqual(result["energy_hartree"], energy, delta=1e-8)
                self.assertEqual(result["energy_hartree"], result["energies_hartree"]["RKS"])

    def test_tda_roots_and_controls(self):
        result = bh.run(method="RKS PBE0 NoRIJK", basis="sto-3g", todo="TDA",
                        nproc=1, memory=1024, xyz=WATER, tddft={"roots": 2}, workdir=self.root)
        self.assertEqual(len(result["excitations"]), 2)
        self.assertAlmostEqual(result["excitations"][0]["energy_ev"], 11.92102037, delta=2e-5)

    def test_native_bse_both_channels_and_failed_gw(self):
        job = dict(HF, method="HF G0W0 BSE", xyz=WATER, bse={"roots": 2, "spin": "both"})
        result = bh.run(job, workdir=self.root)
        states = result["excitations"]
        self.assertEqual([(s["spin"], s["root"]) for s in states],
                         [("triplet", 1), ("singlet", 1), ("triplet", 2), ("singlet", 2)])
        self.assertAlmostEqual(states[1]["energy_ev"], 12.7637240, delta=2e-5)
        self.assertTrue(result["quasiparticles"]["restricted"]["energies_hartree"])
        self.assertIn("BSE", result.stdout)
        self.assertNotIn("energy_hartree", result)
        with self.assertRaises(bh.CalculationError) as failed:
            bh.run(dict(job, method="HF evGW BSE", gw={"sc_iterations": 1}),
                   workdir=self.root / "failed")
        self.assertIn("did not converge", failed.exception.stderr)
        self.assertNotEqual(failed.exception.returncode, 0)

    def test_casci_energy(self):
        result = bh.run(method="HF CASCI[2e,2o]", basis="sto-3g", nproc=1,
                        xyz="""
2
Hydrogen
H 0 0 0
H 0 0 0.740848
""", workdir=self.root)
        self.assertNotIn("energy_hartree", result)
        self.assertAlmostEqual(result["casci"]["state_energies_hartree"][0],
                               -1.13727594526874, places=9)

    def test_reject_stale_settings_and_recover(self):
        with self.assertRaises(bh.CalculationError):
            bh.check(dict(HF, scf={"wrong_setting": 42}), workdir=self.root)
        with self.assertRaisesRegex(bh.CalculationError, "multiplicity"):
            bh.run(dict(HF, multi=2), workdir=self.root)
        with self.assertRaisesRegex(bh.CalculationError, "timeout"):
            bh.run(HF, workdir=self.root, timeout=1e-6)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertAlmostEqual(bh.run(HF, workdir=self.root)["energy_hartree"], REFERENCE, places=9)

    def test_help_catalog_and_argument_list(self):
        self.assertIn("guess", bh.input_help("scf").lower())
        self.assertIn("pbe0", bh.catalog("func").lower())
        self.assertIn("sto-3g", bh.catalog("basis").lower())
        (self.root / "h 2.xyz").write_text(H2)
        result = bh.run_args(["--xyz", "h 2.xyz", "--method", "HF", "--basis", "sto-3g",
                              "--nproc", "1"], workdir=self.root)
        self.assertAlmostEqual(result["energy_hartree"], REFERENCE, places=10)
        with self.assertRaises(TypeError):
            bh.run_args("behemoth --help")

    def test_resonant_level_transport(self):
        # Single-level transmission has a closed form in this wide-band model.
        contacts = [
            {"label": name, "chemical_potential": mu, "temperature_kelvin": 0.0,
             "model": {"kind": "wide_band", "aos": [0], "width": width, "shift": 0.0}}
            for name, mu, width in [("tip", 0.05, 0.08), ("sample", -0.05, 0.02)]
        ]
        grid = [-0.05, 0.0, 0.05]
        model = dict(format_version=1, metadata={"model": "one resonant level"},
                     energy_unit="ev", hamiltonian={"real": [[0.0]]},
                     overlap={"real": [[1.0]]}, contacts=contacts, energies=grid,
                     integration_panels=grid, spin_degeneracy=2, eta=0.0,
                     negative_width_tolerance=1e-12, overlap_floor=1e-10, density=None)
        path = self.root / "resonance.json"
        path.write_text(json.dumps(model))
        result = bh.run_file(path, workdir=self.root)
        self.assertEqual(result.driver, "transport")
        self.assertEqual(len(result["spectra"]), 3)
        for row in result["spectra"]:
            exact = 0.08 * 0.02 / (row["energy"]**2 + 0.05**2)
            self.assertAlmostEqual(row["transmission_per_spin"], exact, places=11)

    def test_geminal_total_tracks_selected_partition(self):
        result = bh.run(method="UHF UNOSLGPT2", basis="def2-SVP", nproc=1, memory=2048,
                        xyz=[("H", 0, 0, 0), ("H", 0, 0, 1.8)], workdir=self.root)
        self.assertAlmostEqual(result["energy_hartree"], -1.0295000354, places=8)
        self.assertEqual(result["energy_hartree"], result["unoslgpt2"]["v1_energy_hartree"])

    def test_scan_and_counterpoise_keep_fragment_and_complex_results_separate(self):
        job = dict(method="HF", basis="cc-pVDZ", nproc=1, memory=1024, todo="counterpoise",
                   xyz=[("He", 0, 0, 0), ("He", 0, 0, 3.0)],
                   counterpoise={"fragments": "[1] [2]"})
        single = bh.run(job, workdir=self.root / "dimer")
        row = single["counterpoise"]["RHF"]
        self.assertGreater(row["corrected_hartree"], row["uncorrected_hartree"])
        self.assertNotIn("dipole_au", single)
        scan = bh.run(dict(job, todo="scan, counterpoise",
                           scan=dict(coordinate="bond", atoms=[1, 2], start=3.0, end=4.0,
                                     points=2, mode="rigid")), workdir=self.root / "scan")
        self.assertEqual([p["status"] for p in scan["scan"]], ["converged"] * 2)
        self.assertAlmostEqual(scan["scan"][0]["energies_hartree"]["RHF dE(CP)"],
                               row["corrected_hartree"], places=10)
        self.assertNotIn("counterpoise", scan)
        self.assertNotIn("energies_hartree", scan)

    def test_pulse_kinetics(self):
        path = self.root / "test.kinetics.toml"
        path.write_text("""
directory = "out"
initial = { S1 = 1.0 }
times_s = [0.0, 1.0e-8]

[[channel]]
from = "S1"
kind = "fluorescence"
rate_per_s = 1.0e8
""")
        self.assertTrue(bh.check_file(path, workdir=self.root).check_only)
        result = bh.run_file(path, workdir=self.root)
        self.assertAlmostEqual(result["kinetics"]["mean_survival_s"], 1.0e-8, delta=1e-15)
        self.assertTrue((self.root / "out" / "kinetics.csv").is_file())

    def test_vibronic_archive_replay(self):
        # The squared ground-state overlap of two undisplaced harmonic
        # oscillators with frequency ratio 2 is 2 sqrt(2)/3.
        vertex = {"model": "electric Condon", "dipole_au": [1.0, 0.0, 0.0]}
        archive = {
            "method": "PBE0", "basis": "def2-svp",
            "ground": {"modes": [{"mode": 1, "frequency_cm-1": 1000.0}]},
            "excited": {"name": "S1", "modes": [{"mode": 1, "frequency_cm-1": 2000.0}]},
            "electronic": {"energies": {"adiabatic": {"eh": 0.1},
                                        "zero_zero": {"eh": 0.1 + 500 / 219474.63136320}}},
            "duschinsky": {"J": [[1.0]], "rows": "excited", "columns": "ground",
                           "K_dimensionless": [0.0], "origin_fc": 2 * math.sqrt(2) / 3},
            "local_vertices": {"ground": vertex, "excited": vertex},
        }
        (self.root / "vibronic.json").write_text(json.dumps(archive))
        path = self.root / "bands.vibronic.toml"
        path.write_text("""
archive = 'vibronic.json'
directory = 'spectrum'
solver = 'both'
max_quanta = 6
gaussian_cm1 = 60
temperature_k = 77
laser_ev = [2.4, 2.5]
hwhm_ev = 0.1
write_sticks = false
""")
        self.assertTrue(bh.check_file(path, workdir=self.root).check_only)
        report = bh.run_file(path, workdir=self.root)["spectroscopy"]
        self.assertAlmostEqual(report["origin_fc"], 2 * math.sqrt(2) / 3, places=11)
        self.assertEqual(report, json.loads((self.root / "spectrum" / "spectrum.json").read_text()))


if __name__ == "__main__":
    unittest.main()
