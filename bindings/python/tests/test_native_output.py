"""The regular input interface must show the live Rust report exactly once."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest

import behemoth as bh
from behemoth._jobs import _execute_worker


class NativeReport(unittest.TestCase):
    """Check ordinary calls, including a real DFT job and delayed worker output."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="native report ")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_scf_report_preserves_the_native_sections(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            job = bh.run(
                method="RKS PBE0", basis="def2-SVP", todo="Energy",
                nproc=1, memory=2048, workdir=self.directory, timeout=60,
                xyz="""
                O 0.000  0.000 0.000
                H 0.000  0.757 0.586
                H 0.000 -0.757 0.586
                """,
                scf={"max_iterations": 150, "energy_threshold": 1e-10,
                     "density_threshold": 1e-8},
            )
        self.assertEqual(out.getvalue(), job.stdout)
        self.assertEqual(err.getvalue(), job.stderr)
        self.assertAlmostEqual(job["energy_hartree"], -76.2762603841, places=8)
        previous = -1
        for heading in ("Run resources", "Basis set summary", "Molecular integrals completed",
                        "RKS PBE0 self-consistent-field calculation", "RMS Commutator",
                        "SCF successfully converged", "Total energy (all terms)",
                        "Orbital energies (frontier window)", "Timings", "Electric dipole moment",
                        "Total run time (s)"):
            self.assertEqual(job.stdout.count(heading), 1, heading)
            location = job.stdout.index(heading)
            self.assertGreater(location, previous)
            previous = location
        self.assertNotIn("SCF cycles:", job.stdout)
        self.assertNotIn("Behemoth-QC 0.", job.stdout)

    def test_file_text_and_arguments_and_capture_only(self):
        text = bh.make_input(method="HF", basis="sto-3g", nproc=1, memory=1024, xyz="""
        H 0 0 0
        H 0 0 0.74
        """)
        source = self.directory / "hydrogen.inp"
        source.write_text(text)
        for func, arg, stream in ((bh.run, text, False), (bh.run_file, source, True),
                                  (bh.run_args, [str(source)], True)):
            with self.subTest(route=func.__name__):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    job = func(arg, workdir=self.directory, timeout=30, stream=stream)
                self.assertEqual(out.getvalue(), job.stdout if stream else "")
                self.assertEqual(err.getvalue(), job.stderr if stream else "")
                self.assertIn("Basis set summary", job.stdout)
                self.assertAlmostEqual(job["energy_hartree"], -1.11675931029, places=9)

    def test_live_delivery_before_exit_and_split_utf8(self):
        # The worker waits for the caller to see and flush a progress signal.
        # A wrapper waiting until exit to print would deadlock and time out.
        ack = self.directory / "ack"

        class Signal(io.StringIO):
            def flush(self):
                super().flush()
                if "iteration" in self.getvalue():
                    ack.touch()

        program = """
import os, time
from pathlib import Path
os.write(1, b'iteration\\r\\xce')
while not Path('ack').exists():
    time.sleep(0.01)
os.write(1, b'\\xb1\\n')
os.write(2, b'diagnostic\\n')
"""
        out, err = Signal(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            proc = _execute_worker([sys.executable, "-I", "-c", program],
                                   self.directory, 10, True)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(out.getvalue(), "iteration\rα\n")
        self.assertEqual(err.getvalue(), "diagnostic\n")
        self.assertEqual(out.getvalue().encode(), proc.stdout)
        self.assertEqual(err.getvalue().encode(), proc.stderr)

    def test_error_streams_match_the_exception(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(bh.CalculationError) as failed:
            bh.run(method="HF", basis="sto-3g", nproc=1, multi=2,
                   xyz=[("H", 0, 0, 0), ("H", 0, 0, 0.74)], workdir=self.directory)
        self.assertEqual(out.getvalue(), failed.exception.stdout)
        self.assertEqual(err.getvalue(), failed.exception.stderr)
        self.assertTrue(err.getvalue())


if __name__ == "__main__":
    unittest.main()
