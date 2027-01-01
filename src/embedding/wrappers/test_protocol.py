"""Run with: python3 -m unittest discover -s src/embedding/wrappers -p 'test_*.py'."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from behemoth_qmmm import read_request, validate_outputs, write_driver_outputs


class DriverProtocolTests(unittest.TestCase):
    def test_native_scientific_values_become_fixed_width_driver_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            xyz, charges, qm, mm = [root / name for name in ['qm.xyz', 'charges.pc', 'qm.engrad', 'qm.pcgrad']]
            xyz.write_text("""1
QM
H 0 0 0
""")
            charges.write_text("""2
.1 2 0 0
-.1 -2 0 0
""")
            qm.write_text('# The current total energy in Eh\n\n-7.51234567890123e1\n# The current gradient in Eh/bohr\n\n1.23456789123e-2\n-2.34567891234e-2\n3.45678912345e-2\n')
            mm.write_text('2\n-1.2345678912345e-3 2.5e-2 -3e-4\n4e-3 -5e-2 6e-4\n')
            energy, qg, mg = validate_outputs(qm, mm, xyz, charges)
            write_driver_outputs(qm, mm, energy, qg, mg)
            qm_lines = [line for line in qm.read_text().splitlines() if line.strip() and not line.startswith('#')]
            self.assertEqual([len(line) for line in qm_lines], [22, 16, 16, 16])
            self.assertAlmostEqual(float(qm_lines[0]), energy, delta=5e-13)
            for value, expected in zip(qm_lines[1:], qg):
                self.assertAlmostEqual(float(value), expected, delta=5e-11)
            rows = mm.read_text().splitlines()
            self.assertEqual(rows[0], '2')
            for row, expected in zip(rows[1:], mg):
                self.assertEqual(len(row), 51)
                self.assertNotIn('e', row.lower())
                parsed = [float(row[i:i+17]) for i in [0, 17, 34]]
                for value, reference in zip(parsed, expected):
                    self.assertAlmostEqual(value, reference, delta=5e-13)

    def test_field_overflow_fails_before_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                write_driver_outputs(root/'qm.engrad', root/'qm.pcgrad', -1, [0, 0, 0], [[1e20, 0, 0]])
            self.assertFalse((root/'qm.engrad').exists())
            self.assertFalse((root/'qm.pcgrad').exists())


    def setup_driver(self, root):
        (root/'water qm.xyz').write_text("""3
Water
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.950000
H 0.895670 0.000000 -0.316663
""")
        (root/'sites.pc').write_text("""2
 0.1  2.4 -0.7 0.6
-0.1 -2.0  0.5 0.0
""")
        req = root/'water.inp'
        req.write_text("""%pal nprocs 2 end
%pointcharges "sites.pc"
* xyzfile 0 1 "water qm.xyz"
""")
        return req

    def test_driver_paths_and_failed_step(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            req = self.setup_driver(root)
            self.assertEqual(read_request(req), (0, 1, 2, root/'water qm.xyz', root/'sites.pc'))
            wrapper = Path(__file__).with_name('behemoth_qmmm.py').resolve()
            for suffix in ['.engrad', '.pcgrad']:
                req.with_suffix(suffix).write_text('stale')
            result = subprocess.run([sys.executable, wrapper, req, '--binary', str(root/'absent')],capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(req.with_suffix('.engrad').exists())
            self.assertFalse(req.with_suffix('.pcgrad').exists())
            req.write_text(req.read_text()+'%pointcharges "sites.pc"')
            with self.assertRaises(ValueError):
                read_request(req)

    @unittest.skipUnless(os.environ.get("BEHEMOTH_BIN"), "set BEHEMOTH_BIN for a live engine test")
    def test_water_embedding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            req = self.setup_driver(root)
            wrapper = Path(__file__).with_name('behemoth_qmmm.py').resolve()
            subprocess.run([sys.executable,wrapper,req,'--method','rks','--functional','PBE','--basis','sto-3g'],
                           timeout=120,check=True)
            e,q,m = validate_outputs(req.with_suffix('.engrad'),req.with_suffix('.pcgrad'),
                                     root/'water qm.xyz',root/'sites.pc')
            self.assertAlmostEqual(e,-75.215011491993,delta=2e-7)
            self.assertAlmostEqual(m[0][0],-0.000801854190,delta=1e-7)
            self.assertAlmostEqual(m[1][1],-0.000347678182,delta=1e-7)
            for k in range(3):
                self.assertAlmostEqual(sum(q[k::3])+sum(row[k] for row in m),0,delta=1e-6)


if __name__ == '__main__':
    unittest.main()
