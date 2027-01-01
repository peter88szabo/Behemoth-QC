# External QM/MM driver

`behemoth_qmmm.py` runs the Behemoth-QC executable once for a set of QM atoms and fixed MM point charges. It uses Python 3.9 or newer and the standard library. The external driver supplies the MM energy, bonded terms, exclusions, link atoms and any force redistribution.

From the project root, choose the executable and the QM model with the following command.

```sh
python3 src/embedding/wrappers/behemoth_qmmm.py --binary target/release/behemoth --method rks --functional PBE --basis sto-3g water.inp
```

An external driver can set `BEHEMOTH_BIN`, `BEHEMOTH_METHOD`, `BEHEMOTH_FUNCTIONAL` and `BEHEMOTH_BASIS` and call the script with only the request filename. The default executable search tries `behemoth-qc` and then `behemoth`. The defaults are r²SCAN, def2-SVP and automatic RKS for multiplicity one or UKS for higher multiplicity. Choose `hf`, `uhf`, `rohf`, `rks`, `uks`, `xtb` or `tasi` explicitly when needed. The last two use their own basis. The wrapper reads this small subset of the ORCA external file protocol, with paths relative to the request.

`water.inp`

```text
%pal nprocs 2 end
%pointcharges "sites.pc"
* xyzfile 0 1 "water qm.xyz"
```

`water qm.xyz` in Å

```text
3
Water
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.950000
H 0.895670 0.000000 -0.316663
```

`sites.pc` gives the number of sites and then charge in elementary charges followed by x, y and z in Å.

```text
2
 0.1  2.4 -0.7 0.6
-0.1 -2.0  0.5 0.0
```

`water.engrad` contains the embedded energy in Eh and 3N Cartesian energy derivatives in Eh/bohr, grouped by QM atom. `water.pcgrad` contains the site count and three fixed-width gradient components per site in the same units and order as the request. Negate the derivatives to obtain forces. `water.behemoth.out` records the command and electronic calculation. Give each concurrent step a separate basename. The script replaces the output pair on each step. Use `--keep-workdir` to retain the native files.

The tests cover formatting, counts, field overflow, paths, failed steps and a live water calculation with a known energy and gradients. They test the file protocol independently of an external MD package.

```sh
BEHEMOTH_BIN="$PWD/target/release/behemoth" python3 -m unittest discover -s src/embedding/wrappers
```
