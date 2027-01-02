# Checking the ground-state PT2 gradients

**[Timings and accuracy](../../docs/benchmarks/pt2-gradients.md)** · **[Job records](measurements.csv)** · **[Cartesian gradients](gradients.csv)**

The tables cover 19 cc-pVDZ energy and analytical gradient calculations, plus eight displaced energies for four independent slope checks. All use neutral closed shells and the automatic frozen core. The geometries are [formaldehyde](../cc_pvdz_20270102/geometries/formaldehyde.xyz), [acetone](../../examples/dft/acetone_pbe0.inp) and [phenylalanine](../cc_pvdz_20270102/geometries/phenylalanine.xyz). The acetone coordinates come directly from the input. The six fitted-HF scaling inputs come from the [job catalog](../cc_pvdz_20270102/jobs.csv).

## Verify without running chemistry

From this directory, the following command checks the input choices, the coverage of the gradient tables, the scaling results, the 8 GiB controls and the four finite differences. It uses only Python 3.10 or later and its standard library.

```sh
python3 verify.py
```

## Generate ordinary inputs

Choose a new directory. This step only writes molecular inputs and geometries.

```sh
python3 prepare.py runs
```

| Stem in `runs` | Job | Output used for the table |
|---|---|---|
| `mp2jkg-{1,4,8}`, `rimp2jkg-{1,4,8}` | Phenylalanine, RI-JK HF, conventional or fitted MP2, indicated core count | Native report |
| `phe-auto`, `phe-bare` | Phenylalanine, B2PLYP with RI-JK, fitted or conventional PT2 | Native report |
| `conv-8g`, `ri-8g` | Phenylalanine MP2 or RI-MP2 on RI-JK HF, 8 GiB test | JSON |
| `med-hf-mp2`, `med-hf-ri`, `phe-hf-mp2`, `phe-hf-ri` | Acetone or phenylalanine on conventional HF | JSON |
| `auto`, `exact`, `rionly` | Formaldehyde with B2PLYP. Both fits, only JK, only PT2, respectively | JSON |
| `med-ri`, `med-bare` | Acetone with B2PLYP and RI-JK, fitted or conventional PT2 | JSON |
| Suffix `-minus` or `-plus` | Phenylalanine energy at the displaced geometry, eight cores | JSON |

## Measure a job

Use the absolute path to the release executable. On this Linux host the eight physical cores used for the benchmark are CPUs 0, 2, 4, 6, 8, 10, 12 and 14. Adjust the mask to the host. The following Bash example runs one case. Set `case_name` to the input stem, omitting `.inp`. For the complete check, run each case once, sequentially. Use a fresh directory to repeat a measurement.

```bash
cd runs
exe=/absolute/path/to/target/release/behemoth
case_name=mp2jkg-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=$(awk '$1 == "nproc" {print $3}' "$case_name.inp")
case "$RAYON_NUM_THREADS" in
  1) mask=0 ;;
  4) mask=0,2,4,6 ;;
  8) mask=0,2,4,6,8,10,12,14 ;;
esac
args=(--json "$case_name.json")
case "$case_name" in
  mp2jkg-[148]|rimp2jkg-[148]|phe-auto|phe-bare) args=() ;;
esac
(
  case "$case_name" in
    *-8g) ulimit -v 8388608 || exit 1 ;;
  esac
  taskset -c "$mask" /usr/bin/time -f '%e %M' -o "$case_name.time" \
    timeout -k 4s 2075s "$exe" "${args[@]}" "$case_name.inp" > "$case_name.out" 2>&1
)
```

The two 8 GiB controls set both `memory = 8192` in MiB and the process address-space limit in KiB. Only those two cases use that additional constraint. All measurements include SCF. The Fock or hybrid J/K timer is part of the SCF time. The RI provider timer overlaps AO integral setup. Leave unavailable fields empty.

## Extract measurements

After all jobs have completed, return to this directory. The extractor reads outputs and requires a fresh destination. A failed job, a missing timing or a nonfinite gradient invalidates the extraction.

```sh
cd ..
python3 verify.py --collect runs collected
```

`measurements.csv` contains energies in Eₕ, times in seconds and maximum resident sizes in KiB. `gradients.csv` gives the unprojected derivatives in Eₕ/bohr, one row per atom, in input order. Native gradients retain the ten decimal places printed by the executable. JSON values retain their serialized precision. The sign convention is the positive derivative of the total energy. The displaced energies use the x coordinate of atom 2 (oxygen) with a nominal step of 0.00015 bohr on each side. The denominator is the actual distance between the two displaced coordinates in the output, recorded as `span_bohr`. This accounts for the conversion between ångströms and bohr used by the XYZ reader. The two displacements retain the same basis, core count, SCF fit and PT2 fit as the corresponding gradient.
