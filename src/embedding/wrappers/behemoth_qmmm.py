#!/usr/bin/env python3
"""Run Behemoth-QC as the external QM engine of a point-charge QM/MM driver.

Reads %pal nprocs, %pointcharges and *xyzfile charge multiplicity geometry.
Select the QM method and basis through options or the environment.
Writes sibling .engrad and .pcgrad files after a successful Behemoth calculation.
"""
import argparse
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def read_request(path):
    """Resolve one driver's QM structure and site file relative to the request."""
    sites, geometries, counts = [], [], []
    for line in path.read_text().splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        lower = [f.lower() for f in fields]
        if lower[0] == '%pointcharges':
            if len(fields) != 2:
                raise ValueError('expected %pointcharges followed by one filename')
            sites.append(fields[1])
        if lower[0] == '*xyzfile' or lower[:2] == ['*', 'xyzfile']:
            geometry = fields[1:] if lower[0] == '*xyzfile' else fields[2:]
            if len(geometry) != 3:
                raise ValueError('expected *xyzfile charge multiplicity filename')
            geometries.append(geometry)
        if 'nprocs' in lower:
            index = lower.index('nprocs')
            if index + 1 == len(fields):
                raise ValueError('missing nprocs value')
            counts.append(int(fields[index + 1]))
    if len(sites) != 1 or len(geometries) != 1 or len(counts) > 1:
        raise ValueError('expected one %pointcharges and one *xyzfile declaration, and at most one nprocs')
    charge, multi, xyz = geometries[0]
    procs = counts[0] if counts else 1
    if int(multi) < 1 or procs < 1:
        raise ValueError('multiplicity and nprocs must be positive')
    return (int(charge), int(multi), procs,
            (path.parent / xyz).resolve(strict=True), (path.parent / sites[0]).resolve(strict=True))


def validate_outputs(engrad, pcgrad, xyz, charges):
    """Check both counts, gradients and energy before exposing either file."""
    qm_count = int(xyz.read_text().splitlines()[0])
    charge_rows = [line.split('#', 1)[0].strip() for line in charges.read_text().splitlines()]
    mm_count = int(next(line for line in charge_rows if line))
    text = engrad.read_text()
    if '# The current total energy in Eh\n' not in text or '# The current gradient in Eh/bohr\n' not in text:
        raise ValueError('missing energy/gradient section in Behemoth output')
    values = [float(line) for line in text.splitlines() if line.strip() and not line.startswith('#')]
    if len(values) != 1 + 3 * qm_count or not all(map(math.isfinite, values)):
        raise ValueError('wrong QM gradient size or non-finite result')
    rows = pcgrad.read_text().splitlines()
    if int(rows[0]) != mm_count or len(rows) != mm_count + 1:
        raise ValueError('wrong MM gradient site count')
    mm_values = []
    for row in rows[1:]:
        components = list(map(float, row.split()))
        if len(components) != 3 or not all(map(math.isfinite, components)):
            raise ValueError('invalid MM gradient row')
        mm_values.append(components)
    return values[0], values[1:], mm_values


def write_driver_outputs(engrad, pcgrad, energy, qm_gradient, mm_gradient):
    """Write the driver's fixed-width energy and gradient fields.

    Amber's ORCA readers can use fixed Fortran formats, notably 3(f17.12)
    for MM gradients. Native Behemoth output retains higher precision.
    """
    def field(value, width, decimals):
        text = f'{value:{width}.{decimals}f}'
        if not math.isfinite(value) or len(text) != width:
            raise ValueError('gradient/energy exceeds the external driver field width')
        return text
    qm_text = '# The current total energy in Eh\n\n' + field(energy, 22, 12)
    qm_text += '\n# The current gradient in Eh/bohr\n\n'
    qm_text += ''.join(field(value, 16, 10) + '\n' for value in qm_gradient)
    mm_text = str(len(mm_gradient)) + '\n'
    mm_text += ''.join(''.join(field(value, 17, 12) for value in row) + '\n' for row in mm_gradient)
    engrad.write_text(qm_text)
    pcgrad.write_text(mm_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--binary', default=os.environ.get('BEHEMOTH_BIN') or shutil.which('behemoth-qc') or 'behemoth')
    parser.add_argument('--method', choices=['auto', 'hf', 'uhf', 'rohf', 'rks', 'uks', 'xtb', 'tasi'], default=os.environ.get('BEHEMOTH_METHOD', 'auto'))
    parser.add_argument('--functional', default=os.environ.get('BEHEMOTH_FUNCTIONAL', 'r2SCAN'))
    parser.add_argument('--basis', default=os.environ.get('BEHEMOTH_BASIS', 'def2-svp'))
    parser.add_argument('--keep-workdir', action='store_true')
    args = parser.parse_args()
    request = args.input.resolve(strict=True)
    charge, multi, procs, xyz, charges = read_request(request)
    method = ('rks' if multi == 1 else 'uks') if args.method == 'auto' else args.method
    outputs = [request.with_suffix(suffix) for suffix in ['.engrad', '.pcgrad']]
    log = request.with_suffix('.behemoth.out')
    for output in [*outputs, log]:
        if output.is_symlink() or any(output.resolve() == f or (output.exists() and output.samefile(f)) for f in (request, xyz, charges)):
            raise ValueError(f'output would overwrite input: {output}')
    # A failed QM calculation must not leave an old gradient for a later step.
    for output in outputs:
        output.unlink(missing_ok=True)
    executable = shutil.which(args.binary)
    if executable is None:
        raise ValueError(f'Behemoth executable not found: {args.binary}')
    executable = str(Path(executable).resolve())
    work = Path(tempfile.mkdtemp(prefix=f'.{request.stem}.behemoth-', dir=request.parent))
    local_xyz = work / 'qm.xyz'
    shutil.copy2(xyz, local_xyz)
    qm, mm = local_xyz.with_suffix('.engrad'), work / 'result.pcgrad'
    command = [executable, '--xyz', str(local_xyz), '--method', method,
               '--charge', str(charge), '--multi', str(multi), '--nproc', str(procs),
               '--point-charges', str(charges), '--engrad', '--pcgrad', str(mm)]
    if method not in ['xtb', 'tasi']:
        command += ['--basis', args.basis]
    if method == 'xtb':
        command += ['--scf-ethresh', '1e-12', '--scf-qconv', '1e-9']
    if method in ['rks', 'uks']:
        command += ['--functional', args.functional]
    try:
        log.unlink(missing_ok=True)
        with log.open('x') as stream:
            stream.write('Behemoth QM command: ' + shlex.join(command) + '\n')
            stream.flush()
            subprocess.run(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT, check=True)
        energy, qm_gradient, mm_gradient = validate_outputs(qm, mm, xyz, charges)
        write_driver_outputs(qm, mm, energy, qm_gradient, mm_gradient)
        os.replace(qm, outputs[0])
        os.replace(mm, outputs[1])
    except Exception:
        for output in outputs:
            output.unlink(missing_ok=True)
        print(f'QM calculation failed; log: {log}; work directory: {work}', file=sys.stderr)
        raise
    else:
        if not args.keep_workdir:
            shutil.rmtree(work)
        print(f'Wrote {outputs[0]} and {outputs[1]}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, IndexError, StopIteration, subprocess.CalledProcessError) as error:
        print(f'Behemoth QM wrapper: {error}', file=sys.stderr)
        sys.exit(1)
