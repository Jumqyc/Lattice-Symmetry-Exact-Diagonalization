'''
The Heisenberg model on a 3x3 torus: every sector decomposition reproduces the
dense spectrum.

Three things are compared, each with fewer symmetries than the next:

* the dense Hamiltonian, assembled straight from the couplings, and diagonalised;
* the momentum sectors alone, without the point group;
* the full decomposition, with the point group and with the spin flip.

The first is the oracle and lives in ``reference.py``; it shares no code with the
library, so agreement is not a tautology.  The last two are built by the kernel.
'''

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib

import numpy as np

from lattsymed.geometry import twod
try:
    from lattsymed import _ext as _edkern
except ImportError:                          # pragma: no cover
    _edkern = None
from lattsymed import _kernel as kernel
import reference
from lattsymed.model import Coupling, Model

X = np.array([[0., 1.], [1., 0.]], dtype=complex)
Y = np.array([[0., -1.], [1., 0.]], dtype=complex) * 1j
Z = np.array([[1., 0.], [0., -1.]], dtype=complex)


def build_heisenberg_model() -> Model:
    '''The 3x3 square-lattice Heisenberg model with D4 symmetry.'''
    model = Model(2, [(np.array([1., 0.]), 3), (np.array([0., 1.]), 3)],
                  {('A', 0): np.array([0., 0.])}, point_group=twod.D4())
    for i in range(3):
        for j in range(3):
            site = i * 3 + j
            right = i * 3 + (j + 1) % 3
            down = ((i + 1) % 3) * 3 + j
            model.add_coupling(Coupling(2, (site, right), (X, X), (Y, Y), (Z, Z)))
            model.add_coupling(Coupling(2, (site, down), (X, X), (Y, Y), (Z, Z)))
    return model


def momentum_spectrum(model, sztot=None) -> np.ndarray:
    '''
    The whole spectrum through the momentum sectors alone.

    Args:
        model: the model.
        sztot: total charge, or None for the whole space.
    Returns:
        The eigenvalues, ascending, with the momentum projection applied and the
        point group not resolved: every momentum sector is one block.
    '''
    basis = kernel.basis_of(model, sztot)
    terms = kernel.coupling_terms(model)
    translations = kernel.translations(model)
    orbits = _edkern.sector_map(basis, translations)
    values = []
    for k in model.tr_group.all_momenta():
        characters = [complex(model.tr_group.character(k, t)) for t in model.tr_group]
        sector = _edkern.sector_subset(orbits, characters)
        if sector.orbits == 0:
            continue
        identity = _edkern.PhasedPermutation(list(range(sector.orbits)),
                                            [1.0 + 0.0j] * sector.orbits)
        vectors = _edkern.isotypic_basis([identity], [1.0 + 0.0j], 1, sector.orbits)
        block = _edkern.sector_block(basis, terms, sector, characters, vectors)
        values.append(np.linalg.eigvalsh(kernel.to_scipy(block).toarray()))
    return np.sort(np.concatenate(values))


def report(name: str, found: np.ndarray, want: np.ndarray, tol: float = 1e-10) -> bool:
    '''
    Compare two spectra and print the result.

    Args:
        name: label for the line.
        found: the spectrum under test.
        want: the reference spectrum.
        tol: tolerance on the largest difference.
    Returns:
        True if the spectra agree.
    '''
    if len(found) != len(want):
        print(f'  FAIL {name}: {len(found)} eigenvalues against {len(want)}')
        return False
    difference = float(np.max(np.abs(found - want)))
    print(f"  {'✓' if difference < tol else 'FAIL'}  {name}: {len(found)} eigenvalues, "
          f"max |ΔE| = {difference:.1e}")
    return difference < tol


def main() -> None:
    if _edkern is None:
        print('  skipped: the C++ kernel is not built (python cpp/build.py)')
        sys.exit(0)
    model = build_heisenberg_model()
    print(f'3x3 Heisenberg, D4: {model.size_of_unit_cell} sites, '
          f'|G_tr| = {len(model.tr_group)}, |G_pt| = {len(list(model.point_group))}')
    dense = reference.spectrum(reference.hamiltonian(model))
    print(f'  reference: {len(dense)} states, dense diagonalisation')

    ok = report('momentum sectors', momentum_spectrum(model), dense)
    ok &= report('full decomposition', reference.sector_spectrum(model.build_sectors()), dense)

    flipped = model.build_sectors(spin_flip=True)
    ok &= report('full decomposition + spin flip', reference.sector_spectrum(flipped), dense)
    dimensions = sum(sector.dim for sector in flipped.values())
    ok &= dimensions == len(dense)
    print(f"  {'✓' if dimensions == len(dense) else 'FAIL'}  dimensions add up: "
          f"{dimensions}/{len(dense)}")

    print('Test passed.' if ok else 'TEST FAILED.')
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
