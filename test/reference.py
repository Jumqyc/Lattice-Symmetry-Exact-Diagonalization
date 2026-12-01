'''Independent references for the tests. The library keeps no second implementation of the symmetry machinery, so the tests have to bring their own oracle. What they compare against is deliberately the cheapest thing that is still independent: the computational basis written out with ``itertools``, the Hamiltonian assembled densely straight from the couplings, and dense diagonalisation. Dense matrices are fine here, and only here. Import this module from a test script, which runs with ``test/`` on the path.'''

from itertools import product
from typing import Optional

import numpy as np


def basis_states(model, sztot: Optional[int] = None) -> list[tuple[int, ...]]:
    '''The computational basis of one charge sector, written out by hand.'''
    dim = model.physical_dim
    charge = model.local_charge
    return [state for state in product(range(dim), repeat=model.size_of_unit_cell)
            if sztot is None or sum(charge[digit] for digit in state) == sztot]


def hamiltonian(model, sztot: Optional[int] = None) -> np.ndarray:
    '''The Hamiltonian of one charge sector as a dense matrix.'''
    states = basis_states(model, sztot)
    index = {state: row for row, state in enumerate(states)}
    matrix = np.zeros((len(states), len(states)), dtype=complex)
    for row, state in enumerate(states):
        for coupling in model.couplings:
            for image, coefficient in coupling.coupling_pair(state).items():
                column = index.get(image)
                if column is not None:
                    # the coupling applies the Hamiltonian to the ket |state>, so
                    # the coefficient is <image|H|state>: row is the image
                    matrix[column, row] += coefficient
    return matrix


def spectrum(matrix: np.ndarray) -> np.ndarray:
    '''Ascending eigenvalues of a Hermitian matrix.'''
    return np.sort(np.linalg.eigvalsh(matrix))


def sector_spectrum(sectors: dict) -> np.ndarray:
    '''Ascending eigenvalues of the whole decomposition.'''
    return np.sort(np.concatenate([np.linalg.eigvalsh(sector.hamiltonian.toarray())
                                   for sector in sectors.values()]))
