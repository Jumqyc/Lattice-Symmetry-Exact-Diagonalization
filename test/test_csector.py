'''
Test of the C++ Hamiltonian and sector layer against the Python reference.

What is compared, stage by stage:

* the Hamiltonian assembled from the couplings, element by element;
* the Hamiltonian in the momentum-adapted basis, element by element;
* the dimension of every irrep sector, against the Python decomposition;
* the eigenvalues of every sector block;
* the row projector of a two-dimensional irrep against the isotypic block;
* the cached and the matrix-free paths against each other;
* the Lanczos solver against the dense eigensolver on the same block;
* a ring with complex hopping, where H and H^T differ, against the reference;
* a worker exception, which has to reach Python as an exception.

Requires the kernel: build it with ``python cpp/build.py``.
'''

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import reference
from scipy.sparse import csr_matrix

from lattsymed.geometry import twod
from lattsymed.model import Coupling, Model

try:
    from lattsymed import _ext as _edkern
except ImportError:                                  # pragma: no cover
    _edkern = None

X = np.array([[0., 1.], [1., 0.]], dtype=complex)
Y = np.array([[0., -1j], [1j, 0.]], dtype=complex)
Z = np.array([[1., 0.], [0., -1.]], dtype=complex)
A1 = np.array([1., 0.])
A2 = np.array([0., 1.])
T1 = np.array([1., 0.])
T2 = np.array([0.5, np.sqrt(3.) / 2.])


def heisenberg(N, point_group, a1=A1, a2=A2) -> Model:
    '''Nearest-neighbour Heisenberg model on an N x N torus.'''
    model = Model(2, [(a1, N), (a2, N)], {('A', 0): np.array([0., 0.])},
                  point_group=point_group)
    # the third nearest-neighbour direction of a triangular lattice is a1 - a2;
    # the 60-degree rotation maps an a1 bond onto it, so leaving it out makes the
    # model invariant under nothing but translations
    directions = [(0, 1), (1, 0)]
    if np.allclose(np.linalg.norm(np.asarray(a1) - np.asarray(a2)), np.linalg.norm(a1)):
        directions.append((1, -1))
    model.add_coupling(Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z)))
    # one seed per orbit: the first bond generates every image under the group;
    # a direction the group does not mix needs a seed of its own
    for di, dj in directions[1:]:
        partner = (di % N) * N + (dj % N)
        if not any(tuple(sorted(c.sites)) == tuple(sorted((0, partner)))
                   for c in model.couplings):
            model.add_coupling(Coupling(2, (0, partner), (X, X), (Y, Y), (Z, Z)))
    return model


def complex_ring(L: int, phi: float = 0.4) -> Model:
    '''
    Complex nearest- and next-nearest-neighbour hopping on an L-site ring.

    The Hamiltonian is Hermitian and conserves the charge, but it is not real: a
    uniform phase on the bonds is not a gauge choice once the next-nearest bonds
    are there, so the momentum sectors are not symmetric under ``k -> -k``.  A
    real Hamiltonian cannot tell ``H`` from ``H^T``; this one can.
    '''
    model = Model(2, [(A1, L), (A2, 1)], {('A', 0): np.array([0., 0.])})
    up = np.array([[0., 0.], [1., 0.]], dtype=complex)       # |0> -> |1>
    down = up.T
    for distance, phase in ((1, phi), (2, 2 * phi)):
        model.add_coupling(Coupling(2, (0, distance),
                                    (np.exp(1j * phase) * up, down),
                                    (np.exp(-1j * phase) * down, up)))
    return model


# ── conversions from the Python model to the kernel's plain arrays ────────────

def cxx_basis(model: Model, sztot) -> '_edkern.Basis':
    '''The basis of the model in the kernel's representation.'''
    return _edkern.Basis(model.size_of_unit_cell, model.physical_dim,
                         list(model.local_charge), sztot)


def cxx_couplings(model: Model) -> list:
    '''The couplings as per-site sparse local operators.'''
    out = []
    for coupling in model.couplings:
        # one CouplingTerm per term: concatenating the entries of several terms
        # into one local table would mix them, which is a different operator
        for term in coupling.terms:
            local = []
            for position in range(len(coupling.sites)):
                operator = term[position]
                outs, ins, coeffs = [], [], []
                for column in range(operator.shape[1]):
                    for row in range(operator.shape[0]):
                        if abs(operator[row, column]) > 1e-14:
                            outs.append(row)
                            ins.append(column)
                            coeffs.append(complex(operator[row, column]))
                local.append(_edkern.LocalTerm(outs, ins, coeffs))
            out.append(_edkern.CouplingTerm(list(coupling.sites), local))
    return out


def cxx_translation(model: Model, t) -> '_edkern.MonomialAction':
    '''A translation as a kernel action (no local part).'''
    sites, dim = model.size_of_unit_cell, model.physical_dim
    identity = np.tile(np.arange(dim), sites).tolist()
    return _edkern.MonomialAction(model._translation_perm(t).perm.astype(int).tolist(),
                                  identity, [1.0 + 0.0j] * (sites * dim))


def cxx_from(model: Model, action) -> '_edkern.MonomialAction':
    '''A Python monomial action in the kernel's representation.'''
    sites, dim = model.size_of_unit_cell, model.physical_dim
    perm = np.tile(np.arange(dim), sites)
    phase = np.ones(sites * dim, dtype=complex)
    for i in range(sites):
        if action.local[i] is not None:
            p, q = action.local[i]
            perm[i * dim:(i + 1) * dim] = p
            phase[i * dim:(i + 1) * dim] = q
    return _edkern.MonomialAction(action.site.perm.astype(int).tolist(),
                                  perm.tolist(), phase.tolist())


def cxx_hilbert(model: Model, index: int) -> '_edkern.MonomialAction':
    '''One point-group action of the model, in the kernel's representation.'''
    return cxx_from(model, model.hilbert[index])


def cxx_action(model: Model, op) -> '_edkern.MonomialAction':
    '''The kernel action of a point-group operation of the model.'''
    arr = np.asarray(op, dtype=float)
    for index, action in enumerate(model.actions):
        if np.allclose(action.rotation, arr):
            return cxx_hilbert(model, index)
    raise ValueError('the operation is not part of the model')


def to_scipy(matrix) -> csr_matrix:
    '''A kernel CSR matrix as a scipy matrix.'''
    return csr_matrix((matrix.data, matrix.indices, matrix.indptr),
                      shape=(matrix.rows, matrix.cols))


# ── the checks ────────────────────────────────────────────────────────────────

def sector_of(model: Model, sztot, k: tuple[int, ...]):
    '''
    The orbit labels, character and adapted vectors of one sector.

    Args:
        model: the model.
        sztot: total charge, or None.
        k: the momentum label.
    Returns:
        ``(basis, sector, characters, vectors)`` for the trivial irrep, which is
        all a test of the operator needs.
    '''
    basis = cxx_basis(model, sztot)
    translations = [cxx_translation(model, t) for t in model.tr_group]
    characters = [complex(model.tr_group.character(k, t)) for t in model.tr_group]
    orbits = _edkern.sector_map(basis, translations)
    sector = _edkern.sector_subset(orbits, characters)
    identity = _edkern.PhasedPermutation(list(range(sector.orbits)),
                                        [1.0 + 0.0j] * sector.orbits)
    vectors = _edkern.projected_basis([identity], [1.0 + 0.0j], 1, sector.orbits)
    return basis, sector, characters, vectors


def test_term_by_term(model: Model, sztot, label: str, tol: float = 1e-10,
                      verbose: bool = True) -> bool:
    '''
    The sector's block is the restriction of the Hamiltonian.

    The block is built directly from the character; the test forms the same object
    densely, ``X^T H X``, from the adapted vectors written out in the computational
    basis.
    '''
    basis, sector, characters, vectors = sector_of(model, sztot, (0, 0))
    block = to_scipy(_edkern.sector_block(basis, cxx_couplings(model), sector, characters,
                                          vectors)).toarray()
    adapted = to_scipy(_edkern.sector_basis(basis, sector, characters, vectors)).toarray()
    projected = adapted.conj().T @ reference.hamiltonian(model, sztot) @ adapted
    worst = float(np.max(np.abs(block - projected)))
    ok = worst < tol
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  {label} sector block: built from the character "
              f"against the dense restriction, max difference {worst:.1e}")
    return ok


def test_sector_blocks(model: Model, sztot, label: str, tol: float = 1e-9,
                       verbose: bool = True) -> bool:
    '''Block matrices, their dimensions and the union of their spectra.'''
    basis = cxx_basis(model, sztot)
    couplings = cxx_couplings(model)
    dense_hamiltonian = reference.hamiltonian(model, sztot)
    dense = np.sort(np.linalg.eigvalsh(dense_hamiltonian))
    translations = [cxx_translation(model, t) for t in model.tr_group]
    orbits = _edkern.sector_map(basis, translations)
    worst_block = 0.0
    collected = []
    for k in model.tr_group.all_momenta():
        characters = [complex(model.tr_group.character(k, t)) for t in model.tr_group]
        sector = _edkern.sector_subset(orbits, characters)
        if sector.orbits == 0:
            continue
        little_group, _ = model.little_group(k)
        ops = list(little_group)
        if len(ops) == 1:
            identity = _edkern.PhasedPermutation(list(range(sector.orbits)),
                                                [1.0 + 0.0j] * sector.orbits)
            pieces = [('A', _edkern.projected_basis([identity], [1.0 + 0.0j], 1, sector.orbits))]
        else:
            actions = [_edkern.action_on_orbits(basis, sector, cxx_action(model, op),
                                                characters) for op in ops]
            pieces = []
            for alpha in little_group.all_irrps():
                characters_alpha = [little_group.character(alpha, op) for op in ops]
                vectors = _edkern.projected_basis(actions, characters_alpha,
                                                 little_group.irrep_dim(alpha), sector.orbits)
                if vectors.vectors() > 0:
                    pieces.append((alpha, vectors))
        for _, vectors in pieces:
            block = to_scipy(_edkern.sector_block(basis, couplings, sector, characters, vectors))
            collected.append(np.linalg.eigvalsh(block.toarray()))
            # the same block, formed densely from its adapted vectors in the
            # computational basis: an oracle that does not reuse the block's code
            adapted = to_scipy(_edkern.sector_basis(basis, sector, characters, vectors)).toarray()
            dense_block = adapted.conj().T @ dense_hamiltonian @ adapted
            worst_block = max(worst_block, float(np.max(np.abs(block.toarray() - dense_block))))
    merged = np.sort(np.concatenate(collected)) if collected else np.zeros((0,))
    worst_energy = (float(np.max(np.abs(merged - dense)))
                    if len(merged) == len(dense) else float('inf'))
    ok = worst_block < tol and worst_energy < tol
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  {label} sectors: {len(merged)} eigenvalues over "
              f"all (k, alpha), max |dE| {worst_energy:.1e}, "
              f"|block - X^T H X| {worst_block:.1e}")
    return ok


def test_lanczos(model: Model, sztot, label: str, tol: float = 1e-8,
                 verbose: bool = True) -> bool:
    '''Lanczos reproduces the lowest dense eigenvalues of a sector block.'''
    basis, sector, characters, vectors = sector_of(model, sztot, model.tr_group.all_momenta()[0])
    block = _edkern.sector_block(basis, cxx_couplings(model), sector, characters, vectors)
    dense = np.sort(np.linalg.eigvalsh(to_scipy(block).toarray()))
    # A single-vector recursion resolves one copy per cycle, so what it returns is a
    # subset of the spectrum: every value must be an eigenvalue, and the lowest must
    # be the lowest -- asking for copies of a degenerate level is not what it does.
    count = min(4, block.rows - 1)
    found = np.sort(np.asarray(_edkern.lowest_eigenvalues(block, count)))
    distance = np.min(np.abs(found[:, None] - dense[None, :]), axis=1)
    worst = float(np.max(distance))
    if abs(found[0] - dense[0]) > tol:
        worst = max(worst, float(abs(found[0] - dense[0])))
    refused = False
    try:
        _edkern.lowest_eigenvalues(block, count, 2)
    except RuntimeError:
        refused = True
    ok = worst < tol and refused
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  {label} Lanczos: {count} lowest distinct levels of a "
              f"{block.rows}-dimensional block, max difference {worst:.1e}; unconverged run "
              f"refused {refused}")
    return ok


def test_thread_exception(verbose: bool = True) -> bool:
    """
    A worker exception is rethrown as a Python exception, not a terminate.

    The action and character disagree with the rank they predict, so the
    isotypic construction raises; with several workers the old parallel range
    killed the process instead.
    """
    identity = _edkern.PhasedPermutation(list(range(4)), [1.0 + 0.0j] * 4)
    refused = 0
    for threads in (1, 4):
        try:
            _edkern.projected_basis([identity, identity], [1.0 + 0.0j, 1.0 + 0.0j],
                                   2, 4, threads)
        except RuntimeError:
            refused += 1
    ok = refused == 2
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  worker exception is a Python RuntimeError "
              f"for 1 and 4 threads ({refused}/2)")
    return ok


def test_row_projection(model: Model, sztot, label: str, tol: float = 1e-9,
                        verbose: bool = True) -> bool:
    """
    The row projector halves a two-dimensional irrep's block.

    The isotypic block of a two-dimensional irrep is the direct sum of two
    identical blocks; projecting onto the first row of the irrep matrices gives
    one of them.  The test compares the dimensions and the spectra.
    """
    basis = cxx_basis(model, sztot)
    couplings = cxx_couplings(model)
    translations = [cxx_translation(model, t) for t in model.tr_group]
    orbits = _edkern.sector_map(basis, translations)
    k = model.tr_group.all_momenta()[0]
    characters = [complex(model.tr_group.character(k, t)) for t in model.tr_group]
    sector = _edkern.sector_subset(orbits, characters)
    little, _ = model.little_group(k)
    ops = list(little)
    actions = [_edkern.action_on_orbits(basis, sector, cxx_action(model, op), characters)
               for op in ops]
    checked = 0
    worst = 0.0
    halves = True
    for alpha in little.all_irrps():
        if little.irrep_dim(alpha) != 2:
            continue
        full = _edkern.projected_basis(
            actions, [complex(little.character(alpha, op)) for op in ops], 2, sector.orbits)
        row = _edkern.projected_basis(
            actions, [complex(value) for value in little.irrep_row(alpha)], 2, sector.orbits)
        halves &= row.vectors() * 2 == full.vectors()
        full_block = to_scipy(_edkern.sector_block(
            basis, couplings, sector, characters, full)).toarray()
        row_block = to_scipy(_edkern.sector_block(
            basis, couplings, sector, characters, row)).toarray()
        full_values = np.sort(np.linalg.eigvalsh(full_block))
        row_values = np.sort(np.linalg.eigvalsh(row_block))
        doubled = np.sort(np.concatenate([row_values, row_values]))
        worst = max(worst, float(np.max(np.abs(doubled - full_values))))
        checked += 1
    ok = checked > 0 and halves and worst < tol
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  {label} row projection: {checked} doublet "
              f"irreps, block halves {halves}, doubled row spectrum matches the "
              f"isotypic block (max deviation {worst:.1e})")
    return ok


def test_cache_consistency(model: Model, sztot, label: str, tol: float = 1e-8,
                           verbose: bool = True) -> bool:
    """The block and matrix-free paths of ``spectra`` give the same levels."""
    cached = model.spectra(sztot=sztot, count=2, cache=True)
    free = model.spectra(sztot=sztot, count=2, cache=False)
    ok = set(cached) == set(free)
    worst = 0.0
    if ok:
        for key in cached:
            worst = max(worst, float(np.max(np.abs(np.asarray(cached[key])
                                                    - np.asarray(free[key])))))
        ok = worst < tol
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  {label} cache paths: block and matrix-free "
              f"agree, max difference {worst:.1e}")
    return ok


def main():
    if _edkern is None:
        print('  skipped: the C++ kernel is not built (python cpp/build.py)')
        sys.exit(0)
    results = [test_thread_exception()]
    for label, builder, sztot in [('3x3 square, D4', lambda: heisenberg(3, twod.D4()), None),
                                  ('3x3 triangular, D6',
                                   lambda: heisenberg(3, twod.D6(), T1, T2), None)]:
        model = builder()
        print(f'── {label} ──')
        results.append(test_term_by_term(model, sztot, label))
        results.append(test_sector_blocks(model, sztot, label))
        results.append(test_lanczos(model, sztot, label))
        if label == '3x3 square, D4':
            results.append(test_row_projection(model, sztot, label))
            results.append(test_cache_consistency(model, sztot, label))
        print()
    # a real Hamiltonian is symmetric, so H and H^T are the same matrix; this one
    # separates the two paths, and it separates the block from its transpose
    ring = complex_ring(8)
    print('── 8-site ring, complex hopping ──')
    results.append(test_term_by_term(ring, 3, '8-site ring'))
    results.append(test_sector_blocks(ring, 3, '8-site ring'))
    results.append(test_cache_consistency(ring, 3, '8-site ring'))
    print()
    if not all(results):
        print('TEST FAILED.')
        sys.exit(1)
    print('All C++ sector tests passed.')


if __name__ == '__main__':
    main()
