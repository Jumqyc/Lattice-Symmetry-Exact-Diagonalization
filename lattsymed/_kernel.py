'''The bridge between the Python model and the compiled kernel: the model as the arrays the kernel takes, and the kernel's sparse results back as scipy matrices. It decides no physics.'''

from typing import TYPE_CHECKING, Optional

import numpy as np
import scipy.sparse as sp

try:
    from . import _ext
except ImportError:                     # pragma: no cover - the kernel is optional
    _ext = None

if TYPE_CHECKING:                        # pragma: no cover
    from .model import Model


def require() -> None:
    '''Raise a clear error if the compiled extension is missing.'''
    if _ext is None:
        raise RuntimeError(
            "the compiled kernel is not available: build it with 'python cpp/build.py'")


# ── the model, as the kernel's arrays ─────────────────────────────────────────

def basis_of(model: 'Model', sztot: Optional[int]):
    '''The computational basis of one charge sector as the kernel's ``Basis``. Args: model -- the model; sztot -- total charge, or ``None`` for the whole space. Returns: the ``_ext.Basis``.'''
    require()
    return _ext.Basis(model.size_of_unit_cell, model.physical_dim,
                         list(model.local_charge), sztot)


def coupling_terms(model: 'Model') -> list:
    '''The Hamiltonian terms as kernel objects, one per (coupling, product). Args: model -- the model. Returns: a list of ``_ext.CouplingTerm``.'''
    require()
    terms = []
    for coupling in model.couplings:
        for term in coupling.terms:
            local = []
            for position in range(len(coupling.sites)):
                operator = term[position]
                outs, ins, coeffs = [], [], []
                for column in range(operator.shape[1]):
                    for row in range(operator.shape[0]):
                        if abs(operator[row, column]) <= 1e-14:
                            continue
                        outs.append(row)
                        ins.append(column)
                        coeffs.append(complex(operator[row, column]))
                local.append(_ext.LocalTerm(outs, ins, coeffs))
            terms.append(_ext.CouplingTerm(list(coupling.sites), local))
    return terms


def monomial_of(model: 'Model', site_perm: np.ndarray,
                local: list) -> '_ext.MonomialAction':
    '''One monomial action in the kernel's representation. Args: model -- the model; site_perm -- the preimage array; local -- the per-site local monomial, ``None`` where the state is left alone. Returns: the ``_ext.MonomialAction``.'''
    require()
    sites, dim = model.size_of_unit_cell, model.physical_dim
    perm = np.tile(np.arange(dim), sites)
    phase = np.ones(sites * dim, dtype=complex)
    for site in range(sites):
        if local[site] is None:
            continue
        local_perm, local_phase = local[site]
        perm[site * dim:(site + 1) * dim] = local_perm
        phase[site * dim:(site + 1) * dim] = local_phase
    return _ext.MonomialAction(site_perm.astype(int).tolist(),
                                  perm.tolist(), phase.tolist())


def translations(model: 'Model') -> list:
    '''The translations as kernel actions, in ``model.tr_group`` order. Args: model -- the model. Returns: a list of ``_ext.MonomialAction``.'''
    require()
    sites, dim = model.size_of_unit_cell, model.physical_dim
    identity = np.tile(np.arange(dim), sites).tolist()
    return [_ext.MonomialAction(model._translation_perm(t).astype(int).tolist(),
                                   identity, [1.0 + 0.0j] * (sites * dim))
            for t in model.tr_group]


# ── sparse results, as scipy matrices ─────────────────────────────────────────

def to_scipy(matrix) -> sp.csr_matrix:
    '''A kernel CSR matrix as a scipy matrix. Args: matrix -- the ``_ext.SparseMatrix``. Returns: the ``scipy.sparse.csr_matrix``.'''
    return sp.csr_matrix((matrix.data, matrix.indices, matrix.indptr),
                         shape=(matrix.rows, matrix.cols))






# ── the sector decomposition ──────────────────────────────────────────────────

def _compose(first, second, count: int) -> '_ext.PhasedPermutation':
    '''The phased permutation ``first * second``.'''
    act = [int(first.act[int(second.act[x])]) for x in range(count)]
    phase = [second.phase[x] * first.phase[int(second.act[x])] for x in range(count)]
    return _ext.PhasedPermutation(act, phase)


def _projected(actions: list, coefficients: list, flip, parity, dim: int, count: int,
               threads: int):
    '''The adapted vectors of one sector. Args: actions -- the little-group actions on the orbit labels; coefficients -- the projection coefficients (characters or a row); flip -- the spin flip as a kernel action, or ``None``; parity -- ``+1`` or ``-1`` when the flip is resolved; dim -- dimension of the little-group irrep; count -- number of orbits; threads -- kernel threads. Returns: the ``_ext.SectorVectors``.'''
    if parity is None:
        return _ext.projected_basis(actions, coefficients, dim, count, threads)
    # the spin flip commutes with the whole group, so the resolution is the product
    # irrep of G_k x Z_2: the elements are (r, 0) and (r, 1), and the coefficients
    # are c(r) and s c(r)
    both = list(actions) + [_compose(action, flip, count) for action in actions]
    both_coefficients = list(coefficients) + [value * parity for value in coefficients]
    return _ext.projected_basis(both, both_coefficients, dim, count, threads)


def _setup(model: 'Model', sztot: Optional[int], spin_flip: bool) -> tuple:
    '''The objects every sector of one call shares. Args: model -- the model; sztot -- total charge, or ``None``; spin_flip -- whether the parity is resolved. Returns: ``(basis, terms, orbits, spin)``.'''
    basis = basis_of(model, sztot)
    terms = coupling_terms(model)
    orbits = _ext.sector_map(basis, translations(model))
    spin = None
    if spin_flip:
        flip_site, flip_local = model._spin_flip_action()
        spin = monomial_of(model, flip_site, flip_local)
    return basis, terms, orbits, spin


def _momentum_setup(model: 'Model', basis, orbits, spec, spin) -> tuple:
    '''What one momentum needs, computed once for all its irreps. Args: model -- the model; basis -- the computational basis; orbits -- the orbit labels of the whole basis; spec -- one sector of the momentum, for its translation character; spin -- the spin flip as a kernel action, or ``None``. Returns: ``(sector, characters, actions, flip)``.'''
    characters = [complex(value) for value in spec.translation_characters]
    sector = _ext.sector_subset(orbits, characters)
    little, _ = model.little_group(spec.key[0])
    if sector.orbits == 0:
        return sector, characters, [], None
    if len(little.group) == 1:
        actions = [_ext.PhasedPermutation(list(range(sector.orbits)),
                                         [1.0 + 0.0j] * sector.orbits)]
    else:
        actions = []
        for element in little.embedding:
            source = int(element)
            site = model.on_sites(source)
            local = [model.on_locals(source, index)
                     for index in range(model.size_of_unit_cell)]
            actions.append(_ext.action_on_orbits(
                basis, sector, monomial_of(model, site, local), characters))
    flip = None
    if spin is not None:
        flip = _ext.action_on_orbits(basis, sector, spin, characters)
    return sector, characters, actions, flip


def sector_pieces(model: 'Model', basis, orbits, spin, spin_flip: bool,
                  sztot: Optional[int] = None, only: Optional[set] = None,
                  rows: bool = False):
    '''One sector at a time, from its translation character. Args: model -- the model; basis -- the basis; orbits -- the orbit labels; spin -- the spin flip or ``None``; spin_flip -- whether the parity is resolved; sztot -- total charge or ``None``; only -- the sector keys to build, or ``None``; rows -- project onto the first row of a two-dimensional irrep. Yields: ``(spec, sector, characters, vectors)``.'''
    setup = {}
    for spec in model.sector_specs(sztot, spin_flip):
        if only is not None and spec.key not in only:
            continue
        k = spec.key[0]
        if k not in setup:
            setup[k] = _momentum_setup(model, basis, orbits, spec, spin)
        sector, characters, actions, flip = setup[k]
        if sector.orbits == 0:
            continue
        coefficients = spec.little_row if rows else spec.little_characters
        vectors = _projected(actions, [complex(value) for value in coefficients],
                             flip, spec.key[2], spec.little_dim,
                             sector.orbits, 0)
        if vectors.vectors() == 0:
            continue
        yield spec, sector, characters, vectors


def spectra(model: 'Model', count: int = 5, sztot: Optional[int] = None,
            spin_flip: bool = False, cache: bool = True,
            only: Optional[set] = None) -> dict:
    '''The lowest levels of every sector. Args: model -- the model; count -- levels per sector; sztot -- total charge or ``None``; spin_flip -- resolve the parity; cache -- build the block or apply the operator; only -- the sector keys to solve, or ``None``. Returns: dict key -> ascending levels.'''
    require()
    basis, terms, orbits, spin = _setup(model, sztot, spin_flip)
    out = {}
    for spec, sector, characters, vectors in sector_pieces(model, basis, orbits, spin,
                                                           spin_flip, sztot, only, rows=True):
        # the row projection gives one copy of every level; the isotypic block the
        # caller used to get is the direct sum of little_dim identical copies, so
        # the levels are repeated to keep the returned list the same
        copies = spec.little_dim
        total = min(count, vectors.vectors() * copies)
        asked = min(-(-total // copies), vectors.vectors())
        # a degenerate level needs one vector per copy, and the copies are resolved
        # one cycle at a time, so the budget grows with the request
        budget = max(200, 40 * asked)
        values = np.asarray(_ext.lowest_eigenvalues_sector(
            basis, terms, sector, characters, vectors, cache, asked, budget, 1e-10, 0))
        out[spec.key] = np.repeat(values, copies)[:total]
    return out


def sectors(model: 'Model', sztot: Optional[int] = None, spin_flip: bool = False) -> dict:
    '''The whole decomposition, one sector at a time. Args: model -- the model; sztot -- total charge or ``None``; spin_flip -- resolve the parity. Returns: dict key -> ``(basis, block)``.'''
    require()
    basis, terms, orbits, spin = _setup(model, sztot, spin_flip)
    out = {}
    for spec, sector, characters, vectors in sector_pieces(model, basis, orbits, spin,
                                                           spin_flip, sztot):
        block = to_scipy(_ext.sector_block(basis, terms, sector, characters, vectors, 0))
        adapted = to_scipy(_ext.sector_basis(basis, sector, characters, vectors, 0))
        out[spec.key] = (adapted.tocsr(), block.tocsr())
    return out
