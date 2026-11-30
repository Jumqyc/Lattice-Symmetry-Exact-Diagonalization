'''
The bridge to the compiled kernel.

The group theory, the model description and the API stay in Python; the loops
over states, columns and group elements are in ``_ext``.  This module is the
only place that knows both sides: it turns a :class:`ed.Model` into the plain
arrays the kernel takes and turns the kernel's sparse results back into
``scipy`` matrices.

Nothing here decides physics.  The little groups, the characters and the spin
flip all come from the Python layer; the kernel is asked only for objects it can
build from the arrays it is given.
'''

from __future__ import annotations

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
    '''
    Raise if the kernel is missing, with the command that builds it.

    Raises:
        RuntimeError: if ``_ext`` cannot be imported.
    '''
    if _ext is None:
        raise RuntimeError(
            "the compiled kernel is not available: build it with "
            "'python cpp/build.py'")


# ── the model, as the kernel's arrays ─────────────────────────────────────────

def basis_of(model: 'Model', sztot: Optional[int]):
    '''
    The computational basis of a charge sector.

    Args:
        model: the model.
        sztot: total charge, or None for the whole space.
    Returns:
        The kernel's ``Basis``.
    '''
    require()
    return _ext.Basis(model.size_of_unit_cell, model.physical_dim,
                         list(model.local_charge), sztot)


def coupling_terms(model: 'Model') -> list:
    '''
    The Hamiltonian's terms, one ``CouplingTerm`` per (coupling, product).

    Args:
        model: the model.
    Returns:
        The terms in the kernel's representation.  A coupling that carries
        several products contributes several terms: concatenating them into one
        local table would mix them into a different operator.
    '''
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


def monomial_of(model: 'Model', action) -> '_ext.MonomialAction':
    '''
    A Hilbert action in the kernel's representation.

    Args:
        model: the model.
        action: a monomial action, :class:`hilbert_action.MonomialAction`.
    Returns:
        The site permutation, and the local permutation and phase of every
        site and local state.  A site without a local part gets the identity.
    '''
    require()
    sites, dim = model.size_of_unit_cell, model.physical_dim
    perm = np.tile(np.arange(dim), sites)
    phase = np.ones(sites * dim, dtype=complex)
    for site in range(sites):
        if action.local[site] is None:
            continue
        local_perm, local_phase = action.local[site]
        perm[site * dim:(site + 1) * dim] = local_perm
        phase[site * dim:(site + 1) * dim] = local_phase
    return _ext.MonomialAction(action.site.perm.astype(int).tolist(),
                                  perm.tolist(), phase.tolist())


def translations(model: 'Model') -> list:
    '''
    The translations, one kernel action each.

    Args:
        model: the model.
    Returns:
        A list of ``MonomialAction``, in the order of ``model.tr_group``.
    '''
    require()
    sites, dim = model.size_of_unit_cell, model.physical_dim
    identity = np.tile(np.arange(dim), sites).tolist()
    return [_ext.MonomialAction(model._translation_perm(t).perm.astype(int).tolist(),
                                   identity, [1.0 + 0.0j] * (sites * dim))
            for t in model.tr_group]


# ── sparse results, as scipy matrices ─────────────────────────────────────────

def to_scipy(matrix) -> sp.csr_matrix:
    '''
    A kernel CSR matrix as a scipy matrix.

    Args:
        matrix: ``_ext.SparseMatrix``.
    Returns:
        The same matrix, in CSR form.
    '''
    return sp.csr_matrix((matrix.data, matrix.indices, matrix.indptr),
                         shape=(matrix.rows, matrix.cols))






# ── the sector decomposition ──────────────────────────────────────────────────

def _identity_permutation(count: int) -> '_ext.PhasedPermutation':
    '''The identity as a phased permutation of *count* columns.'''
    return _ext.PhasedPermutation(list(range(count)), [1.0 + 0.0j] * count)


def _compose(first, second, count: int) -> '_ext.PhasedPermutation':
    '''
    The phased permutation ``first * second``.

    Args:
        first: the later operation.
        second: the earlier one.
        count: number of columns.
    Returns:
        ``(act, phase)`` with ``act[x] = first.act[second.act[x]]`` and the
        phases multiplied along the way.
    '''
    act = [int(first.act[int(second.act[x])]) for x in range(count)]
    phase = [second.phase[x] * first.phase[int(second.act[x])] for x in range(count)]
    return _ext.PhasedPermutation(act, phase)


def _projected(actions: list, coefficients: list, flip, parity, dim: int, count: int,
               threads: int):
    '''
    The adapted vectors of one sector, with the spin flip folded in when asked.

    Args:
        actions: the little-group actions on the orbit labels.
        coefficients: the projector's coefficients, one per action: the irrep's
            character for the isotypic projector, or the first row of its
            matrices for the projector onto one row (which halves the block of a
            two-dimensional irrep).
        flip: the spin flip acting on the labels, or None.
        parity: the eigenvalue of the spin flip, or None.
        dim: dimension of the irrep.
        count: number of orbits in the sector.
    Returns:
        The orthonormal adapted vectors, one entry per orbit.
    '''
    if parity is None:
        return _ext.projected_basis(actions, coefficients, dim, count, threads)
    # the spin flip commutes with the whole group, so the resolution is the product
    # irrep of G_k x Z_2: the elements are (r, 0) and (r, 1), and the coefficients
    # are c(r) and s c(r)
    both = list(actions) + [_compose(action, flip, count) for action in actions]
    both_coefficients = list(coefficients) + [value * parity for value in coefficients]
    return _ext.projected_basis(both, both_coefficients, dim, count, threads)


def _setup(model: 'Model', sztot: Optional[int], spin_flip: bool) -> tuple:
    '''
    The objects every sector of one call shares: basis, terms, orbits, spin flip.

    Args:
        model: the model.
        sztot: total charge, or None for the whole space.
        spin_flip: whether the spin flip is resolved.
    Returns:
        ``(basis, terms, orbits, spin)``: the computational basis, the terms of
        the Hamiltonian, the translation orbit labels of the whole basis, and the
        spin flip as a kernel action (None when it is not resolved).
    '''
    basis = basis_of(model, sztot)
    terms = coupling_terms(model)
    orbits = _ext.sector_map(basis, translations(model))
    spin = monomial_of(model, model._spin_flip_action()) if spin_flip else None
    return basis, terms, orbits, spin


def _momentum_setup(model: 'Model', basis, orbits, spec, spin) -> tuple:
    '''
    What one momentum needs, computed once for all of its irreps.

    Args:
        model: the model.
        basis: the computational basis.
        orbits: the orbit labels of the whole basis.
        spec: a sector of that momentum, for its character.
        spin: the spin flip as a kernel action, or None.
    Returns:
        ``(sector, characters, actions, flip)``: the orbit labels restricted to
        the momentum, its character at every translation, the little group acting
        on the labels, and the spin flip acting on them.
    '''
    characters = [complex(value) for value in spec.translation_characters]
    sector = _ext.sector_subset(orbits, characters)
    little, _ = model.little_group(spec.key[0])
    if sector.orbits == 0:
        return sector, characters, [], None
    if len(little) == 1:
        actions = [_identity_permutation(sector.orbits)]
    else:
        actions = [_ext.action_on_orbits(
            basis, sector, monomial_of(model, model._action_for(int(element))),
            characters) for element in little.embedding]
    flip = None
    if spin is not None:
        flip = _ext.action_on_orbits(basis, sector, spin, characters)
    return sector, characters, actions, flip


def sector_pieces(model: 'Model', basis, orbits, spin, spin_flip: bool,
                  sztot: Optional[int] = None, only: Optional[set] = None,
                  rows: bool = False):
    '''
    One sector at a time, from the sector and its translation character.

    Args:
        model: the model.
        basis: the computational basis.
        orbits: the orbit labels of the whole basis, from ``sector_map``.
        spin: the spin flip as a kernel action, or None.
        spin_flip: whether the spin flip is resolved.
        sztot: total charge, or None for the whole space.
        only: the sector keys to build, or None for every sector.
        rows: project onto the first row of a two-dimensional irrep instead of
            onto its whole isotypic component; the one-dimensional irreps are
            unaffected, and the blocks of the two-dimensional ones halve.
    Yields:
        ``(spec, sector, characters, vectors)``: the sector together with its
        translation character, the orbit labels it lives on and its adapted
        vectors.
    '''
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
    '''
    The lowest levels of every sector.

    Each sector's block is either written down once and diagonalized, or never
    written down and applied to vectors step by step.  The first is what a lattice
    that fits should do -- the term applications are paid once, and the block is
    small -- and the second is what a lattice that does not fit has to do, at the
    price of |G_k| times the term applications per step of the recurrence.  The
    adapted vectors are the row projection of a two-dimensional little-group
    irrep, so the internal block is half the isotypic one; the levels are repeated
    to the isotypic multiplicity before they are returned.

    Args:
        model: the model.
        count: how many levels per sector.
        sztot: total charge, or None for the whole space.
        spin_flip: if True, resolve the spin-flip parity as well.
        cache: build the sector's block once, or apply the same operator
            matrix-free; the levels are those of the same operator either way.
        only: the sector keys to solve, or None for every sector.
    Returns:
        A dict keyed by ``(k, alpha, s)`` of the eigenvalues, ascending.
    '''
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
    '''
    The whole decomposition, one sector at a time.

    The same walk as :func:`spectra`, except that the adapted vectors are kept
    beside their block and the block is not diagonalized.

    Args:
        model: the model.
        sztot: total charge, or None for the whole space.
        spin_flip: if True, resolve the parity of the spin flip as well.
    Returns:
        A dict keyed by ``(k, alpha, s)`` of ``(basis, block)``, both CSR: the
        adapted vectors as columns in the computational basis, and the Hamiltonian
        between them.
    '''
    require()
    basis, terms, orbits, spin = _setup(model, sztot, spin_flip)
    out = {}
    for spec, sector, characters, vectors in sector_pieces(model, basis, orbits, spin,
                                                           spin_flip, sztot):
        block = to_scipy(_ext.sector_block(basis, terms, sector, characters, vectors, 0))
        adapted = to_scipy(_ext.sector_basis(basis, sector, characters, vectors, 0))
        out[spec.key] = (adapted.tocsr(), block.tocsr())
    return out
