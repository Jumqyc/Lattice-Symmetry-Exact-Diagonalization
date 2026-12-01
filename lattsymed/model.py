'''Exact diagonalisation: the lattice model, its Hamiltonian and the sector decomposition. This is the consumer side of the symmetry machinery. It owns the site table, the couplings and the Hamiltonian, and it drives the three symmetry layers: * ``representation`` gives the characters of the little group; * ``lattice_action`` and ``spacegroup`` map an operation onto a site permutation and onto the momentum labels; * the monomial actions below map it onto a phased permutation of the computational basis. The decomposition itself is the kernel's: ``build_sectors`` hands the model to ``kernel`` and gets sparse blocks back. Nothing here loops over states or over the columns of a sector, and nothing here builds an operator on the full Hilbert space.'''

from __future__ import annotations

from collections import Counter
from itertools import product
from typing import Callable, Iterator, NamedTuple, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from . import _kernel as kernel

from .lattice_action import AffineAction, Lattice, site_map
from .spacegroup import SpaceGroup
from .representation import PointGroup, Subgroup, trivial_group
from .geometry import twod as _twod
from .group import FiniteGroup, direct_product


# ── the action's values ─────────────────────────────────────────────────────
# An operation may only map one basis state onto one basis state times a phase,
# U(g)|σ> = φ(σ)|σ'>.  That monomial property keeps every projection in the
# computational basis cheap; a local action that mixes orbitals cannot be
# represented here, and a genuine rotation of two orbitals has to be written in
# a monomial basis -- in two dimensions the circular harmonics (x ± iy)^m
# always allow it.
#
# The action itself (which element maps to which permutation and local phase) is
# the model's: ``on_sites``, ``on_locals`` and ``on_labels``.  These are the
# values those hooks return and the construction helpers that build them.

# A site permutation is the preimage array: ``site[i]`` is the site mapped onto
# site ``i``.  The operator product ``U_a U_b`` (``b`` acts first) is
# ``compose_site(a, b) = b[a]``.  These are arrays and functions, not a record:
# the value is a plain array, and the construction checks that it is a
# permutation.

def compose_site(later: NDArray[np.int64], earlier: NDArray[np.int64]) -> NDArray[np.int64]:
    '''The site permutation of the operator product ``U_later U_earlier``. Args: later: the operation acting second. earlier: the operation acting first. Returns: ``earlier[later]``, the preimage array of the product.'''
    return earlier[later]


def action_on_state(site: NDArray[np.int64],
                    local: list[tuple[np.ndarray, np.ndarray] | None],
                    state: tuple[int, ...]) -> tuple[tuple[int, ...], complex]:
    '''``U|state> = phase |state'>`` for the monomial action ``(site, local)``.'''
    new = [0] * len(state)
    phase = 1.0 + 0.0j
    for i in range(len(state)):
        source = site[i]
        value = state[source]
        action = local[source]
        if action is None:
            new[i] = value
        else:
            new[i] = int(action[0][value])
            phase *= action[1][value]
    return tuple(new), phase


def from_lattice_action(action, lattice) -> NDArray[np.int64]:
    '''Turn a geometric operation into its action on the computational basis. The geometric action moves the sites; on the basis states it acts as a site permutation, ``U(g)|σ_1 … σ_L> = |σ_{g^{-1}(1)} … σ_{g^{-1}(L)}>``, which is the preimage array. Any local orbital action is monomial (the interface of this module), so it contributes a phase rather than a superposition; that phase is carried by the momentum basis, not here. Args: action: a geometric action (``lattice_action.AffineAction``). lattice: the lattice the operation acts on. Returns: The site permutation of the operation. Raises: ValueError: if the operation does not permute the sites.'''
    return np.argsort(site_map(action, lattice))


def extract_monomial(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    '''Read a monomial unitary as a local permutation plus a phase per index. ``matrix`` is the local action of one group element on the local basis. It must be a *monomial* unitary -- exactly one non-zero entry per column -- because that is what makes it act on a basis state as U(g)|σ> = Π_i φ(σ_i) |σ'>, σ'_i = π(σ_i). Args: matrix: ``(d, d)`` unitary acting on the local space. Returns: (perm, phase) with ``perm[i]`` the new local index of basis vector ``i`` and ``phase[i]`` the coefficient. Raises: ValueError: if the matrix is not unitary, or not monomial. A mixing local action would map one basis state onto an exponential superposition, which the computational-basis construction cannot afford; re-expressing the orbitals in a monomial basis (the circular harmonics ``(x ± iy)^m`` for two dimensions) fixes it.'''
    m = np.asarray(matrix, dtype=complex)
    if m.shape[0] != m.shape[1]:
        raise ValueError(f"The local action must be square, got {m.shape}.")
    if not np.allclose(m @ m.conj().T, np.eye(m.shape[0]), atol=1e-8):
        raise ValueError("The local action must be unitary.")
    perm = np.empty(m.shape[0], dtype=int)
    phase = np.empty(m.shape[0], dtype=complex)
    for i in range(m.shape[1]):
        column = m[:, i]
        nz = np.flatnonzero(np.abs(column) > 1e-8)
        if len(nz) != 1:
            raise ValueError(
                f"The local action is not monomial: column {i} has {len(nz)} non-zero "
                "entries.  Re-express the orbitals in a monomial basis -- in two dimensions the circular harmonics (x ± iy)^m always allow it.")
        perm[i] = nz[0]
        phase[i] = column[nz[0]]
    return perm, phase


def circle_doublet(m: int = 1):
    '''Local action of a pair of circular harmonics ``(x ± iy)^m``. A rotation by θ multiplies them by ``exp(∓imθ)`` and a reflection maps one onto the other, so both are monomial: the pair never mixes. The signs of the rotation branch are the ones paired with the reflection matrix below: with the opposite signs the two branches compose to a projective, not a linear, representation of the point group. Args: m: the weight of the doublet; 1 for a p pair, 2 for a d pair. Returns: A function ``rotation -> (2, 2) complex matrix``.'''
    def local_action(rotation: np.ndarray) -> np.ndarray:
        rot = np.asarray(rotation, dtype=float)
        if np.linalg.det(rot) > 0:
            theta = np.arctan2(rot[1, 0], rot[0, 0])
            return np.diag([np.exp(-1j * m * theta), np.exp(1j * m * theta)])
        phi = np.arctan2(rot[1, 0], rot[0, 0]) / 2.0
        return np.array([[0.0, np.exp(-2j * m * phi)],
                         [np.exp(2j * m * phi), 0.0]], dtype=complex)
    return local_action


# key of a sector: (momentum label, little-group irrep, spin-flip parity)
SectorKey = tuple[tuple[int, ...], str, Optional[int]]


class SectorSpec(NamedTuple):
    '''One sector of the lattice group and the character it carries. A sector is a pair ``(k, alpha)`` -- a momentum carried by the translations and an irreducible representation of its little group -- together with the character on the elements of ``G_latt = G_tr x G_pt`` that pair induces: chi_{k,alpha}(t, r) = sum_{gamma in G_pt / G_k} chi_k(gamma t) chi~_alpha(gamma r gamma^-1) The character on the lattice group is the sector's identity: its projector is the sum over the group's elements. The two factors are kept beside it because the projection evaluates that sum in the Mackey factorization -- the momentum first, then the little group -- which is the same projector, split for cost. Attributes: key: ``(k, alpha, s)``, the momentum label, the little-group irrep and the spin-flip parity (None when the spin flip is not resolved). irrep_dim: dimension of the induced representation, ``|G_pt / G_k| * little_dim``. little_dim: dimension ``d_alpha`` of the little-group irrep, the dimension the isotypic projector uses. characters: the character on every element of the lattice group, indexed by ``translation * |G_pt| + rotation``. When the spin-flip parity is resolved the group is ``G_latt x Z_2``: the array is doubled, the first ``|G_latt|`` entries are the parity ``+1`` block and the second half the parity ``-1`` block. translation_characters: the character of the momentum at every translation. little_characters: the character of the little group's irrep; for a non-symmorphic group it is the projective character of the cocycle. little_row: the first row of the little group's irrep matrices, one entry per little-group element; it is what the projection onto one row of a two-dimensional irrep uses in place of the character. A projective irrep has no row yet, so it is the character there.'''
    key: SectorKey
    irrep_dim: int
    little_dim: int
    characters: NDArray[np.complex128]
    translation_characters: NDArray[np.complex128]
    little_characters: NDArray[np.complex128]
    little_row: NDArray[np.complex128]

class Sector(NamedTuple):
    '''One irreducible sector of the Hamiltonian. Attributes: key: ``(k, alpha, s)``, the momentum label, the little-group irrep and the spin-flip parity (None when spin flip is not resolved). basis: ``(dim_H, dim_sector)`` sparse matrix whose orthonormal columns are the adapted basis vectors, in the computational basis. hamiltonian: ``(dim_sector, dim_sector)`` sparse Hamiltonian block in that basis.'''
    key: SectorKey
    basis: csr_matrix
    hamiltonian: csr_matrix

    @property
    def dim(self) -> int:
        '''Dimension of the block: its number of adapted basis vectors.'''
        return int(self.basis.shape[1])


class Model:
    '''A lattice model: sites, coupling seeds and the symmetry that resolves them. The model owns the lattice geometry, the point group and the local action of a rotation on every species' orbitals. ``add_coupling`` adds a coupling seed and its orbit under the declared lattice group, so the Hamiltonian commutes with that group by construction; the constructor checks that the monomial actions realize the group -- the site permutation and the local monomial at every site -- and the couplings have to give a Hermitian operator, which the decomposition checks before it runs. ``build_sectors`` and ``spectra`` return the symmetry-resolved blocks and their levels. The decomposition reads the action of the group through three hooks, ``on_sites``, ``on_locals`` and ``on_labels``; a model whose realization is not the monomial one overrides them instead of the machinery. The lattice group itself is the ``space_group`` record: the section of the point group over the translations, its cocycle, the little groups and the label action. The action on the computational basis is not stored: the three hooks compute it from the group elements, the section and the local mixing, and everything else reads it through them.'''
    def __init__(self,
                 phys_dim: int,
                 supercell_info: list[tuple[np.ndarray, int]],
                 cell_info: dict[tuple[str, int], np.ndarray],
                 point_group: Optional[Union[PointGroup, Sequence[np.ndarray]]] = None,
                 orbital_mixing: Optional[dict[str, Callable[[np.ndarray], np.ndarray]]] = None,
                 local_charge: Optional[tuple[int, ...]] = None
                 ):
        '''Initialize a lattice model. Args: phys_dim: dimension of the local Hilbert space of one site. supercell_info: one ``(vector, multiplicity)`` pair per direction; the supercell vector is ``vector * multiplicity``. cell_info: position of every site inside the cell, keyed by ``(species, label)``. A symmetry operation may exchange sites of the same species -- the two sublattices of a honeycomb have to share their species for the sixfold rotation to be a symmetry -- but never sites of different species. The label is only there to make the key unique. point_group: the point group of the lattice; a trivial group when None. A group is a :class:`PointGroup`, or a list of its elements: 2x2 rotation matrices, or affine actions (a rotation plus a fractional translation) for a non-symmorphic group; the translation is in Cartesian coordinates and is reduced to the unit cell. An affine list gives one representative per coset of the translations -- the quotient is the point group, and the fractional translations are its section. A little group with a nontrivial projective cocycle is projected with the projective characters of its central extension. orbital_mixing: per species, the local action of a rotation on that species' orbitals, as a function ``rotation -> (d, d) unitary``. The matrix has to be monomial -- one non-zero per column -- so that an operation still maps one basis state onto one basis state; in two dimensions the circular harmonics ``(x ± iy)^m`` (see ``circle_doublet``) always are. None means every orbital is a scalar and the operation only permutes sites. local_charge: charge of every local basis state, used to select the sector ``sum(charge) == sztot``; defaults to ``0, 1, ..., d-1``, which is the spin or particle number when the local space is a spin degeneracy. Raises: ValueError: if the lattice is not two-dimensional, if the point group is not closed or does not contain the identity, if its action on the sites and orbitals is not a representation, or if an operation is not a symmetry of this finite lattice.'''
        self.physical_dim = phys_dim
        self.local_charge: tuple[int, ...] = (tuple(range(phys_dim)) if local_charge is None
                                              else tuple(int(c) for c in local_charge))
        if len(self.local_charge) != phys_dim:
            raise ValueError(f"local_charge must have one entry per local state ({phys_dim}).")
        self.lattice = Lattice(supercell_info, cell_info)
        self.spatial_dim = self.lattice.spatial_dim
        if self.spatial_dim != 2:
            raise ValueError(
                f"This model supports two-dimensional lattices; got {self.spatial_dim} "
                "lattice directions.  The point-group tables live in lattsymed.geometry.twod.")
        self.point_group, translations = self._as_point_group(point_group)
        operations = list(self.point_group)
        self._operations = operations
        # the section is reduced modulo the unit-cell lattice: a space-group
        # element is a coset of the translations
        if translations is None:
            section = np.zeros((len(operations), self.spatial_dim))
        else:
            if translations.shape != (len(operations), self.spatial_dim):
                raise ValueError(f"the affine elements give {translations.shape[0]} translations for {len(operations)} operations")
            fraction = translations @ np.linalg.inv(self.lattice.cell_vectors)
            section = (fraction - np.floor(fraction + 1e-9)) \
                @ self.lattice.cell_vectors
        self.space_group = SpaceGroup(self.point_group, self.lattice.translations,
                                     section)

        # ── translation group and its elementary site permutations ──────
        self.tr_group = self.lattice.translations
        self._elem_tr_perms: list[NDArray[np.int64]] = [
            np.argsort(np.array([
                self.lattice.site_index(pos + self.lattice.cell_vectors[i], s)
                for pos, s, _ in self.lattice.unit_cell_idx]))
            for i in range(self.spatial_dim)]

        # ── the group action is the three hooks ────────────────────────
        #: the species of every site, used to pick the local action
        self.species = [s for _, s, _ in self.lattice.unit_cell_idx]
        #: the local action of a rotation, per species: how the orbitals mix
        self.orbital_mixing = orbital_mixing or {}
        unknown = set(self.orbital_mixing) - set(self.species)
        if unknown:
            raise ValueError(f"orbital_mixing names species that do not occur: {sorted(unknown)}.")
        self._check_actions(
            self.point_group.group,
            [(self.on_sites(element),
              [self.on_locals(element, site)
               for site in range(self.lattice.size_of_unit_cell)])
             for element in range(self.point_group.group.order)],
            what="the point-group action", site_shift=self._section_shift)
        #: the point group extended by the spin flip, built on first use
        self._extended: Optional[tuple[FiniteGroup, list, NDArray[np.int64]]] = None
        self.couplings: list[Coupling] = []

    # ── geometry facade: the data lives on self.lattice ─────────────────
    # these are delegations, not copies, so there is one source of truth

    @property
    def size_of_unit_cell(self) -> int:
        '''Number of sites in the supercell.'''
        return self.lattice.size_of_unit_cell

    @property
    def Nvec(self) -> NDArray[np.int64]:
        '''Multiplicities of the unit cell vectors.'''
        return self.lattice.Nvec

    @property
    def supercell_vectors(self) -> NDArray[np.float64]:
        '''Rows are the supercell vectors.'''
        return self.lattice.supercell_vectors

    @property
    def bz_cellvectors(self) -> NDArray[np.float64]:
        '''Rows are the reciprocal vectors of the supercell.'''
        return self.lattice.bz_cellvectors



    # ── group action ───────────────────────────────────────────────────────

    def on_sites(self, element: int) -> NDArray[np.int64]:
        '''The site permutation of one group element. This is one of the three hooks the decomposition reads; a model with a different realization of the group overrides it (and ``on_locals``, and ``on_labels`` when the labels move differently). Args: element: an element of the point group. Returns: The permutation of the sites.'''
        return from_lattice_action(
            AffineAction(np.asarray(self._operations[element], dtype=float),
                         self.space_group.section[element]), self.lattice)

    def on_locals(self, element: int, site: int) -> tuple[np.ndarray, np.ndarray] | None:
        '''The local monomial of one group element at one site. Args: element: an element of the point group. site: a site index. Returns: ``(permutation, phase)`` acting on the local state of source site *site*, or ``None`` when the element does not act on it.'''
        mixing = self.orbital_mixing.get(self.species[site])
        if mixing is None:
            return None
        return self._canonical_local(
            extract_monomial(mixing(self._operations[element])))

    def on_labels(self, element: int) -> NDArray[np.int64]:
        '''The integer matrix that moves a momentum label under one group element. Args: element: an element of the point group. Returns: The matrix ``M``; a label ``k`` moves to ``M^T k`` modulo the supercell.'''
        return self.space_group.on_labels(element)

    @staticmethod
    def _as_point_group(point_group) -> tuple[PointGroup, Optional[NDArray[np.float64]]]:
        '''Normalise the point-group argument to its quotient group. A list of affine elements is a space group: two elements that differ by a supercell translation are the same element of the quotient, which is the point group, and the list has to give one representative per coset. The fractional translations are returned beside the quotient; a symmorphic group has none. Args: point_group: a :class:`PointGroup`, or a list of operations -- 2x2 rotation matrices, or affine actions with a fractional translation. Returns: ``(group, translations)``: the quotient group, and for an affine list the translation of every element in the group's element order (or ``None``). Raises: TypeError: if the list mixes the two forms, or the argument is neither form. ValueError: if the operations do not form a group, if a rotation is repeated, or if an operation is not a 2x2 matrix.'''
        if point_group is None:
            return trivial_group(), None
        if isinstance(point_group, (list, tuple)):
            elements = list(point_group)
            if any(isinstance(op, AffineAction) for op in elements):
                if not all(isinstance(op, AffineAction) for op in elements):
                    raise TypeError("a space group is given as affine elements or as rotations, not as a mixture of the two")
                rotations = [np.asarray(op.rotation, dtype=float) for op in elements]
                translations = np.array([np.asarray(op.translation, dtype=float)
                                         for op in elements], dtype=float)
                return _twod.group_of(rotations), translations
            point_group = _twod.group_of(elements)
        if not isinstance(point_group, PointGroup):
            raise TypeError(
                "point_group must be a PointGroup, or a list of two-dimensional rotations or affine elements.")
        operations = list(point_group)
        if not operations:
            raise ValueError("the point group must contain at least the identity.")
        for op in operations:
            try:
                shape = np.asarray(op, dtype=float).shape
            except (TypeError, ValueError):
                shape = None
            if shape != (2, 2):
                raise ValueError("every point-group operation must be a 2x2 matrix.")
        return point_group, None

    def _identity_local(self, local) -> bool:
        '''Whether a local action is the identity; ``None`` means the identity.'''
        return local is None or (
            np.array_equal(local[0], np.arange(self.physical_dim))
            and np.allclose(local[1], 1.0, atol=1e-10))

    def _canonical_local(self, local):
        '''The local action with the identity written as ``None``.'''
        return None if self._identity_local(local) else local

    def _compose_local(self, first, second):
        '''The local action of ``L_first L_second``, or None for the identity.'''
        if first is None and second is None:
            return None
        dim = self.physical_dim
        perm_first = np.arange(dim) if first is None else np.asarray(first[0], dtype=int)
        phase_first = np.ones(dim) if first is None else np.asarray(first[1], dtype=complex)
        perm_second = np.arange(dim) if second is None else np.asarray(second[0], dtype=int)
        phase_second = np.ones(dim) if second is None else np.asarray(second[1], dtype=complex)
        perm = np.empty(dim, dtype=int)
        phase = np.empty(dim, dtype=complex)
        for source in range(dim):
            middle = int(perm_second[source])
            perm[source] = perm_first[middle]
            phase[source] = phase_first[middle] * phase_second[source]
        return self._canonical_local((perm, phase))

    def _section_shift(self, first: int, second: int, target: int
                       ) -> Optional[NDArray[np.int64]]:
        '''The lattice translation that closes the affine product of two elements. The product of two affine elements has the rotation of the product element and a translation that differs from the product element's by a lattice translation; on the torus that translation is the site permutation returned here. It is ``None`` for a symmorphic group. Args: first: the element acting second. second: the element acting first. target: the element the group table gives for the product. Returns: The site permutation of the cocycle, or ``None``.'''
        if not np.any(self.space_group.section):
            return None
        return self._translation_perm(self.space_group.cocycle(first, second))

    def _check_actions(self, group: FiniteGroup, actions: list,
                       what: str = 'the group action',
                       site_shift=None) -> None:
        '''Check that monomial actions are a representation of *group*. The site permutation and the local monomial at every site have to compose the way the group table does, ``U(first) U(second) = U(first * second)`` for every ordered pair. The check is exact -- permutations are compared as arrays and local matrices entry by entry -- and it is the one place a realization of a group is checked, so the point group, the spin flip and any later internal symmetry go through it. Args: group: the group whose table the actions have to realize. actions: one monomial action per element, in element order. what: what is being checked, for the error message. Raises: ValueError: if a product of two actions is not the action of the product of their elements.'''
        if len(actions) != group.order:
            raise ValueError(f"one action per element is required: {len(actions)} actions for a group of order {group.order}")
        for first in range(group.order):
            for second in range(group.order):
                target = group.multiply(first, second)
                expected = actions[target][0]
                if site_shift is not None:
                    shift = site_shift(first, second, target)
                    if shift is not None:
                        expected = compose_site(shift, expected)
                if not np.array_equal(
                        compose_site(actions[first][0], actions[second][0]), expected):
                    raise ValueError(
                        f"{what} is not a representation: the site permutation of U[{first}] U[{second}] is not U[{target}]")
                # the local action of U_first U_second at source site s is the
                # first element's local action at the site the second carries s
                # to, followed by the second element's at s
                source = np.argsort(actions[second][0])
                for site in range(len(actions[0][1])):
                    left = self._compose_local(
                        actions[first][1][int(source[site])], actions[second][1][site])
                    right = actions[target][1][site]
                    if left is None and right is None:
                        continue
                    if left is None or right is None or not (
                            np.array_equal(left[0], right[0])
                            and np.allclose(left[1], right[1], atol=1e-10)):
                        raise ValueError(
                            f"{what} is not a representation at site {site}: U[{first}] U[{second}] and U[{target}] differ")

    # ── Hamiltonian construction ────────────────────────────────────────────

    @staticmethod
    def _canonical_term(sites, term):
        '''A term with its sites ascending and its operators in the same order.'''
        order = sorted(range(len(sites)), key=lambda index: int(sites[index]))
        return (tuple(int(sites[index]) for index in order),
                tuple(np.asarray(term[index], dtype=complex) for index in order))

    def _term_key(self, canonical) -> tuple:
        '''A hashable key of a canonical term, independent of its site order. Two terms on the same site set are the same operator only when their tensor products agree; comparing the site-labelled matrices is not enough, because a group element can exchange the sites and the operators with them. The tensor product is compared through its factorization: the local operators of a tensor product are fixed up to one scalar per site whose product is one, so each local operator is divided by its first non-zero entry and the product of those entries is kept. This is exact and stays cheap for any number of sites.'''
        sites, term = canonical
        parts = []
        scale = 1.0 + 0.0j
        for op in term:
            operator = np.asarray(op, dtype=complex)
            nonzero = np.flatnonzero(operator.ravel())
            if nonzero.size == 0:
                return (sites, 'zero')
            first = operator.ravel()[nonzero[0]]
            scale *= first
            normal = operator / first
            parts.append(((np.round(normal.real, 12) + 0.0).tobytes(),
                          (np.round(normal.imag, 12) + 0.0).tobytes()))
        return (sites, tuple(parts),
                np.round(scale.real, 12) + 0.0, np.round(scale.imag, 12) + 0.0)

    def _transform_term(self, action, sites, term):
        '''The image of one term under one symmetry action. With ``U = P L`` (site permutation followed by the local monomial), the operator on source site ``s`` moves to ``g(s)`` and is conjugated by the local matrix at ``s``: U O_s U^dagger = L_s O_s L_s^dagger on site g(s). Args: action: the monomial action of the group element. sites: the sites of the term. term: one operator per site. Returns: The canonical image term.'''
        image = np.argsort(action[0])
        moved_sites = [int(image[int(site)]) for site in sites]
        dim = self.physical_dim
        moved = []
        for site, operator in zip(sites, term):
            local = action[1][int(site)]
            if local is None:
                matrix = np.eye(dim, dtype=complex)
            else:
                perm, phase = local
                matrix = np.zeros((dim, dim), dtype=complex)
                for source in range(dim):
                    matrix[int(perm[source]), source] = phase[source]
            moved.append(matrix @ np.asarray(operator, dtype=complex) @ matrix.conj().T)
        return self._canonical_term(moved_sites, moved)

    def _coupling_orbit(self, coupling: Coupling) -> list:
        '''Every distinct term image of *coupling* under the lattice group. Args: coupling: the seed coupling. Returns: A list of canonical terms, with duplicates removed.'''
        sites = self.lattice.size_of_unit_cell
        actions = [(self.on_sites(element),
                    [self.on_locals(element, site) for site in range(sites)])
                   for element in range(len(self._operations))]
        images = {}
        for t in self.tr_group:
            translation = self._translation_perm(t)
            for site_perm, local in actions:
                combined = (compose_site(translation, site_perm), local)
                for term in coupling.terms:
                    canonical = self._transform_term(combined, coupling.sites, term)
                    images[self._term_key(canonical)] = canonical
        return list(images.values())

    def add_coupling(self, coupling: Coupling):
        '''Add a coupling seed and its images under the declared lattice group. A ``Coupling`` is a seed: its orbit under every translation and every distinct point-group action is added, with the local operators conjugated by the monomial local action. The coefficient of the seed is copied unchanged to every image, so a coupling constant is a constant on the whole orbit; add one seed per orbit, not one per image. Args: coupling: the seed coupling. Raises: ValueError: if the local dimension differs from the model's, if the sites are empty, repeated, or outside the supercell.'''
        if coupling.phys_dim != self.physical_dim:
            raise ValueError(
                f"the coupling acts on a local space of dimension {coupling.phys_dim}, the model on one of dimension {self.physical_dim}")
        sites = tuple(coupling.sites)
        if not sites:
            raise ValueError("a coupling must act on at least one site.")
        if len(set(sites)) != len(sites):
            raise ValueError("a coupling must name every site at most once.")
        if min(sites) < 0 or max(sites) >= self.lattice.size_of_unit_cell:
            raise ValueError(
                f"Coupling sites {sites} are out of bounds for unit cell size {self.lattice.size_of_unit_cell}.")
        for image_sites, image_term in self._coupling_orbit(coupling):
            for index, existing in enumerate(self.couplings):
                if existing.sites == image_sites:
                    self.couplings[index] = existing + Coupling(
                        self.physical_dim, image_sites, image_term)
                    break
            else:
                self.couplings.append(
                    Coupling(self.physical_dim, image_sites, image_term))



    # ── Hamiltonian construction ────────────────────────────────────────────

    def _translation_perm(self, t: tuple[int, ...]) -> NDArray[np.int64]:
        '''Site permutation of the translation *t*.'''
        perm = np.arange(self.lattice.size_of_unit_cell)
        for i, ti in enumerate(t):
            for _ in range(ti):
                perm = compose_site(perm, self._elem_tr_perms[i])
        return perm

    # ── the projection ─────────────────────────────────────────────────────
    # A sector is one irrep of the lattice group, and its projector is one sum
    # over the group's elements.  The decomposition evaluates that sum in the
    # Mackey factorization -- the momentum factor on the translations first, the
    # little-group factor second -- which is the same projector, split for cost.
    # The two factors are a schedule, not two concepts: everything below is one
    # projection of one irrep.

    def little_group(self, k: tuple[int, ...]) -> tuple[Subgroup, list[int]]:
        '''The little group of *k* and one representative per right coset. Args: k: a momentum label. Returns: ``(G_k, coset_reps)``, from the space group.'''
        return self.space_group.little_group(k, self.on_labels)

    def _spin_flip_action(self):
        '''The spin flip on the computational basis: ``σ_i -> d-1-σ_i`` on every site. It is a local action only -- the sites do not move -- so it is the same monomial action for every species. Returns: The monomial action of the spin flip.'''
        flip = (np.array([self.physical_dim - 1 - i
                          for i in range(self.physical_dim)]),
                np.ones(self.physical_dim, dtype=complex))
        sites = self.lattice.size_of_unit_cell
        return np.arange(sites), [flip] * sites

    def build_sectors(self, sztot: Optional[int] = None,
                      spin_flip: bool = False
                      ) -> dict[SectorKey, Sector]:
        '''Full symmetry-resolved decomposition of the Hamiltonian. The Hamiltonian is built from coupling seeds, so it commutes with the declared lattice group by construction (the constructor checks that the group action is a representation). For every momentum k the little group G_k acts on the momentum-adapted basis by phased permutations; projecting onto its irreps α and (optionally) onto the spin-flip parity s gives orthonormal bases of the sectors ``(k, α[, s])`` and the Hamiltonian blocks in those bases. The work is done by the kernel through :mod:`kernel`. Args: sztot: If given, work in the sector ``sum(state) == sztot``. spin_flip: If True, also resolve the spin-flip parity ``F: σ_i → d-1-σ_i``. Returns: A dict keyed by ``(k, alpha, s)`` — ``alpha`` is the little-group irrep and ``s`` is None when *spin_flip* is False — of :class:`Sector` objects holding the basis and the block Hamiltonian, both sparse. Raises: ValueError: if the Hamiltonian is not Hermitian, if *spin_flip* is asked for a charge sector that the spin flip does not map onto itself, or if the spin flip does not commute with the Hamiltonian or with the lattice group.'''
        self._check_hermitian()
        self._check_spin_flip(sztot, spin_flip)
        return {key: Sector(key=key, basis=basis, hamiltonian=block)
                for key, (basis, block)
                in kernel.sectors(self, sztot, spin_flip).items()}

    def spectra(self, sztot: Optional[int] = None, count: int = 5,
                spin_flip: bool = False, cache: bool = True
                ) -> dict[SectorKey, NDArray[np.float64]]:
        '''Lowest levels of every sector. Args: sztot: If given, work in the sector ``sum(state) == sztot``. count: how many values per sector. The recurrence resolves one copy of a degenerate level per cycle, so a level that appears several times in the sector contributes fewer copies than its multiplicity and the list may include higher levels to fill ``count``; for the lowest level alone this is exact. spin_flip: If True, also resolve the spin-flip parity. cache: materialize each sector's operator as a sparse block once and diagonalize it, or keep it matrix-free and apply the same operator step by step. The flag chooses memory against time, not the operator or the result: both paths return the same levels. Returns: A dict keyed by ``(k, alpha, s)`` of the eigenvalues, ascending. Raises: ValueError: if the Hamiltonian is not Hermitian, if the spin flip is asked for a charge sector it does not preserve, or if it does not commute with the Hamiltonian and the lattice group.'''
        self._check_hermitian()
        self._check_spin_flip(sztot, spin_flip)
        # the blocks at the momenta of one star are unitarily equivalent, so only
        # the star's representative is solved and its levels are copied; the copy
        # needs the correspondence of the little groups' irreps, which is not the
        # identity of their labels (B1 at one momentum can be B2 at another).  A
        # non-symmorphic group has projective little groups, whose characters pick
        # up a phase under the conjugation; those models solve every momentum.
        if np.any(self.space_group.section):
            return kernel.spectra(self, count=count, sztot=sztot,
                                  spin_flip=spin_flip, cache=cache)
        representatives = self.star_representatives()
        representatives_keys = {spec.key for spec in self.sector_specs(sztot, spin_flip)
                                if tuple(spec.key[0]) == representatives[tuple(spec.key[0])]}
        computed = kernel.spectra(self, count=count, sztot=sztot, spin_flip=spin_flip,
                                  cache=cache, only=representatives_keys)
        levels: dict[SectorKey, NDArray[np.float64]] = {}
        for key, values in computed.items():
            k = tuple(key[0])
            levels[key] = values
            for image in self.space_group.star(k, self.on_labels):
                image = tuple(image)
                if image == k:
                    continue
                irrep = self._irrep_in_star(k, image, key[1])
                levels[(image, irrep, key[2])] = values
        return levels

    def star_representatives(self) -> dict[tuple[int, ...], tuple[int, ...]]:
        '''One representative of every momentum star, for every momentum. Returns: A dict from a momentum label to the smallest label of its star.'''
        return {tuple(k): tuple(min(self.space_group.star(k, self.on_labels)))
                for k in self.tr_group.all_momenta()}

    def _irrep_in_star(self, representative: tuple[int, ...], k: tuple[int, ...],
                       irrep: str) -> str:
        '''The label at *k* of the irrep that *irrep* induces at the star's representative. The little groups at *k* and at its representative are conjugate subgroups, and their irreps correspond by conjugating the character. The labels of a dihedral group depend on the orientation, so the correspondence is read off the numeric tables instead of assumed: B1 at one momentum can be B2 at another. Args: representative: the star's representative momentum label. k: a momentum label in the star of *representative*. irrep: a label of an irrep of the little group at *representative*. Returns: The label of the corresponding irrep of the little group at *k*. Raises: ValueError: if no point-group operation carries *representative* to *k*, or if the conjugated character matches no irrep.'''
        Nvec = self.lattice.Nvec
        rotation = None
        for position in range(len(self.point_group)):
            image = tuple(int(x) for x in
                          (self.on_labels(position).T @ np.asarray(representative)) % Nvec)
            if image == tuple(k):
                rotation = position
                break
        if rotation is None:
            raise ValueError(f"no point-group operation carries {representative} to {k}")
        group = self.point_group.group
        inverse = group.inverse(rotation)
        source, _ = self.little_group(representative)
        target, _ = self.little_group(k)
        source_position = {int(element): index
                           for index, element in enumerate(source.embedding)}
        # the label action is a right action (k -> M^T k), so the little group at
        # k is R^-1 G_k0 R and the character of the image at g is the source
        # character at R g R^-1
        conjugated = [group.multiply(group.multiply(rotation, int(element)), inverse)
                      for element in target.embedding]
        wanted = [source.group.character_at(irrep, source_position[element])
                  for element in conjugated]
        for label in target.group.all_irrps():
            values = [target.group.character_at(label, index)
                      for index in range(len(target.group))]
            if np.allclose(values, wanted, atol=1e-6):
                return label
        raise ValueError(f"the irrep {irrep!r} of the little group at {representative} has no image at {k}")

    def sector_specs(self, sztot: Optional[int] = None, spin_flip: bool = False
                     ) -> Iterator[SectorSpec]:
        '''Every candidate sector of the charge sector, with its character. The list is the group-level list ``(k, alpha)`` over every momentum and every little-group irrep; which of them have a non-empty adapted basis is decided by the projection, so some entries may describe a zero-dimensional block. The kernel skips those. Args: sztot: If given, work in the sector ``sum(state) == sztot``. spin_flip: if True, each sector is split by the parity of the spin flip, which has to commute with the whole group. Yields: A :class:`SectorSpec` per candidate sector. With *spin_flip* the characters are those of the product group ``G_latt x Z_2``: the array is doubled and the parity is in the key. Raises: ValueError: if *spin_flip* is asked for a charge sector the spin flip does not preserve, or if the spin flip does not commute with the Hamiltonian and the group.'''
        self._check_spin_flip(sztot, spin_flip)
        yield from self._iter_sector_specs(spin_flip, one_per_star=False)

    def _iter_sector_specs(self, spin_flip: bool, one_per_star: bool) -> Iterator[SectorSpec]:
        '''The sector records of :meth:`sector_specs`, from one computation.'''
        for k in self.tr_group.all_momenta():
            if one_per_star and tuple(k) != tuple(
                    min(self.space_group.star(k, self.on_labels))):
                continue                      # one momentum per star
            little, cosets = self.little_group(k)
            if np.any(self.space_group.section):
                exponents, modulus = self.space_group.little_cocycle(little, k)
            else:
                exponents, modulus = None, None
            if exponents is not None and np.any(exponents):
                # the little group's representations are projective: their table
                # comes from the central extension of the cocycle
                table = little.group.group.projective_character_table(exponents, modulus)
                labels = list(table)
            else:
                table = None
                labels = little.group.all_irrps()
            translations = np.array(
                [self.tr_group.character(k, t) for t in self.tr_group], dtype=complex)
            for alpha in labels:
                if table is None:
                    little_characters = np.array(
                        [little.group.character_at(alpha, element)
                         for element in range(len(little.group))], dtype=complex)
                    little_row = np.asarray(little.group.irrep_row(alpha), dtype=complex)
                else:
                    # no row construction for a projective irrep: the character
                    # projects onto the whole isotypic component
                    little_characters = np.asarray(table[alpha], dtype=complex)
                    little_row = little_characters
                characters = self._induced_character(k, cosets, little,
                                                     little_characters)
                little_dim = int(round(float(np.real(
                    little_characters[little.group.group.identity]))))
                irrep_dim = len(cosets) * little_dim
                for parity in ((None,) if not spin_flip else (1, -1)):
                    full = (characters if parity is None
                            else np.concatenate([characters, parity * characters]))
                    yield SectorSpec(key=(tuple(k), alpha, parity),
                                     irrep_dim=irrep_dim,
                                     little_dim=little_dim,
                                     characters=full,
                                     translation_characters=translations,
                                     little_characters=little_characters,
                                     little_row=little_row)

    def _induced_character(self, k, cosets, little,
                           little_characters) -> NDArray[np.complex128]:
        '''The induced character of one ``(k, alpha)`` on the lattice group. ``chi(t, r) = sum_{gamma in G_pt / G_k} chi_k(gamma t) chi_alpha(gamma r gamma^-1)``. Everything is an integer element of the point group: the coset representatives, the conjugation ``gamma r gamma^-1`` and the little group's element that it has to be. The matrices are needed only to move the momentum label, ``chi_k(gamma t)``, through :func:`label_action`; the momentum character itself is evaluated on the integer label, so there is one definition of ``chi_k`` in the package. Args: k: the momentum label. cosets: one parent element per right coset ``G_k \\ G_pt``. little: the little group, whose element ``i`` is the parent's element ``little_elements[i]``. little_characters: ``chi_alpha`` on the little group's elements, one entry per subgroup element; for a non-symmorphic group these are the projective characters of the cocycle. Returns: The character on every element of the lattice group, indexed by ``translation * |G_pt| + rotation``.'''
        group = self.point_group.group
        little_elements = [int(element) for element in little.embedding]
        position = {element: index for index, element in enumerate(little_elements)}
        n_rotations = group.order
        Nvec = self.lattice.Nvec
        characters = np.zeros(len(self.tr_group) * n_rotations, dtype=complex)
        for i, t in enumerate(self.tr_group):
            t_array = np.asarray(t)
            for j in range(n_rotations):
                value = 0j
                for gamma in cosets:
                    moved = tuple(int(x) % int(n)
                                  for x, n in zip(self.on_labels(gamma) @ t_array, Nvec))
                    weight = self.tr_group.character(k, moved)
                    conjugated = group.multiply(group.multiply(gamma, j),
                                               group.inverse(gamma))
                    index = position.get(conjugated)
                    if index is not None:
                        value += weight * little_characters[index]
                characters[i * n_rotations + j] = value
        return characters

    def sector_characters(self, one_per_star: bool = True
                          ) -> dict[tuple, tuple[int, NDArray[np.complex128]]]:
        '''The induced character of every sector of the lattice group. A sector is a pair ``(k, α)``: a momentum carried by the translation subgroup and an irreducible representation of its little group. The representation of the lattice group ``G_latt = G_tr ⋊ G_pt`` that it induces has the character χ_{k,α}(t, r) = Σ_{γ ∈ G_pt / G_k} χ_k(γ t) χ̃_α(γ r γ^{-1}), with ``χ̃_α`` the character of the little group extended by zero outside it and ``γ`` running over a transversal of ``G_k`` in the point group. Only one momentum per star is listed, because ``k`` and ``R k`` induce equivalent representations. The elements are enumerated as ``(t, r)`` with ``t`` over the translations and ``r`` over the point group, so the array is indexed by ``translation * |G_pt| + rotation``. Args: one_per_star: list one momentum per star, or every momentum. Returns: A dict from ``(k, α)`` to ``(dimension, characters)``, where the dimension is ``|G_pt / G_k| d_α`` -- the character of the identity -- and the characters have one entry per element of the lattice group.'''
        return {spec.key[:2]: (spec.irrep_dim, spec.characters)
                for spec in self._iter_sector_specs(False, one_per_star)}

    def _check_hermitian(self) -> None:
        '''Check that the couplings give a Hermitian operator. The sector decomposition and the solvers assume ``H = H^dagger``; a term added without its conjugate would otherwise be diagonalized as if it were Hermitian and return the spectrum of a different operator. The test is on the terms: a Hermitian operator is the sum of terms whose multiset is invariant under the dagger, so every term must have its conjugate with the conjugate coefficient among the terms of the model. Raises: ValueError: if a term's Hermitian conjugate is not a term of the model.'''
        terms = Counter()
        daggers = Counter()
        for coupling in self.couplings:
            for term in coupling.terms:
                terms[self._term_key(self._canonical_term(coupling.sites, term))] += 1
                daggers[self._term_key(self._canonical_term(
                    coupling.sites, [op.conj().T for op in term]))] += 1
        if terms != daggers:
            raise ValueError(
                "the Hamiltonian is not Hermitian: the terms and their Hermitian conjugates do not match.  Every term needs its conjugate, with the conjugate coefficient, for the decomposition to diagonalize this model.")

    def _check_spin_flip(self, sztot, spin_flip: bool) -> None:
        '''Refuse a spin-flip parity the charge sector, the Hamiltonian or the group breaks. The local spin flip sends state ``i`` to ``d-1-i``; it preserves the charge when ``q_i + q_{d-1-i}`` is one constant ``C``, in which case it maps ``sum(state) == sztot`` onto ``L*C - sztot``, so a single sector is invariant only when it is self-conjugate. The flip is not part of the space group, so its commutation with the Hamiltonian and with the group is checked once before the parity sectors are built. Args: sztot: the charge sector, or None for the whole space. spin_flip: whether the spin-flip parity is being resolved. Raises: ValueError: if the charge assignment is not symmetric under the spin flip, if the sector is not self-conjugate, or if the spin flip does not commute with the Hamiltonian and the group.'''
        if not spin_flip:
            return
        if sztot is not None:
            dim = self.physical_dim
            pair_sums = {self.local_charge[i] + self.local_charge[dim - 1 - i]
                         for i in range(dim)}
            if len(pair_sums) != 1:
                raise ValueError(
                    "The local spin flip i -> d-1-i does not preserve the charge: local_charge[i] + local_charge[d-1-i] is not constant.  A parity sector needs a charge assignment the spin flip maps onto itself.")
            total = self.lattice.size_of_unit_cell * pair_sums.pop()
            if 2 * sztot != total:
                raise ValueError(
                    f"The spin flip maps sum(state) == sztot onto {total} - sztot; it "
                    "is a symmetry of a single sector only when sztot is self-conjugate.")
        self._check_spin_flip_symmetry()

    def _extended_actions(self) -> tuple[FiniteGroup, list,
                                         NDArray[np.int64]]:
        '''The point group extended by the spin flip, and its Hilbert actions. The spin flip commutes with the point group (the check that reads this is what establishes it), so the acting group is the direct product ``G_pt x Z_2`` of the group layer. Its element ``(g, s)`` acts as ``F^s U_g``: the site permutation is the one of ``g``, and the local monomial is the one of ``g`` followed by the flip. The product's elements are ``(g, s)`` in the order ``g * 2 + s``. Returns: ``(group, actions, parent)``: the extended group, one monomial action per element, and the parent element of every element.'''
        if self._extended is not None:
            return self._extended
        flip = self._spin_flip_action()
        sites = len(flip[1])
        group, parent, parity = direct_product(
            self.point_group.group, FiniteGroup(np.array([[0, 1], [1, 0]])))
        actions: list = []
        for element in range(group.order):
            source = int(parent[element])
            base_site = self.on_sites(source)
            if int(parity[element]) == 0:
                actions.append((base_site,
                                [self.on_locals(source, site) for site in range(sites)]))
                continue
            local = [self._compose_local(flip[1][site], self.on_locals(source, site))
                     for site in range(sites)]
            actions.append((base_site, local))
        self._extended = (group, actions, parent)
        return self._extended

    def _check_spin_flip_symmetry(self) -> None:
        '''Check that the spin flip commutes with the Hamiltonian and the group. The spin flip is not part of the space group, so unlike the space-group invariance its commutation is not automatic. It is checked once before the parity sectors are built. Raises: ValueError: if the Hamiltonian or a point-group action does not commute with the spin flip.'''
        flip = self._spin_flip_action()
        before = Counter()
        after = Counter()
        for coupling in self.couplings:
            for term in coupling.terms:
                before[self._term_key(self._canonical_term(coupling.sites, term))] += 1
                after[self._term_key(
                    self._transform_term(flip, coupling.sites, term))] += 1
        if before != after:
            raise ValueError(
                "The spin flip does not commute with the Hamiltonian: resolving the spin-flip parity would project onto subspaces the Hamiltonian maps out of.  Drop spin_flip=True or remove the spin-flip-odd terms.")
        # F is an element of G x Z_2: the one realization check covers F^2 = 1 and
        # the commutation of F with every point-group element
        group, actions, _ = self._extended_actions()

        def site_shift(first, second, target):
            _, _, parent = self._extended_actions()
            return self._section_shift(int(parent[first]), int(parent[second]),
                                       int(parent[target]))

        self._check_actions(group, actions,
                            what="the spin flip together with the point-group action",
                            site_shift=site_shift)

class Coupling:
    '''Class representing a coupling (interaction term) in the lattice. A ``Coupling`` stores one or more products of local operators acting on specific sites. Each product is called a *term*. For example, the Heisenberg XX+YY+ZZ coupling on bond (0,1) is:: Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z)) Individual terms on the same sites can be added:: Coupling(2, (0, 1), (X, X)) + Coupling(2, (0, 1), (Y, Y))'''

    def __init__(self,
                 phys_dim: int,
                 sites: tuple[int, ...],
                 *terms: tuple[np.ndarray, ...]):
        '''Initialize a Coupling object. Args: phys_dim: The local Hilbert space dimension (e.g. 2 for spin-½). sites: Indices of the sites the operators act on. *terms: One or more tuples of operators, each of length ``len(sites)``. Every operator must be a ``(phys_dim, phys_dim)`` array. Raises: ValueError: if no terms are given, or if the number of operators in a term does not match the number of sites, or if an operator has the wrong shape.'''
        if not terms:
            raise ValueError("At least one operator term is required.")

        for ops in terms:
            if len(ops) != len(sites):
                raise ValueError(
                    f"Each term must have {len(sites)} operators, got {len(ops)}."
                )
            for op in ops:
                if op.shape != (phys_dim, phys_dim):
                    raise ValueError(
                        f"All operators must have shape ({phys_dim}, {phys_dim}), got {op.shape}."
                    )

        self.phys_dim = phys_dim
        self.sites = sites
        self.terms: list[tuple[np.ndarray, ...]] = list(terms)

    # ── coupling_pair ─────────────────────────────────────────────────────

    def coupling_pair(self,
                      state: tuple[int, ...]
                      ) -> dict[tuple[int, ...], complex]:
        '''Apply the coupling to a basis state. For each term in the coupling, this computes every basis state reachable from *state* and the corresponding coefficient (matrix element). Coefficients for the same final state are summed, so the result is always in simplest form. Args: state: A tuple of integers representing the initial basis state. Its length must equal the total number of sites in the system. Returns: A dict mapping each reachable basis state to its coefficient. Example: >>> X = np.array([[0, 1], [1, 0]]) >>> Y = np.array([[0, -1j], [1j, 0]]) >>> Z = np.array([[1, 0], [0, -1]]) >>> zz = Coupling(2, (0, 1), (Z, Z)) >>> zz.coupling_pair((0, 1)) {(0, 1): (-1+0j)} >>> xx = Coupling(2, (0, 1), (X, X)) >>> xx.coupling_pair((0, 1, 1)) # does not act on site 2 {(1, 0, 1): (1+0j)} >>> heis = Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z)) >>> heis.coupling_pair((0, 0)) {(0, 0): (1+0j)}'''
        results: dict[tuple[int, ...], complex] = {}

        for ops in self.terms:
            per_site: list[list[tuple[int, complex]]] = []
            for site, op in zip(self.sites, ops):
                col = op[:, state[site]]
                nz = np.flatnonzero(col)
                per_site.append([(int(idx), complex(col[idx])) for idx in nz])

            for combo in product(*per_site):
                new_state = list(state)
                coeff = complex(1.0)
                for (new_val, amp), site in zip(combo, self.sites):
                    new_state[site] = new_val
                    coeff *= amp
                key = tuple(new_state)
                results[key] = results.get(key, 0j) + coeff

        return results

    def __add__(self, other: 'Coupling') -> 'Coupling':
        '''Add two couplings. The two couplings must act on the same sites and have the same ``phys_dim``.'''
        if not isinstance(other, Coupling):
            return NotImplemented
        if self.sites != other.sites:
            raise ValueError(
                f"Cannot add couplings on different sites: {self.sites} vs {other.sites}"
            )
        if self.phys_dim != other.phys_dim:
            raise ValueError(
                f"Cannot add couplings with different phys_dim: {self.phys_dim} vs {other.phys_dim}"
            )
        return Coupling(self.phys_dim, self.sites, *self.terms, *other.terms)


    def __repr__(self) -> str:
        return (f"Coupling(phys_dim={self.phys_dim}, sites={self.sites}, terms={len(self.terms)})")
