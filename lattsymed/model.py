'''Exact diagonalisation: the lattice model, its Hamiltonian and the sector decomposition. This is the consumer side of the symmetry machinery. It owns the site table, the couplings and the Hamiltonian, and it drives the three symmetry layers: * ``representation`` gives the characters of the little group; * ``lattice_action`` and ``spacegroup`` map an operation onto a site permutation and onto the momentum labels; * the monomial actions below map it onto a phased permutation of the computational basis. The decomposition itself is the kernel's: ``build_sectors`` hands the model to ``kernel`` and gets sparse blocks back. Nothing here loops over states or over the columns of a sector, and nothing here builds an operator on the full Hilbert space.'''

from collections import Counter
from itertools import product
from typing import Callable, Iterator, NamedTuple, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from . import _kernel as kernel

from .lattice_action import AffineAction, Lattice, site_map
from .spacegroup import SpaceGroup
from .representation import PointGroup, Subgroup
from .geometry import twod as _twod
from .group import FiniteGroup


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
    '''Site permutation of ``U_later U_earlier``. Args: later -- the operation acting second; earlier -- the operation acting first. Returns: ``earlier[later]``, the preimage array of the product.'''
    return earlier[later]


def action_on_state(site: NDArray[np.int64],
                    local: list[tuple[np.ndarray, np.ndarray] | None],
                    state: tuple[int, ...]) -> tuple[tuple[int, ...], complex]:
    '''Map one basis state through the monomial action ``(site, local)``. Args: site -- the preimage array; local -- the per-site local monomial, ``None`` where the local state is left alone; state -- one computational basis state. Returns: the image state and the accumulated phase.'''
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
    '''Preimage array of one affine operation on *lattice*. Args: action -- an :class:`AffineAction`; lattice -- the lattice it acts on. Returns: integer array of length ``size_of_unit_cell``; raises if the operation does not map the sites bijectively onto the sites.'''
    return np.argsort(site_map(action, lattice))


def extract_monomial(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    '''Read a monomial unitary as ``(perm, phase)``. Args: matrix -- ``(d, d)`` unitary acting on the local space. Returns: ``perm[i]`` the new local index of basis vector ``i`` and ``phase[i]`` its coefficient. Raises: ValueError if the matrix is not unitary or has a column without exactly one non-zero entry (a mixing action cannot be used).'''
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
    '''Local action of a circular-harmonic pair ``(x ± iy)^m``: rotations multiply the pair by diagonal phases and reflections swap it, so the pair never mixes. Args: m -- weight, 1 for a p pair, 2 for a d pair. Returns: a function ``rotation -> (2, 2)`` complex matrix, to be passed as ``orbital_mixing``.'''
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


class SectorInfo(NamedTuple):
    '''One irreducible representation of the lattice group. ``key`` is ``(k, alpha, s)``; ``characters`` is the induced character on ``G_latt``, indexed by ``translation * |G_pt| + rotation`` (doubled when the spin-flip parity is resolved, parity ``+1`` first); ``translation_characters`` and ``little_characters`` are the two factors the projection applies in that order; ``little_row`` is the row-projection coefficient (equal to the character when the little irrep has no row yet); ``irrep_dim`` is ``|G_pt / G_k| * little_dim``.'''
    key: SectorKey
    irrep_dim: int
    little_dim: int
    characters: NDArray[np.complex128]
    translation_characters: NDArray[np.complex128]
    little_characters: NDArray[np.complex128]
    little_row: NDArray[np.complex128]

class Sector(NamedTuple):
    '''One sector: its key ``(k, alpha, s)``, its adapted basis and the Hamiltonian block in that basis. ``basis`` has shape ``(dim_H, dim_sector)`` with orthonormal columns in the computational basis; ``hamiltonian`` has shape ``(dim_sector, dim_sector)`` and is the restriction of ``H`` to those columns.'''
    key: SectorKey
    basis: csr_matrix
    hamiltonian: csr_matrix

    @property
    def dim(self) -> int:
        '''Number of adapted basis vectors.'''
        return int(self.basis.shape[1])


class Model:
    '''A lattice model: a finite lattice, a symmetry group and coupling seeds. ``add_coupling`` adds the orbit of a seed so the Hamiltonian commutes with the group; ``build_sectors`` and ``spectra`` return the symmetry-resolved blocks and their levels. The action on the computational basis is the three hooks ``on_sites``/``on_locals``/``on_labels``, computed from the group elements, the affine section and the orbital mixing.'''
    def __init__(self,
                 phys_dim: int,
                 supercell_info: list[tuple[np.ndarray, int]],
                 cell_info: dict[tuple[str, int], np.ndarray],
                 point_group: Optional[Union[PointGroup, Sequence[np.ndarray]]] = None,
                 orbital_mixing: Optional[dict[str, Callable[[np.ndarray], np.ndarray]]] = None,
                 local_charge: Optional[tuple[int, ...]] = None
                 ):
        '''Build the model. Couplings are added later with :meth:`add_coupling`. Args: phys_dim -- dimension of the local Hilbert space of one site; supercell_info -- one ``(vector, multiplicity)`` pair per lattice direction, the supercell vector is ``vector * multiplicity``; cell_info -- position of every site inside the cell, keyed by ``(species, label)``, where the species is the symmetry equivalence class (sites of one species may be exchanged, sites of different species never); point_group -- a :class:`PointGroup`, or a list of 2x2 rotations, or a list of affine elements (a space group, one representative per coset of the translations); orbital_mixing -- per species, a map ``rotation -> (d, d)`` monomial unitary, for orbitals that rotate among themselves; local_charge -- charge of every local state, selecting the sector ``sum(charge) == sztot``. Raises: ValueError if the lattice is not two-dimensional, if the group does not act as a representation of the table, or if an operation is not a symmetry of the finite lattice.'''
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
        '''Multiplicity of each unit-cell vector.'''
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
        '''Preimage array of the element's site permutation: ``site[i]`` is the site mapped onto ``i``. Together with ``on_locals`` and ``on_labels`` this is the whole action, and nothing else stores it. Args: element -- integer element of ``point_group``, ``0 <= element < |G|``. Returns: integer array of length ``size_of_unit_cell``.'''
        return from_lattice_action(
            AffineAction(np.asarray(self._operations[element], dtype=float),
                         self.space_group.section[element]), self.lattice)

    def on_locals(self, element: int, site: int) -> tuple[np.ndarray, np.ndarray] | None:
        '''The local monomial at one source site: ``(perm, phase)`` with ``perm[value]`` the new local state and ``phase[value]`` its coefficient, or ``None`` where the element leaves the local state alone. Args: element -- integer element of ``point_group``; site -- site index in the unit cell, ``0 <= site < size_of_unit_cell``. Returns: ``(perm, phase)`` or ``None``.'''
        mixing = self.orbital_mixing.get(self.species[site])
        if mixing is None:
            return None
        return self._canonical_local(
            extract_monomial(mixing(self._operations[element])))

    def on_labels(self, element: int) -> NDArray[np.int64]:
        '''Integer matrix moving the momentum labels: ``k -> M^T k`` modulo the supercell. Args: element -- integer element of ``point_group``. Returns: ``(d, d)`` integer matrix (``d`` the spatial dimension).'''
        return self.space_group.on_labels(element)

    @staticmethod
    def _as_point_group(point_group) -> tuple[PointGroup, Optional[NDArray[np.float64]]]:
        '''Normalise the point-group argument to its quotient: a list of affine elements becomes the point group plus the section (one translation per element), a list of rotations the group itself.'''
        if point_group is None:
            return PointGroup.trivial(), None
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
        '''Whether a local action is the identity; ``None`` counts as the identity.'''
        return local is None or (
            np.array_equal(local[0], np.arange(self.physical_dim))
            and np.allclose(local[1], 1.0, atol=1e-10))

    def _canonical_local(self, local):
        '''The local action with the identity written as ``None``.'''
        return None if self._identity_local(local) else local

    def _compose_local(self, first, second):
        '''The local action of ``L_first L_second``, canonicalised so that the identity is ``None``.'''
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
        '''Site permutation of the lattice translation that closes an affine product, or ``None`` for a symmorphic group. Args: first -- the element acting second; second -- the element acting first; target -- the element of the product in the table. Returns: integer array of length ``size_of_unit_cell``, or ``None``.'''
        if not np.any(self.space_group.section):
            return None
        return self._translation_perm(self.space_group.cocycle(first, second))

    def _check_actions(self, group: FiniteGroup, actions: list,
                       what: str = 'the group action',
                       site_shift=None) -> None:
        '''Check the realization ``U(first) U(second) = U(first * second)`` on the site permutation and on every site's local monomial; *site_shift* supplies the lattice translation an affine product misses. Args: group -- the table the actions have to realize; actions -- one ``(site, local)`` pair per element, in table order; what -- a label for the error message; site_shift -- optional callable ``(first, second, target) -> array or None``. Raises: ValueError on the first mismatch.'''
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
        '''A term with its sites in ascending order and the operators in the same order.'''
        order = sorted(range(len(sites)), key=lambda index: int(sites[index]))
        return (tuple(int(sites[index]) for index in order),
                tuple(np.asarray(term[index], dtype=complex) for index in order))

    def _term_key(self, canonical) -> tuple:
        '''Hashable key of a canonical term, equal for equal tensor products even when a group element exchanged the sites: per-site operators are normalised by their first non-zero entry and the product of those entries is kept.'''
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
        '''Image of one term under one action: site ``s`` moves to ``g(s)`` and its operator is conjugated by the local matrix at ``s``.'''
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

    def _coupling_orbit(self, coupling: 'Coupling') -> list:
        '''Every distinct image of the seed term under the translations and the point-group elements, with duplicates removed.'''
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

    def add_coupling(self, coupling: 'Coupling'):
        '''Add the seed and its orbit under the lattice group; equal terms are merged. The seed coefficient is copied to every image, so add one seed per orbit, not one per image. Args: coupling -- the seed; its sites must be distinct and inside the unit cell, and every term must hold one ``(phys_dim, phys_dim)`` operator per site. Raises: ValueError if the local dimension or a site does not fit the model, or if a term has the wrong number of operators.'''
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
        '''The little group of one momentum and one parent element per right coset. Args: k -- momentum label, an integer tuple of length ``d``. Returns: ``(Subgroup, cosets)``, with ``Subgroup.embedding`` the parent element of every subgroup element and ``cosets`` parent element indices.'''
        return self.space_group.little_group(k, self.on_labels)

    def _spin_flip_action(self):
        '''The spin flip ``σ_i -> d-1-σ_i``: a local action only, so the sites do not move.'''
        flip = (np.array([self.physical_dim - 1 - i
                          for i in range(self.physical_dim)]),
                np.ones(self.physical_dim, dtype=complex))
        sites = self.lattice.size_of_unit_cell
        return np.arange(sites), [flip] * sites

    def build_sectors(self, sztot: Optional[int] = None,
                      spin_flip: bool = False
                      ) -> dict[SectorKey, Sector]:
        '''The symmetry-resolved blocks, one :class:`Sector` per ``(k, alpha[, s])``. Args: sztot -- total charge, or ``None`` for the whole space; spin_flip -- also refine by the parity of ``F``. Returns: dict keyed by ``(k, alpha, s)`` of :class:`Sector`; the basis columns are orthonormal in the computational basis and the block is the restriction of ``H`` to them. Raises: ValueError if the Hamiltonian is not Hermitian, if the charge sector is not invariant under the spin flip, or if the spin flip does not commute with ``H`` and the group.'''
        self._check_hermitian()
        self._check_spin_flip(sztot, spin_flip)
        return {key: Sector(key=key, basis=basis, hamiltonian=block)
                for key, (basis, block)
                in kernel.sectors(self, sztot, spin_flip).items()}

    def spectra(self, sztot: Optional[int] = None, count: int = 5,
                spin_flip: bool = False, cache: bool = True
                ) -> dict[SectorKey, NDArray[np.float64]]:
        '''The lowest ``count`` levels of every sector. ``cache`` chooses memory against time and does not change the operator or the levels. Args: sztot -- total charge, or ``None`` for the whole space; count -- levels requested per sector (the recurrence resolves one copy of a degenerate level per cycle, so a level may contribute fewer copies than its multiplicity and the returned list may include higher levels to fill ``count``); spin_flip -- also refine by the parity of ``F``; cache -- materialize each block and diagonalize it (True), or apply the operator matrix-free (False). Returns: dict keyed by ``(k, alpha, s)`` of the ascending eigenvalues.'''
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
        '''One representative of every momentum star. Returns: dict mapping every momentum label to the smallest label of its star.'''
        return {tuple(k): tuple(min(self.space_group.star(k, self.on_labels)))
                for k in self.tr_group.all_momenta()}

    def _irrep_in_star(self, representative: tuple[int, ...], k: tuple[int, ...],
                       irrep: str) -> str:
        '''Label at *k* of the irrep induced by the star representative. The little groups are conjugate, but the labels are orientation dependent, so the correspondence is read from the numeric characters instead of assumed.'''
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
                     ) -> Iterator[SectorInfo]:
        '''Every group-level sector ``(k, alpha[, s])`` with its character; some of them have an empty adapted basis after projection, which the kernel skips. Args: sztot -- total charge, or ``None`` for the whole space; spin_flip -- split every sector by the parity of ``F``. Yields: one :class:`SectorSpec` per candidate sector.'''
        self._check_spin_flip(sztot, spin_flip)
        yield from self._iter_sector_specs(spin_flip, one_per_star=False)

    def _iter_sector_specs(self, spin_flip: bool, one_per_star: bool) -> Iterator[SectorInfo]:
        '''The sector records of one computation.'''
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
                    yield SectorInfo(key=(tuple(k), alpha, parity),
                                     irrep_dim=irrep_dim,
                                     little_dim=little_dim,
                                     characters=full,
                                     translation_characters=translations,
                                     little_characters=little_characters,
                                     little_row=little_row)

    def _induced_character(self, k, cosets, little,
                           little_characters) -> NDArray[np.complex128]:
        '''The induced character of one ``(k, alpha)`` on the lattice group: ``chi(t, r) = sum_gamma chi_k(gamma t) chi_alpha(gamma r gamma^-1)``. Args: k -- momentum label; cosets -- one parent element per right coset; little -- the little group; little_characters -- ``chi_alpha`` on the subgroup elements. Returns: complex array indexed by ``translation * |G_pt| + rotation``.'''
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
        '''The induced character of every sector. Args: one_per_star -- list one momentum per star (True), since the star induces equivalent representations, or every momentum (False). Returns: dict ``(k, alpha) -> (dimension, characters)``; the characters are indexed by ``translation * |G_pt| + rotation``, and the dimension is ``|G_pt / G_k| * little_dim``.'''
        return {spec.key[:2]: (spec.irrep_dim, spec.characters)
                for spec in self._iter_sector_specs(False, one_per_star)}

    def _check_hermitian(self) -> None:
        '''Refuse a Hamiltonian whose term multiset is not closed under the dagger. Raises: ValueError if a term's Hermitian conjugate is missing from the model.'''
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
        '''Refuse a spin-flip parity the charge sector or the Hamiltonian breaks. Args: sztot -- total charge, or ``None``; spin_flip -- whether the parity is being resolved. Raises: ValueError if ``q_i + q_{d-1-i}`` is not constant, if the sector is not self-conjugate, or if the flip does not commute with ``H`` and the group.'''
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
        '''The direct product ``G_pt x Z_2`` with one action per element: ``(g, s)`` acts as ``F^s U_g``, so only the local monomial changes. Returns: ``(group, actions, parent)`` with ``actions[g * 2 + s]`` and ``parent[e]`` the point-group element of ``e``.'''
        if self._extended is not None:
            return self._extended
        flip = self._spin_flip_action()
        sites = len(flip[1])
        group, parent, parity = FiniteGroup.direct_product(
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
        '''Refuse a spin flip that does not commute with the Hamiltonian and the point group. Raises: ValueError if a term or a point-group action is not invariant under ``F``.'''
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
    '''A Hamiltonian seed: a set of sites and one or more products of local operators on them (the terms). ``+`` merges two seeds on the same sites.'''

    def __init__(self,
                 phys_dim: int,
                 sites: tuple[int, ...],
                 *terms: tuple[np.ndarray, ...]):
        '''Build a seed. Args: phys_dim -- local Hilbert-space dimension the operators act on; sites -- distinct site indices for every term; terms -- one tuple of operators per product, each operator ``(phys_dim, phys_dim)`` and the tuple as long as ``sites``. Raises: ValueError if no term is given, if a term has the wrong number of operators, or if an operator has the wrong shape.'''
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
        '''Apply the coupling to one basis state. Args: state -- one computational basis state as a tuple of integers, one entry per site of the model (entries outside ``sites`` are ignored). Returns: dict from every reachable state to its coefficient, with repeated final states summed.'''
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
        '''Merge two seeds on the same sites and local dimension.'''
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
