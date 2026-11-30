'''
Exact diagonalisation: the lattice model, its Hamiltonian and the sector
decomposition.

This is the consumer side of the symmetry machinery.  It owns the site table,
the couplings and the Hamiltonian, and it drives the three symmetry layers:

* ``representation`` gives the characters of the little group;
* ``lattice_action`` maps an operation onto a site permutation and onto the
  momentum labels;
* ``hilbert_action`` maps an operation onto a phased permutation of the
  computational basis.

The decomposition itself is the kernel's: ``build_sectors`` hands the model to
``kernel`` and gets sparse blocks back.  Nothing here loops over states or over
the columns of a sector, and nothing here builds an operator on the full Hilbert
space.
'''

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import Callable, Iterator, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from . import _kernel as kernel

from .hilbert_action import MonomialAction, Permutation, extract_monomial, from_lattice_action
from .lattice_action import (AffineAction, Lattice, TranslationGroup, label_action,
                            preserves_momentum)
from .representation import PointGroup, Subgroup, TrivialGroup
from .geometry import twod as _twod
from .group import FiniteGroup, group_from_elements


# key of a sector: (momentum label, little-group irrep, spin-flip parity)
SectorKey = tuple[tuple[int, ...], str, Optional[int]]


@dataclass
class SectorSpec:
    '''
    One sector of the lattice group and the character it carries.

    A sector is a pair ``(k, alpha)`` -- a momentum carried by the translations
    and an irreducible representation of its little group -- together with the
    character on the elements of ``G_latt = G_tr x G_pt`` that pair induces:

        chi_{k,alpha}(t, r) = sum_{gamma in G_pt / G_k} chi_k(gamma t) chi~_alpha(gamma r gamma^-1)

    The two factors of that character are kept beside it because the projection
    applies them separately -- the momentum first, then the little group -- which
    is what keeps it affordable.  The character itself is the one public object
    that says which sector this is.

    Attributes:
        key: ``(k, alpha, s)``, the momentum label, the little-group irrep and the
            spin-flip parity (None when the spin flip is not resolved).
        irrep_dim: dimension of the induced representation,
            ``|G_pt / G_k| * little_dim``.
        little_dim: dimension ``d_alpha`` of the little-group irrep, the dimension
            the isotypic projector uses.
        characters: the character on every element of the lattice group, indexed by
            ``translation * |G_pt| + rotation``.  When the spin-flip parity is
            resolved the group is ``G_latt x Z_2``: the array is doubled, the
            first ``|G_latt|`` entries are the parity ``+1`` block and the second
            half the parity ``-1`` block.
        translation_characters: the character of the momentum at every translation.
        little_characters: the character of the little group's irrep; for a
            non-symmorphic group it is the projective character of the cocycle.
        little_row: the first row of the little group's irrep matrices, one entry
            per little-group element; it is what the projection onto one row of a
            two-dimensional irrep uses in place of the character.  A projective
            irrep has no row yet, so it is the character there.
    '''
    key: SectorKey
    irrep_dim: int
    little_dim: int
    characters: NDArray[np.complex128]
    translation_characters: NDArray[np.complex128]
    little_characters: NDArray[np.complex128]
    little_row: NDArray[np.complex128]

@dataclass
class Sector:
    '''
    One irreducible sector of the Hamiltonian.

    Attributes:
        key: ``(k, alpha, s)``, the momentum label, the little-group irrep and
            the spin-flip parity (None when spin flip is not resolved).
        basis: ``(dim_H, dim_sector)`` sparse matrix whose orthonormal columns
            are the adapted basis vectors, in the computational basis.
        hamiltonian: ``(dim_sector, dim_sector)`` sparse Hamiltonian block in
            that basis.
    '''
    key: SectorKey
    basis: csr_matrix
    hamiltonian: csr_matrix

    @property
    def dim(self) -> int:
        '''Dimension of the block: its number of adapted basis vectors.'''
        return int(self.basis.shape[1])


class Model:
    '''
    A lattice model: sites, coupling seeds and the symmetry that resolves them.

    The model owns the lattice geometry, the point group and the local action of
    a rotation on every species' orbitals.  ``add_coupling`` adds a coupling seed
    and its orbit under the declared lattice group, so the Hamiltonian commutes
    with that group by construction; the constructor checks that the monomial
    actions realize the group -- the site permutation and the local monomial at
    every site -- and the couplings have to give a Hermitian operator, which the
    decomposition checks before it runs.  ``build_sectors`` and ``spectra``
    return the symmetry-resolved blocks and their levels.

    Distinct group elements can act alike on a small torus: a rotation can fix
    every site, and then its monomial action is the identity's.  The model
    therefore keeps one geometric action and one monomial action per *distinct*
    mapping (``actions`` and ``hilbert``) and ``_representative`` says which of
    them each group element stands for; the character table keeps the group's
    own size.  The fractional translation of a non-symmorphic element is in
    ``point_translations``, and the section it forms over the quotient is what
    the little group's cocycle is computed from.
    '''
    def __init__(self,
                 phys_dim: int,
                 supercell_info: list[tuple[np.ndarray, int]],
                 cell_info: dict[tuple[str, int], np.ndarray],
                 point_group: Optional[Union[PointGroup, Sequence[np.ndarray]]] = None,
                 orbital_mixing: Optional[dict[str, Callable[[np.ndarray], np.ndarray]]] = None,
                 local_charge: Optional[tuple[int, ...]] = None
                 ):
        '''
        Initialize a lattice model.

        Args:
            phys_dim: dimension of the local Hilbert space of one site.
            supercell_info: one ``(vector, multiplicity)`` pair per direction;
                the supercell vector is ``vector * multiplicity``.
            cell_info: position of every site inside the cell, keyed by
                ``(species, label)``.  A symmetry operation may exchange sites
                of the same species -- the two sublattices of a honeycomb have
                to share their species for the sixfold rotation to be a
                symmetry -- but never sites of different species.  The label is
                only there to make the key unique.
            point_group: the point group of the lattice; a trivial group when
                None.  A group is a :class:`PointGroup`, or a list of its
                elements: 2x2 rotation matrices, or affine actions (a rotation
                plus a fractional translation) for a non-symmorphic group.  An
                affine list gives one representative per coset of the
                translations -- the quotient is the point group, and the
                fractional translations are its section.  A little group with a
                nontrivial projective cocycle is projected with the projective
                characters of its central extension.
            orbital_mixing: per species, the local action of a rotation on that
                species' orbitals, as a function ``rotation -> (d, d) unitary``.
                The matrix has to be monomial -- one non-zero per column -- so
                that an operation still maps one basis state onto one basis
                state; in two dimensions the circular harmonics ``(x ± iy)^m``
                (see ``circle_doublet``) always are.  None means every orbital
                is a scalar and the operation only permutes sites.
            local_charge: charge of every local basis state, used to select the
                sector ``sum(charge) == sztot``; defaults to ``0, 1, ..., d-1``,
                which is the spin or particle number when the local space is a
                spin degeneracy.
        Raises:
            ValueError: if the lattice is not two-dimensional, if the point
                group is not closed or does not contain the identity, if its
                action on the sites and orbitals is not a representation, or if
                an operation is not a symmetry of this finite lattice.
        '''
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
        # the fractional translation of every affine element, reduced modulo the
        # unit-cell lattice (a space-group element is a coset of the translations);
        # zero for a symmorphic group
        if translations is None:
            self.point_translations = np.zeros((len(operations), self.spatial_dim))
        else:
            if translations.shape != (len(operations), self.spatial_dim):
                raise ValueError(f"the affine elements give {translations.shape[0]} "
                                 f"translations for {len(operations)} operations")
            fraction = translations @ np.linalg.inv(self.lattice.cell_vectors)
            self.point_translations = (fraction - np.floor(fraction + 1e-9)) \
                @ self.lattice.cell_vectors
        self._check_section()

        # ── translation group and its elementary site permutations ──────
        self.tr_group = TranslationGroup(tuple(int(n) for n in self.lattice.Nvec),
                                         self.lattice.cell_vectors)
        self._elem_tr_perms: list[Permutation] = [
            Permutation(np.argsort(np.array([
                self.lattice.site_index(pos + self.lattice.cell_vectors[i], s)
                for pos, s, _ in self.lattice.unit_cell_idx])))
            for i in range(self.spatial_dim)]

        # ── local action: how a rotation acts on every species' orbitals ──
        self.species: list[str] = [s for _, s, _ in self.lattice.unit_cell_idx]
        known = set(self.species)
        if orbital_mixing is not None:
            unknown = set(orbital_mixing) - known
            if unknown:
                raise ValueError(f"orbital_mixing names species that do not occur: {sorted(unknown)}.")

        # ── point-group actions: geometry -> permutation of the basis ───
        #: the geometric action of every distinct mapping, and the monomial
        #: action on the computational basis that realizes it
        self.actions: list[AffineAction] = []
        self.hilbert: list[MonomialAction] = []
        #: for every element of the group, the index of the action that stands for it
        self._representative: list[int] = []

        def element_of(monomial: MonomialAction):
            '''A monomial action as a hashable value.'''
            return (tuple(monomial.site.perm),
                    tuple(None if item is None else
                          (tuple(item[0]), tuple(np.round(item[1], 8)))
                          for item in monomial.local))

        for position, op in enumerate(operations):
            action = AffineAction(np.asarray(op, dtype=float),
                                  self.point_translations[position])
            perm = from_lattice_action(action, self.lattice)   # rejects non-symmetries
            # the orbital action is given per species; the site's species picks it
            by_species = {sp: self._canonical_local(extract_monomial(mixing(action.rotation)))
                          for sp, mixing in (orbital_mixing or {}).items()}
            monomial = MonomialAction(
                perm, [by_species.get(species) for species in self.species])
            # Two operations are the same action only when both the site
            # permutation and the local action agree -- on a small torus
            # distinct rotations can act alike.  The first of them keeps the
            # action, and every later element of the group is recorded as
            # pointing at it, so the group keeps its own size for the character
            # tables while the action stays one per distinct mapping.
            same = next((index for index, other in enumerate(self.hilbert)
                         if element_of(other) == element_of(monomial)), None)
            if same is not None:
                self._representative.append(same)
                continue
            self._representative.append(len(self.hilbert))
            self.actions.append(action)
            self.hilbert.append(monomial)

        self._check_actions(
            self.point_group.group,
            [self.hilbert[self._representative[element]]
             for element in range(self.point_group.group.order)],
            what="the point-group action", site_shift=self._section_shift)
        #: the point group extended by the spin flip, built on first use
        self._extended: Optional[tuple[FiniteGroup, list[MonomialAction]]] = None
        #: little groups and cosets, by momentum label; they do not depend on the
        #: couplings, so one computation per momentum is enough
        self._little_cache: dict[tuple[int, ...], tuple[Subgroup, list[int]]] = {}
        self.couplings: list[Coupling] = []

    # ── geometry facade: the data lives on self.lattice ─────────────────
    # these are delegations, not copies, so there is one source of truth

    @property
    def size_of_unit_cell(self) -> int:
        '''Number of sites in the supercell.'''
        return self.lattice.size_of_unit_cell

    @property
    def unit_cell_idx(self) -> list[tuple[np.ndarray, str, int]]:
        '''``(position, type, index)`` of every site.'''
        return self.lattice.unit_cell_idx

    @property
    def cell_vectors(self) -> NDArray[np.float64]:
        '''Rows are the unit cell vectors.'''
        return self.lattice.cell_vectors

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

    @staticmethod
    def _as_point_group(point_group) -> tuple[PointGroup, Optional[NDArray[np.float64]]]:
        '''
        Normalise the point-group argument to its quotient group.

        A list of affine elements is a space group: two elements that differ by a
        supercell translation are the same element of the quotient, which is the
        point group, and the list has to give one representative per coset.  The
        fractional translations are returned beside the quotient; a symmorphic
        group has none.

        Args:
            point_group: a :class:`PointGroup`, or a list of operations -- 2x2
                rotation matrices, or affine actions with a fractional
                translation.
        Returns:
            ``(group, translations)``: the quotient group, and for an affine list
            the translation of every element in the group's element order (or
            ``None``).
        Raises:
            TypeError: if the list mixes the two forms, or the argument is
                neither form.
            ValueError: if the operations do not form a group, if a rotation is
                repeated, or if an operation is not a 2x2 matrix.
        '''
        if point_group is None:
            return TrivialGroup(), None
        if isinstance(point_group, (list, tuple)):
            elements = list(point_group)
            if any(isinstance(op, AffineAction) for op in elements):
                if not all(isinstance(op, AffineAction) for op in elements):
                    raise TypeError("a space group is given as affine elements or as "
                                    "rotations, not as a mixture of the two")
                rotations = [np.asarray(op.rotation, dtype=float) for op in elements]
                translations = np.array([np.asarray(op.translation, dtype=float)
                                         for op in elements], dtype=float)
                return _twod.group_of(rotations), translations
            point_group = _twod.group_of(elements)
        if not isinstance(point_group, PointGroup):
            raise TypeError(
                "point_group must be a PointGroup, or a list of two-dimensional "
                "rotations or affine elements.")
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

    def _check_section(self) -> None:
        '''
        Check that the affine translations are a section of the quotient group.

        The quotient group is the point group: the product of two affine
        elements has the rotation the table gives, and the difference between its
        translation and the translation of the product element has to be a
        translation of the lattice, which the momentum group contains.

        Raises:
            ValueError: if the translations of a product are not a lattice
                translation away from the translation of the product element.
        '''
        group = self.point_group.group
        operations = list(self.point_group)
        inverse = np.linalg.inv(self.lattice.cell_vectors)
        for first in range(group.order):
            for second in range(group.order):
                delta = (self.point_translations[first]
                         + operations[first] @ self.point_translations[second]
                         - self.point_translations[group.multiply(first, second)])
                fraction = delta @ inverse
                if not np.allclose(fraction, np.rint(fraction), atol=1e-8):
                    raise ValueError(
                        f"the affine elements do not form a group over the point group: "
                        f"the translations of the product of elements {first} and "
                        f"{second} differ by {delta.round(6).tolist()}, which is not a "
                        f"lattice translation")

    def _identity_local(self, local) -> bool:
        '''Whether a local action is the identity; ``None`` means the identity.'''
        return local is None or (
            np.array_equal(local[0], np.arange(self.physical_dim))
            and np.allclose(local[1], 1.0, atol=1e-10))

    def _canonical_local(self, local):
        '''The local action with the identity written as ``None``.'''
        return None if self._identity_local(local) else local

    def _local_matrix(self, local) -> np.ndarray:
        '''The ``(d, d)`` monomial matrix of one species' local action.'''
        dim = self.physical_dim
        if local is None:
            return np.eye(dim, dtype=complex)
        perm, phase = local
        matrix = np.zeros((dim, dim), dtype=complex)
        for source in range(dim):
            matrix[int(perm[source]), source] = phase[source]
        return matrix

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

    def _section_shift(self, first: int, second: int, target: int) -> Optional[Permutation]:
        '''
        The lattice translation that closes the affine product of two elements.

        The product of two affine elements has the rotation of the product
        element and a translation that differs from the product element's by a
        lattice translation ``delta``; on the torus that translation is the site
        permutation returned here.  It is ``None`` for a symmorphic group.

        Args:
            first: the element acting second.
            second: the element acting first.
            target: the element the group table gives for the product.
        Returns:
            The site permutation of ``delta``, or ``None``.
        '''
        if not np.any(self.point_translations):
            return None
        operations = list(self.point_group)
        delta = (self.point_translations[first]
                 + operations[first] @ self.point_translations[second]
                 - self.point_translations[target])
        cell = np.rint(delta @ np.linalg.inv(self.lattice.cell_vectors)).astype(int)
        return self._translation_perm(tuple(int(value) % int(size)
                                            for value, size in zip(cell, self.lattice.Nvec)))

    def _extended_section_shift(self, first: int, second: int,
                                target: int) -> Optional[Permutation]:
        '''
        The section shift of the extended group, read from its parent elements.

        Args:
            first: the element acting second.
            second: the element acting first.
            target: the element the extended table gives for the product.
        Returns:
            The site permutation of the lattice translation, or ``None``.
        '''
        order = self.point_group.group.order
        return self._section_shift(first % order, second % order, target % order)

    def _check_actions(self, group: FiniteGroup, actions: list[MonomialAction],
                       what: str = 'the group action',
                       site_shift=None) -> None:
        '''
        Check that monomial actions are a representation of *group*.

        The site permutation and the local monomial at every site have to compose
        the way the group table does, ``U(first) U(second) = U(first * second)``
        for every ordered pair.  The check is exact -- permutations are compared
        as arrays and local matrices entry by entry -- and it is the one place a
        realization of a group is checked, so the point group, the spin flip and
        any later internal symmetry go through it.

        Args:
            group: the group whose table the actions have to realize.
            actions: one monomial action per element, in element order.
            what: what is being checked, for the error message.
        Raises:
            ValueError: if a product of two actions is not the action of the
                product of their elements.
        '''
        if len(actions) != group.order:
            raise ValueError(f"one action per element is required: {len(actions)} "
                             f"actions for a group of order {group.order}")
        sites = len(actions[0].local)
        for first in range(group.order):
            for second in range(group.order):
                target = group.multiply(first, second)
                expected = actions[target].site
                if site_shift is not None:
                    shift = site_shift(first, second, target)
                    if shift is not None:
                        expected = shift * expected
                composed = actions[first].site * actions[second].site
                if not np.array_equal(composed.perm, expected.perm):
                    raise ValueError(
                        f"{what} is not a representation: the site permutation of "
                        f"U[{first}] U[{second}] is not U[{target}]")
                # the local action of U_first U_second at source site s is the
                # first element's local action at the site the second carries s
                # to, followed by the second element's at s
                source = actions[second].site.inv().perm
                for site in range(sites):
                    left = self._compose_local(actions[first].local[int(source[site])],
                                               actions[second].local[site])
                    right = actions[target].local[site]
                    if self._identity_local(left) and self._identity_local(right):
                        continue
                    if self._identity_local(left) or self._identity_local(right):
                        raise ValueError(
                            f"{what} is not a representation at site {site}: "
                            f"U[{first}] U[{second}] and U[{target}] differ")
                    if not (np.array_equal(left[0], right[0])
                            and np.allclose(left[1], right[1], atol=1e-10)):
                        raise ValueError(
                            f"{what} is not a representation at site {site}: "
                            f"U[{first}] U[{second}] and U[{target}] differ")

    # ── Hamiltonian construction ────────────────────────────────────────────

    @staticmethod
    def _canonical_term(sites, term):
        '''A term with its sites ascending and its operators in the same order.'''
        order = sorted(range(len(sites)), key=lambda index: int(sites[index]))
        return (tuple(int(sites[index]) for index in order),
                tuple(np.asarray(term[index], dtype=complex) for index in order))

    def _term_key(self, canonical) -> tuple:
        '''
        A hashable key of a canonical term, independent of its site order.

        Two terms on the same site set are the same operator only when their
        tensor products agree; comparing the site-labelled matrices is not
        enough, because a group element can exchange the sites and the operators
        with them.  The tensor product is compared through its factorization:
        the local operators of a tensor product are fixed up to one scalar per
        site whose product is one, so each local operator is divided by its first
        non-zero entry and the product of those entries is kept.  This is exact
        and stays cheap for any number of sites.
        '''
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

    def _transform_term(self, action: MonomialAction, sites, term):
        '''
        The image of one term under one symmetry action.

        With ``U = P L`` (site permutation followed by the local monomial), the
        operator on source site ``s`` moves to ``g(s)`` and is conjugated by the
        local matrix at ``s``:

            U O_s U^dagger = L_s O_s L_s^dagger  on site g(s).

        Args:
            action: the monomial action of the group element.
            sites: the sites of the term.
            term: one operator per site.
        Returns:
            The canonical image term.
        '''
        image = np.argsort(action.site.perm)
        moved_sites = [int(image[int(site)]) for site in sites]
        moved = []
        for site, operator in zip(sites, term):
            matrix = self._local_matrix(action.local[int(site)])
            moved.append(matrix @ np.asarray(operator, dtype=complex) @ matrix.conj().T)
        return self._canonical_term(moved_sites, moved)

    def _coupling_orbit(self, coupling: Coupling) -> list:
        '''
        Every distinct term image of *coupling* under the lattice group.

        Args:
            coupling: the seed coupling.
        Returns:
            A list of canonical terms, with duplicates removed.
        '''
        images = {}
        for t in self.tr_group:
            translation = self._translation_perm(t)
            for action in self.hilbert:
                combined = action.after_translation(translation)
                for term in coupling.terms:
                    canonical = self._transform_term(combined, coupling.sites, term)
                    images[self._term_key(canonical)] = canonical
        return list(images.values())

    def add_coupling(self, coupling: Coupling):
        '''
        Add a coupling seed and its images under the declared lattice group.

        A ``Coupling`` is a seed: its orbit under every translation and every
        distinct point-group action is added, with the local operators conjugated
        by the monomial local action.  The coefficient of the seed is copied
        unchanged to every image, so a coupling constant is a constant on the
        whole orbit; add one seed per orbit, not one per image.

        Args:
            coupling: the seed coupling.
        Raises:
            ValueError: if the local dimension differs from the model's, if the
                sites are empty, repeated, or outside the supercell.
        '''
        if coupling.phys_dim != self.physical_dim:
            raise ValueError(
                f"the coupling acts on a local space of dimension {coupling.phys_dim}, "
                f"the model on one of dimension {self.physical_dim}")
        sites = tuple(coupling.sites)
        if not sites:
            raise ValueError("a coupling must act on at least one site.")
        if len(set(sites)) != len(sites):
            raise ValueError("a coupling must name every site at most once.")
        if min(sites) < 0 or max(sites) >= self.lattice.size_of_unit_cell:
            raise ValueError(
                f"Coupling sites {sites} are out of bounds for unit cell size "
                f"{self.lattice.size_of_unit_cell}.")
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

    def _translation_perm(self, t: tuple[int, ...]) -> Permutation:
        '''Site permutation of the translation *t*.'''
        perm = Permutation(np.arange(self.lattice.size_of_unit_cell))
        for i, ti in enumerate(t):
            if ti:
                perm = perm * (self._elem_tr_perms[i] ** ti)
        return perm

    def _permutation(self, t: tuple[int, ...], r_idx: int) -> Permutation:
        '''The site permutation of the lattice-group element ``(t, r)``, ``U_t U_r``.'''
        return self._translation_perm(t) * self.hilbert[r_idx].site

    # ── Two-step projection ────────────────────────────────────────────────

    def little_group(self, k: tuple[int, ...]) -> tuple[Subgroup, list[int]]:
        '''
        Little group of the momentum label *k*, plus one representative per coset.

        The subgroup is read from the point group's own element indices: the
        operations that leave *k* fixed are a subgroup of the integer group, and
        the cosets are right cosets of that subgroup in the parent's table.

        Args:
            k: momentum label, an integer tuple.
        Returns:
            ``(G_k, coset_reps)``: the subgroup of the point group that leaves
            *k* invariant, and the parent element of one representative of every
            *right* coset ``G_k \\ G_pt``.
        '''
        key = tuple(k)
        if key in self._little_cache:
            return self._little_cache[key]
        operations = list(self.point_group)
        group = self.point_group.group
        preserving = [position for position, op in enumerate(operations)
                      if preserves_momentum(op, k, self.lattice.supercell_vectors,
                                            self.lattice.Nvec)]
        subgroup, embedding = group.subgroup(preserving)
        cosets = group.right_coset_representatives(preserving)
        if len(preserving) == len(operations):
            little = self.point_group
        elif len(preserving) == 1:
            little = TrivialGroup()
        else:
            little = _twod.group_of_subgroup(
                subgroup, [operations[position] for position in preserving])
        result = (Subgroup(little, embedding), cosets)
        self._little_cache[key] = result
        return result

    def _little_cocycle(self, little: Subgroup, k: tuple[int, ...]
                        ) -> tuple[NDArray[np.int64], int]:
        '''
        The 2-cocycle of the little group at *k* induced by the affine translations.

        The quotient group is the point group; the affine element of a quotient
        element is its rotation plus a fractional translation.  The product of
        two affine elements has the translation ``t_g + R_g t_h``, which differs
        from the translation ``t_{gh}`` of the product element by a lattice
        translation ``delta``.  The momentum character of that lattice
        translation is the cocycle
        ``omega(g, h) = chi_k(delta)`` of the projective representation of the
        little group.

        Args:
            little: the little group at *k*, with the parent element of every
                member.
            k: the momentum label.
        Returns:
            ``(exponents, modulus)``: the integer exponents of the cocycle,
            ``omega(g, h) = exp(2 pi i exponents[i, j] / modulus)``, and the
            modulus.
        '''
        group = self.point_group.group
        operations = list(self.point_group)
        elements = [int(element) for element in little.embedding]
        modulus = int(np.lcm.reduce(self.lattice.Nvec))
        inverse = np.linalg.inv(self.lattice.cell_vectors)
        exponents = np.zeros((len(elements), len(elements)), dtype=int)
        for first, member in enumerate(elements):
            for second, other in enumerate(elements):
                delta = (self.point_translations[member]
                         + operations[member] @ self.point_translations[other]
                         - self.point_translations[group.multiply(member, other)])
                cell = np.rint(delta @ inverse).astype(int)
                exponent = sum(int(k[axis]) * int(cell[axis])
                               * (modulus // int(self.lattice.Nvec[axis]))
                               for axis in range(self.spatial_dim))
                exponents[first, second] = exponent % modulus
        return exponents, modulus

    def _spin_flip_action(self) -> MonomialAction:
        '''
        The spin flip on the computational basis: ``σ_i -> d-1-σ_i`` on every site.

        It is a local action only -- the sites do not move -- so it is the same
        monomial action for every species.

        Returns:
            The monomial action of the spin flip.
        '''
        flip = (np.array([self.physical_dim - 1 - i
                          for i in range(self.physical_dim)]),
                np.ones(self.physical_dim, dtype=complex))
        sites = self.lattice.size_of_unit_cell
        return MonomialAction(Permutation(np.arange(sites)), [flip] * sites)

    def build_sectors(self, sztot: Optional[int] = None,
                      spin_flip: bool = False
                      ) -> dict[SectorKey, Sector]:
        '''
        Full symmetry-resolved decomposition of the Hamiltonian.

        The Hamiltonian is built from coupling seeds, so it commutes with the
        declared lattice group by construction (the constructor checks that the
        group action is a representation).  For every momentum k the little
        group G_k acts on the momentum-adapted basis by phased permutations;
        projecting onto its irreps α and (optionally) onto the spin-flip parity
        s gives orthonormal bases of the sectors ``(k, α[, s])`` and the
        Hamiltonian blocks in those bases.  The work is done by the kernel
        through :mod:`kernel`.

        Args:
            sztot: If given, work in the sector ``sum(state) == sztot``.
            spin_flip: If True, also resolve the spin-flip parity
                ``F: σ_i → d-1-σ_i``.
        Returns:
            A dict keyed by ``(k, alpha, s)`` — ``alpha`` is the little-group
            irrep and ``s`` is None when *spin_flip* is False — of
            :class:`Sector` objects holding the basis and the block Hamiltonian,
            both sparse.
        Raises:
            ValueError: if the Hamiltonian is not Hermitian, if *spin_flip* is
                asked for a charge sector that the spin flip does not map onto
                itself, or if the spin flip does not commute with the Hamiltonian
                or with the lattice group.
        '''
        self._check_hermitian()
        self._check_spin_flip(sztot, spin_flip)
        built = kernel.sectors(self, sztot, spin_flip)
        return {key: Sector(key=key, basis=basis, hamiltonian=block)
                for key, (basis, block) in built.items()}

    def spectra(self, sztot: Optional[int] = None, count: int = 5,
                spin_flip: bool = False, cache: bool = True
                ) -> dict[SectorKey, NDArray[np.float64]]:
        '''
        Lowest levels of every sector.

        Args:
            sztot: If given, work in the sector ``sum(state) == sztot``.
            count: how many values per sector.  The recurrence resolves one copy of a
                degenerate level per cycle, so a level that appears several times in
                the sector contributes fewer copies than its multiplicity and the
                list may include higher levels to fill ``count``; for the lowest
                level alone this is exact.
            spin_flip: If True, also resolve the spin-flip parity.
            cache: materialize each sector's operator as a sparse block once and
                diagonalize it, or keep it matrix-free and apply the same operator
                step by step.  The flag chooses memory against time, not the
                operator or the result: both paths return the same levels.
        Returns:
            A dict keyed by ``(k, alpha, s)`` of the eigenvalues, ascending.
        Raises:
            ValueError: if the Hamiltonian is not Hermitian, if the spin flip is
                asked for a charge sector it does not preserve, or if it does not
                commute with the Hamiltonian and the lattice group.
        '''
        self._check_hermitian()
        self._check_spin_flip(sztot, spin_flip)
        # the blocks at the momenta of one star are unitarily equivalent, so only
        # the star's representative is solved and its levels are copied; the copy
        # needs the correspondence of the little groups' irreps, which is not the
        # identity of their labels (B1 at one momentum can be B2 at another).  A
        # non-symmorphic group has projective little groups, whose characters pick
        # up a phase under the conjugation; those models solve every momentum.
        if np.any(self.point_translations):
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
            for image in _star(self, k):
                image = tuple(image)
                if image == k:
                    continue
                irrep = self._irrep_in_star(k, image, key[1])
                levels[(image, irrep, key[2])] = values
        return levels

    def star_representatives(self) -> dict[tuple[int, ...], tuple[int, ...]]:
        '''
        One representative of every momentum star, for every momentum.

        Returns:
            A dict from a momentum label to the smallest label of its star.
        '''
        return {tuple(k): tuple(min(_star(self, k))) for k in self.tr_group.all_momenta()}

    def _irrep_in_star(self, representative: tuple[int, ...], k: tuple[int, ...],
                       irrep: str) -> str:
        '''
        The label at *k* of the irrep that *irrep* induces at the star's representative.

        The little groups at *k* and at its representative are conjugate
        subgroups, and their irreps correspond by conjugating the character.  The
        labels of a dihedral group depend on the orientation, so the
        correspondence is read off the numeric tables instead of assumed: B1 at
        one momentum can be B2 at another.

        Args:
            representative: the star's representative momentum label.
            k: a momentum label in the star of *representative*.
            irrep: a label of an irrep of the little group at *representative*.
        Returns:
            The label of the corresponding irrep of the little group at *k*.
        Raises:
            ValueError: if no point-group operation carries *representative* to
                *k*, or if the conjugated character matches no irrep.
        '''
        vectors = self.lattice.supercell_vectors
        Nvec = self.lattice.Nvec
        rotation = None
        for position, op in enumerate(self.point_group):
            image = tuple(int(x) for x in
                          (label_action(op, vectors).T @ np.asarray(representative)) % Nvec)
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
        wanted = [source.character_at(irrep, source_position[element])
                  for element in conjugated]
        for label in target.all_irrps():
            values = [target.character_at(label, index) for index in range(len(target))]
            if np.allclose(values, wanted, atol=1e-6):
                return label
        raise ValueError(f"the irrep {irrep!r} of the little group at {representative} "
                         f"has no image at {k}")

    def sector_specs(self, sztot: Optional[int] = None, spin_flip: bool = False
                     ) -> Iterator[SectorSpec]:
        '''
        Every candidate sector of the charge sector, with its character.

        The list is the group-level list ``(k, alpha)`` over every momentum and
        every little-group irrep; which of them have a non-empty adapted basis is
        decided by the projection, so some entries may describe a zero-dimensional
        block.  The kernel skips those.

        Args:
            sztot: If given, work in the sector ``sum(state) == sztot``.
            spin_flip: if True, each sector is split by the parity of the spin flip,
                which has to commute with the whole group.
        Yields:
            A :class:`SectorSpec` per candidate sector.  With *spin_flip* the
            characters are those of the product group ``G_latt x Z_2``: the array
            is doubled and the parity is in the key.
        Raises:
            ValueError: if *spin_flip* is asked for a charge sector the spin flip
                does not preserve, or if the spin flip does not commute with the
                Hamiltonian and the group.
        '''
        self._check_spin_flip(sztot, spin_flip)
        yield from self._iter_sector_specs(spin_flip, one_per_star=False)

    def _iter_sector_specs(self, spin_flip: bool, one_per_star: bool) -> Iterator[SectorSpec]:
        '''The sector records of :meth:`sector_specs`, from one computation.'''
        rotations = list(self.point_group)
        for k in self.tr_group.all_momenta():
            if one_per_star and tuple(k) != tuple(min(_star(self, k))):
                continue                      # one momentum per star
            little, cosets = self.little_group(k)
            if np.any(self.point_translations):
                exponents, modulus = self._little_cocycle(little, k)
            else:
                exponents, modulus = None, None
            if exponents is not None and np.any(exponents):
                # the little group's representations are projective: their table
                # comes from the central extension of the cocycle
                table = little.group.group.projective_character_table(exponents, modulus)
                labels = list(table)
            else:
                table = None
                labels = little.all_irrps()
            translations = np.array(
                [self.tr_group.character(k, t) for t in self.tr_group], dtype=complex)
            for alpha in labels:
                if table is None:
                    little_characters = np.array(
                        [little.character_at(alpha, element)
                         for element in range(len(little))], dtype=complex)
                    little_row = np.asarray(little.irrep_row(alpha), dtype=complex)
                else:
                    # no row construction for a projective irrep: the character
                    # projects onto the whole isotypic component
                    little_characters = np.asarray(table[alpha], dtype=complex)
                    little_row = little_characters
                characters = self._induced_character(k, cosets, little, rotations,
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

    def _induced_character(self, k, cosets, little, rotations,
                           little_characters) -> NDArray[np.complex128]:
        '''
        The induced character of one ``(k, alpha)`` on the lattice group.

        ``chi(t, r) = sum_{gamma in G_pt / G_k} chi_k(gamma t) chi_alpha(gamma r gamma^-1)``.
        Everything is an integer element of the point group: the coset
        representatives, the conjugation ``gamma r gamma^-1`` and the little
        group's element that it has to be.  The matrices are needed only to move
        the momentum label, ``chi_k(gamma t)``, through
        :func:`label_action`; the momentum character itself is evaluated on the
        integer label, so there is one definition of ``chi_k`` in the package.

        Args:
            k: the momentum label.
            cosets: one parent element per right coset ``G_k \\ G_pt``.
            little: the little group, whose element ``i`` is the parent's element
                ``little_elements[i]``.
            rotations: the point group's operations, in element order.
            little_characters: ``chi_alpha`` on the little group's elements, one
                entry per subgroup element; for a non-symmorphic group these are
                the projective characters of the cocycle.
        Returns:
            The character on every element of the lattice group, indexed by
            ``translation * |G_pt| + rotation``.
        '''
        group = self.point_group.group
        operations = list(self.point_group)
        little_elements = [int(element) for element in little.embedding]
        position = {element: index for index, element in enumerate(little_elements)}
        n_rotations = len(rotations)
        Nvec = self.lattice.Nvec
        characters = np.zeros(len(self.tr_group) * n_rotations, dtype=complex)
        for i, t in enumerate(self.tr_group):
            t_array = np.asarray(t)
            for j in range(n_rotations):
                value = 0j
                for gamma in cosets:
                    M = label_action(operations[gamma], self.lattice.supercell_vectors)
                    moved = tuple(int(x) % int(n) for x, n in zip(M @ t_array, Nvec))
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
        '''
        The induced character of every sector of the lattice group.

        A sector is a pair ``(k, α)``: a momentum carried by the translation
        subgroup and an irreducible representation of its little group.  The
        representation of the lattice group ``G_latt = G_tr ⋊ G_pt`` that it induces
        has the character

            χ_{k,α}(t, r) = Σ_{γ ∈ G_pt / G_k} χ_k(γ t) χ̃_α(γ r γ^{-1}),

        with ``χ̃_α`` the character of the little group extended by zero outside it
        and ``γ`` running over a transversal of ``G_k`` in the point group.  Only one
        momentum per star is listed, because ``k`` and ``R k`` induce equivalent
        representations.

        The elements are enumerated as ``(t, r)`` with ``t`` over the translations
        and ``r`` over the point group, so the array is indexed by
        ``translation * |G_pt| + rotation``.

        Args:
            one_per_star: list one momentum per star, or every momentum.
        Returns:
            A dict from ``(k, α)`` to ``(dimension, characters)``, where the
            dimension is ``|G_pt / G_k| d_α`` -- the character of the identity -- and
            the characters have one entry per element of the lattice group.
        '''
        return {spec.key[:2]: (spec.irrep_dim, spec.characters)
                for spec in self._iter_sector_specs(False, one_per_star)}

    def _check_hermitian(self) -> None:
        '''
        Check that the couplings give a Hermitian operator.

        The sector decomposition and the solvers assume ``H = H^dagger``; a term
        added without its conjugate would otherwise be diagonalized as if it were
        Hermitian and return the spectrum of a different operator.  The test is on
        the terms: a Hermitian operator is the sum of terms whose multiset is
        invariant under the dagger, so every term must have its conjugate with the
        conjugate coefficient among the terms of the model.

        Raises:
            ValueError: if a term's Hermitian conjugate is not a term of the model.
        '''
        terms = Counter()
        daggers = Counter()
        for coupling in self.couplings:
            for term in coupling.terms:
                terms[self._term_key(self._canonical_term(coupling.sites, term))] += 1
                daggers[self._term_key(self._canonical_term(
                    coupling.sites, [op.conj().T for op in term]))] += 1
        if terms != daggers:
            raise ValueError(
                "the Hamiltonian is not Hermitian: the terms and their Hermitian "
                "conjugates do not match.  Every term needs its conjugate, with the "
                "conjugate coefficient, for the decomposition to diagonalize this "
                "model.")

    def _check_spin_flip(self, sztot, spin_flip: bool) -> None:
        '''Refuse a spin-flip parity the charge sector or the Hamiltonian breaks.'''
        self._check_spin_flip_sector(sztot, spin_flip)
        if spin_flip:
            self._check_spin_flip_symmetry()

    def _extended_actions(self) -> tuple[FiniteGroup, list[MonomialAction]]:
        '''
        The point group extended by the spin flip, and its Hilbert actions.

        The spin flip has to commute with the point group (the check that reads
        this is what establishes it), so the acting group is the direct product
        ``G_pt x Z_2``.  Its element ``(g, s)`` acts as ``F^s U_g``: the site
        permutation is the one of ``g``, and the local monomial is the one of
        ``g`` followed by the flip.  The group's element ``s * |G_pt| + g`` is
        ``(g, s)``.

        Returns:
            ``(group, actions)``: the extended group, and one monomial action
            per element.
        '''
        if self._extended is not None:
            return self._extended
        base = self.point_group.group
        flip = self._spin_flip_action()
        sites = len(flip.local)

        def multiply(first, second):
            return (base.multiply(first[0], second[0]), (first[1] + second[1]) % 2)

        elements = [(element, parity) for parity in (0, 1)
                    for element in range(base.order)]
        group, _ = group_from_elements(elements, multiply, lambda element: element)
        actions: list[MonomialAction] = []
        for parity in (0, 1):
            for element in range(base.order):
                base_action = self.hilbert[self._representative[element]]
                if parity == 0:
                    actions.append(base_action)
                    continue
                local = [self._compose_local(flip.local[site],
                                             base_action.local[site])
                         for site in range(sites)]
                actions.append(MonomialAction(base_action.site, local))
        self._extended = (group, actions)
        return self._extended

    def _check_spin_flip_symmetry(self) -> None:
        '''
        Check that the spin flip commutes with the Hamiltonian and the group.

        The spin flip is not part of the space group, so unlike the space-group
        invariance its commutation is not automatic.  It is checked once before
        the parity sectors are built.

        Raises:
            ValueError: if the Hamiltonian or a point-group action does not
                commute with the spin flip.
        '''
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
                "The spin flip does not commute with the Hamiltonian: resolving the "
                "spin-flip parity would project onto subspaces the Hamiltonian maps "
                "out of.  Drop spin_flip=True or remove the spin-flip-odd terms.")
        # F is an element of G x Z_2: the one realization check covers F^2 = 1 and
        # the commutation of F with every point-group element
        group, actions = self._extended_actions()
        self._check_actions(group, actions,
                            what="the spin flip together with the point-group action",
                            site_shift=self._extended_section_shift)

    def _check_spin_flip_sector(self, sztot, spin_flip: bool) -> None:
        '''
        Refuse the spin flip in a charge sector it does not preserve.

        The local spin flip sends local state ``i`` to ``d-1-i``; it preserves the
        charge when ``q_i + q_{d-1-i}`` is the same constant ``C`` for every
        ``i``, in which case it maps ``sum(state) == sztot`` onto
        ``L*C - sztot``.

        Args:
            sztot: the charge sector, or None for the whole space.
            spin_flip: whether the spin-flip parity is being resolved.
        Raises:
            ValueError: if the charge assignment is not symmetric under the spin
                flip, or if the sector is not self-conjugate.
        '''
        if not spin_flip or sztot is None:
            return
        dim = self.physical_dim
        pair_sums = {self.local_charge[i] + self.local_charge[dim - 1 - i]
                     for i in range(dim)}
        if len(pair_sums) != 1:
            raise ValueError(
                "The local spin flip i -> d-1-i does not preserve the charge: "
                "local_charge[i] + local_charge[d-1-i] is not constant.  A parity "
                "sector needs a charge assignment the spin flip maps onto itself.")
        total = self.lattice.size_of_unit_cell * pair_sums.pop()
        if 2 * sztot != total:
            raise ValueError(
                f"The spin flip maps sum(state) == sztot onto {total} - sztot; it is a "
                "symmetry of a single sector only when sztot is self-conjugate.")

    def _action_for(self, element) -> MonomialAction:
        '''
        Action on the computational basis of one point-group element.

        The first group element that acts the same way on this lattice keeps the
        action; every later element with the same permutation and local action
        points at it.

        Args:
            element: an element index of ``self.point_group``, or an operation
                matrix (which is looked up in the group).
        Returns:
            The corresponding monomial action.
        Raises:
            ValueError: if the element is not part of the model's group.
        '''
        position = (int(element) if isinstance(element, (int, np.integer))
                    else self.point_group.index(element))
        return self.hilbert[self._representative[position]]

class Coupling:
    '''
    Class representing a coupling (interaction term) in the lattice.

    A ``Coupling`` stores one or more products of local operators acting on
    specific sites.  Each product is called a *term*.

    For example, the Heisenberg XX+YY+ZZ coupling on bond (0,1) is::

        Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z))

    Individual terms on the same sites can be added::

        Coupling(2, (0, 1), (X, X)) + Coupling(2, (0, 1), (Y, Y))
    '''

    def __init__(self,
                 phys_dim: int,
                 sites: tuple[int, ...],
                 *terms: tuple[np.ndarray, ...]):
        '''
        Initialize a Coupling object.

        Args:
            phys_dim: The local Hilbert space dimension (e.g. 2 for spin-½).
            sites: Indices of the sites the operators act on.
            *terms: One or more tuples of operators, each of length
                    ``len(sites)``.  Every operator must be a
                    ``(phys_dim, phys_dim)`` array.

        Raises:
            ValueError: if no terms are given, or if the number of operators
                        in a term does not match the number of sites, or if
                        an operator has the wrong shape.
        '''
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
                        f"All operators must have shape ({phys_dim}, {phys_dim}), "
                        f"got {op.shape}."
                    )

        self.phys_dim = phys_dim
        self.sites = sites
        self.terms: list[tuple[np.ndarray, ...]] = list(terms)

    # ── coupling_pair ─────────────────────────────────────────────────────

    def coupling_pair(self,
                      state: tuple[int, ...]
                      ) -> dict[tuple[int, ...], complex]:
        '''
        Apply the coupling to a basis state.

        For each term in the coupling, this computes every basis state
        reachable from *state* and the corresponding coefficient (matrix
        element).  Coefficients for the same final state are summed, so the
        result is always in simplest form.

        Args:
            state: A tuple of integers representing the initial basis state.
                   Its length must equal the total number of sites in the
                   system.

        Returns:
            A dict mapping each reachable basis state to its coefficient.

        Example:
            >>> X = np.array([[0, 1], [1, 0]])
            >>> Y = np.array([[0, -1j], [1j, 0]])
            >>> Z = np.array([[1, 0], [0, -1]])

            >>> zz = Coupling(2, (0, 1), (Z, Z))
            >>> zz.coupling_pair((0, 1))
            {(0, 1): (-1+0j)}

            >>> xx = Coupling(2, (0, 1), (X, X))
            >>> xx.coupling_pair((0, 1, 1)) # does not act on site 2
            {(1, 0, 1): (1+0j)}

            >>> heis = Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z))
            >>> heis.coupling_pair((0, 0))
            {(0, 0): (1+0j)}
        '''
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
        '''
        Add two couplings.  The two couplings must act on the same sites
        and have the same ``phys_dim``.
        '''
        if not isinstance(other, Coupling):
            return NotImplemented
        if self.sites != other.sites:
            raise ValueError(
                f"Cannot add couplings on different sites: "
                f"{self.sites} vs {other.sites}"
            )
        if self.phys_dim != other.phys_dim:
            raise ValueError(
                f"Cannot add couplings with different phys_dim: "
                f"{self.phys_dim} vs {other.phys_dim}"
            )
        return Coupling(self.phys_dim, self.sites, *self.terms, *other.terms)


    def __repr__(self) -> str:
        n_terms = len(self.terms)
        sites_str = str(self.sites)
        return (f"Coupling(phys_dim={self.phys_dim}, sites={sites_str}, "
                f"terms={n_terms})")

def _star(model: 'Model', k: tuple) -> set:
    '''
    The momenta equivalent to *k* under the point group.

    Args:
        model: the model.
        k: a momentum label.
    Returns:
        The set of momentum labels in the star of *k*.
    '''
    return {tuple((label_action(op, model.supercell_vectors).T @ np.array(k)) % model.Nvec)
            for op in model.point_group}
