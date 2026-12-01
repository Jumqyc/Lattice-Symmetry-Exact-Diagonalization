'''The lattice group as an extension of the point group by the translations. A space group is a short exact sequence 1 -> T -> G_latt -> P -> 1 with T the lattice translations, P the point group, and a *section* that lifts a rotation R to the affine element x -> R x + t_R. The section is not a homomorphism for a non-symmorphic group: the product of the lifts of g and h is the lift of g h up to a lattice translation, t_g + R_g t_h = t_{g h} + delta(g, h), and delta(g, h) is the 2-cocycle of the extension. For a symmorphic group every t_R is a multiple of a unit-cell vector and the section is a homomorphism; for a glide or a screw the cocycle is nonzero at some pair. The momentum character of delta(g, h) is the factor system of the little group's projective representation, so the section, the little groups and the projective characters all come from the same integer data.'''

import numpy as np
from numpy.typing import NDArray

from .geometry import twod
from .lattice_action import TranslationGroup, label_action
from .representation import PointGroup, Subgroup, trivial_group


class SpaceGroup:
    '''The extension ``1 -> T -> G_latt -> P -> 1`` of one lattice group. The translations are the lattice's, the point group is the quotient, and the section is one affine lift per point-group element. The little groups, the cocycle of the section and the label action all live here, so a model only has to hold this record and its action on the Hilbert space. Args: point_group: the quotient group, with its geometric realization. translations: the lattice's translation group. section: ``(n, d)`` translations in Cartesian coordinates, one per point-group element, reduced to the unit cell; ``None`` is the symmorphic zero section. Raises: ValueError: if the section has the wrong shape, or if the translation of a product differs from the translation of the product element by something that is not a lattice translation.'''

    def __init__(self, point_group: PointGroup, translations: TranslationGroup,
                 section: NDArray[np.float64] | None = None):
        self.point_group = point_group
        self.translations = translations
        dim = translations.cell_vectors.shape[0]
        self.section = (np.zeros((len(point_group), dim), dtype=float)
                        if section is None else np.asarray(section, dtype=float))
        if self.section.shape != (len(point_group), dim):
            raise ValueError(f"the section needs one translation per point-group element: expected shape {(len(point_group), dim)}, got {self.section.shape}")
        self._operations = list(point_group)
        self._inverse = np.linalg.inv(translations.cell_vectors)
        self._Nvec = np.asarray(translations.Nvec, dtype=int)
        self._supercell_vectors = translations.cell_vectors * self._Nvec[:, None]
        self._little_cache: dict[tuple[int, ...], tuple[Subgroup, list[int]]] = {}
        self.check()

    def _delta(self, first: int, second: int) -> np.ndarray:
        '''The Cartesian difference of a product's translation and its lift's.'''
        return (self.section[first] + self._operations[first] @ self.section[second]
                - self.section[self.point_group.group.multiply(first, second)])

    def check(self) -> None:
        '''Check that the section is a section: each product is a lattice shift away. Raises: ValueError: if the translation of the product of two lifts differs from the translation of the product's lift by something that is not a lattice translation.'''
        group = self.point_group.group
        for first in range(group.order):
            for second in range(group.order):
                delta = self._delta(first, second)
                fraction = delta @ self._inverse
                if not np.allclose(fraction, np.rint(fraction), atol=1e-8):
                    raise ValueError(
                        f"the affine elements do not form a group over the point group: the translations of the product of elements {first} and {second} differ by {delta.round(6).tolist()}, which is not a lattice translation")

    def cocycle(self, first: int, second: int) -> tuple[int, ...]:
        '''The lattice translation of the extension's 2-cocycle. Args: first: the element acting second. second: the element acting first. Returns: The translation ``t_first + R_first t_second - t_{first second}`` in cell units, modulo the supercell.'''
        return tuple(int(value) % int(size) for value, size in zip(
            np.rint(self._delta(first, second) @ self._inverse).astype(int), self._Nvec))

    def on_labels(self, element: int) -> NDArray[np.int64]:
        '''The integer matrix that moves a momentum label under one element. Args: element: an element of the point group. Returns: The matrix ``M``; a label ``k`` moves to ``M^T k`` modulo the supercell.'''
        return label_action(self._operations[element], self._supercell_vectors)

    def star(self, k: tuple[int, ...], on_labels=None) -> set[tuple[int, ...]]:
        '''The momenta equivalent to *k* under the point group. Args: k: a momentum label. on_labels: the label action to use; ``None`` is this record's own. Returns: The set of momentum labels in the star of *k*.'''
        label = self.on_labels if on_labels is None else on_labels
        return {tuple(int(x) for x in
                      (label(element).T @ np.asarray(k)) % self._Nvec)
                for element in range(len(self._operations))}

    def little_group(self, k: tuple[int, ...],
                     on_labels=None) -> tuple[Subgroup, list[int]]:
        '''The little group of *k* and one representative per right coset. Args: k: a momentum label. on_labels: the label action to use; ``None`` is this record's own. Returns: ``(G_k, coset_reps)``: the point-group subgroup that leaves *k* invariant, and the parent element of one representative of every right coset ``G_k \\ G_pt``.'''
        key = (tuple(k), on_labels)
        if key in self._little_cache:
            return self._little_cache[key]
        operations = self._operations
        group = self.point_group.group
        label = self.on_labels if on_labels is None else on_labels
        target = np.asarray(k) % self._Nvec
        preserving = [position for position in range(len(operations))
                      if np.array_equal((label(position).T @ np.asarray(k)) % self._Nvec,
                                        target)]
        subgroup, embedding = group.subgroup(preserving)
        cosets = group.right_coset_representatives(preserving)
        if len(preserving) == len(operations):
            little = self.point_group
        elif len(preserving) == 1:
            little = trivial_group()
        else:
            little = twod.group_of_subgroup(
                subgroup, [operations[position] for position in preserving])
        result = (Subgroup(little, embedding), cosets)
        self._little_cache[key] = result
        return result

    def little_cocycle(self, little: Subgroup, k: tuple[int, ...]
                       ) -> tuple[NDArray[np.int64], int]:
        '''The cocycle of the little group induced by the section. The product of the lifts of two little-group elements has the translation of their product up to ``delta``; the momentum character of ``delta`` is the factor system ``omega(g, h) = chi_k(delta(g, h))`` of the projective representation. Args: little: the little group at *k*, with the parent element of every member. k: the momentum label. Returns: ``(exponents, modulus)``: the integer exponents of the cocycle, ``omega(g, h) = exp(2 pi i exponents[i, j] / modulus)``, and the modulus.'''
        elements = [int(element) for element in little.embedding]
        modulus = int(np.lcm.reduce(self._Nvec))
        exponents = np.zeros((len(elements), len(elements)), dtype=int)
        for first, member in enumerate(elements):
            for second, other in enumerate(elements):
                cell = self.cocycle(member, other)
                exponent = sum(int(k[axis]) * int(cell[axis])
                               * (modulus // int(self._Nvec[axis]))
                               for axis in range(len(self._Nvec)))
                exponents[first, second] = exponent % modulus
        return exponents, modulus
