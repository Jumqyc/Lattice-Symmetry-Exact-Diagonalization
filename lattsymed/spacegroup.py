'''The lattice group as the extension ``1 -> T -> G_latt -> P -> 1``: the affine section over the point group, its cocycle, the little groups and the momentum labels.'''

import numpy as np
from numpy.typing import NDArray

from .geometry import twod
from .lattice_action import TranslationGroup, label_action
from .representation import PointGroup, Subgroup


class SpaceGroup:
    '''The extension of a point group by the translations. A section lifts each rotation to an affine element, and its failure to be a homomorphism is the cocycle that makes a little group projective.'''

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
        '''The Cartesian difference between the translation of a product of lifts and the translation of the product's lift.'''
        return (self.section[first] + self._operations[first] @ self.section[second]
                - self.section[self.point_group.group.multiply(first, second)])

    def check(self) -> None:
        '''Raise unless every product of two lifts differs from the product's lift by a lattice translation.'''
        group = self.point_group.group
        for first in range(group.order):
            for second in range(group.order):
                delta = self._delta(first, second)
                fraction = delta @ self._inverse
                if not np.allclose(fraction, np.rint(fraction), atol=1e-8):
                    raise ValueError(
                        f"the affine elements do not form a group over the point group: the translations of the product of elements {first} and {second} differ by {delta.round(6).tolist()}, which is not a lattice translation")

    def cocycle(self, first: int, second: int) -> tuple[int, ...]:
        '''The translation ``t_first + R_first t_second - t_first*second`` in cell units. Args: first -- the element applied second; second -- the element applied first. Returns: the translation modulo the supercell, one integer per lattice direction.'''
        return tuple(int(value) % int(size) for value, size in zip(
            np.rint(self._delta(first, second) @ self._inverse).astype(int), self._Nvec))

    def on_labels(self, element: int) -> NDArray[np.int64]:
        '''Integer matrix moving the momentum labels under one element: ``k -> M^T k``. Args: element -- point-group element index. Returns: the integer matrix.'''
        return label_action(self._operations[element], self._supercell_vectors)

    def star(self, k: tuple[int, ...], on_labels=None) -> set[tuple[int, ...]]:
        '''The momenta equivalent to one momentum under the point group. Args: k -- momentum label. Returns: the set of labels in the star.'''
        label = self.on_labels if on_labels is None else on_labels
        return {tuple(int(x) for x in
                      (label(element).T @ np.asarray(k)) % self._Nvec)
                for element in range(len(self._operations))}

    def little_group(self, k: tuple[int, ...],
                     on_labels=None) -> tuple[Subgroup, list[int]]:
        '''The subgroup leaving one momentum invariant, with one representative per right coset. Args: k -- momentum label. Returns: ``(Subgroup, cosets)``.'''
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
            little = PointGroup.trivial()
        else:
            little = twod.group_of_subgroup(
                subgroup, [operations[position] for position in preserving])
        result = (Subgroup(little, embedding), cosets)
        self._little_cache[key] = result
        return result

    def little_cocycle(self, little: Subgroup, k: tuple[int, ...]
                       ) -> tuple[NDArray[np.int64], int]:
        '''The cocycle of the little group: ``omega(g, h) = chi_k(cocycle(g, h))``. Args: little -- the little group at *k*; k -- momentum label. Returns: ``(exponents, modulus)`` with ``omega = exp(2*pi*i*exponents[i, j]/modulus)``.'''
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
