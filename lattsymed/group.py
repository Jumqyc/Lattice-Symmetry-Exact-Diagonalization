'''Finite groups as integer multiplication tables: conjugacy classes and numeric character tables, including the projective tables of a 2-cocycle, and the subgroup and coset operations the decomposition needs.'''

from typing import Callable, Sequence

import numpy as np

# the tolerance the numeric character table is checked against
_CHARACTER_TOL = 1e-6


def _multiply_table(elements: Sequence[object],
                    multiply: Callable[[object, object], object],
                    key: Callable[[object], object]) -> np.ndarray:
    '''The multiplication table of a list of concrete elements, indexed by a rounding-insensitive key.'''
    index: dict[object, int] = {}
    for position, element in enumerate(elements):
        token = key(element)
        if token in index:
            raise ValueError(f"the element {position} repeats the element {index[token]}")
        index[token] = position
    table = np.empty((len(elements), len(elements)), dtype=int)
    for i, first in enumerate(elements):
        for j, second in enumerate(elements):
            token = key(multiply(first, second))
            if token not in index:
                raise ValueError(
                    f"the list of elements is not closed: the product of the elements {i} and {j} is not in it")
            table[i, j] = index[token]
    return table


def _clean(values: np.ndarray) -> np.ndarray:
    '''Snap character values that are within rounding error of 0, an integer or a Gaussian integer to the exact value, so a zero stays exactly zero.'''
    cleaned = np.array(values, dtype=complex)
    cleaned[np.abs(cleaned) < 1e-12] = 0.0
    real = np.real(cleaned)
    integer = (np.abs(np.imag(cleaned)) < 1e-12) & (np.abs(real - np.round(real)) < 1e-12)
    cleaned[integer] = np.round(real[integer])
    return cleaned


class FiniteGroup:
    '''A finite group with elements ``0 .. n-1``: the multiplication table, the conjugacy classes, the ordinary and projective character tables, and the subgroup and coset operations.'''

    def __init__(self, table: np.ndarray):
        '''Build the group from its multiplication table. Args: table -- ``(n, n)`` integer array with ``table[i, j]`` the element ``i * j``. Raises: ValueError if the table is not associative, has no identity, or misses an inverse.'''
        self._table = np.asarray(table, dtype=int)
        self._check_table()
        self._order = self._table.shape[0]
        self._identity = self._find_identity()
        self._inverse = np.array([self._find_inverse(i) for i in range(self._order)])
        self._classes: list[list[int]] | None = None
        self._class_of: np.ndarray | None = None
        self._characters: dict[str, np.ndarray] | None = None

    # ── validation ──────────────────────────────────────────────────────────

    def _check_table(self) -> None:
        '''Raise unless the array is the multiplication table of a group.'''
        table = self._table
        if table.ndim != 2 or table.shape[0] != table.shape[1] or table.shape[0] == 0:
            raise ValueError(f"the multiplication table must be square and non-empty, got shape {table.shape}")
        order = table.shape[0]
        expected = np.arange(order)
        for row in range(order):
            if not np.array_equal(np.sort(table[row]), expected):
                raise ValueError(f"row {row} of the table is not a permutation of the elements: it is not the table of a group")
            if not np.array_equal(np.sort(table[:, row]), expected):
                raise ValueError(f"column {row} of the table is not a permutation of the elements: it is not the table of a group")
        for i in range(order):
            for j in range(order):
                if not np.array_equal(table[table[i, j]], table[i][table[j]]):
                    raise ValueError(
                        f"the multiplication is not associative at ({i}, {j}): the table is not the table of a group")

    def _find_identity(self) -> int:
        '''The element that multiplies every element to itself.'''
        order = self._order
        for element in range(order):
            if np.array_equal(self._table[element], np.arange(order)) and \
                    np.array_equal(self._table[:, element], np.arange(order)):
                return element
        raise ValueError("the table has no identity element: it is not the table of a group")

    def _find_inverse(self, element: int) -> int:
        '''The inverse of every element, in element order.'''
        for candidate in range(self._order):
            if self._table[element, candidate] == self._identity and \
                    self._table[candidate, element] == self._identity:
                return candidate
        raise ValueError(f"the element {element} has no inverse: the table is not the table of a group")

    # ── the group ───────────────────────────────────────────────────────────

    @property
    def order(self) -> int:
        '''The order of the group.'''
        return self._order

    @property
    def identity(self) -> int:
        '''The identity element.'''
        return self._identity

    def multiply(self, first: int, second: int) -> int:
        '''The product as an integer element. Args: first, second -- element indices in ``0 .. n-1``. Returns: the index of ``first * second``.'''
        return int(self._table[first, second])

    def inverse(self, element: int) -> int:
        '''The inverse of one element. Args: element -- element index. Returns: the index of the inverse.'''
        return int(self._inverse[element])

    def classes(self) -> list[list[int]]:
        '''The conjugacy classes, the identity's class first. Returns: list of lists of element indices.'''
        if self._classes is None:
            order = self._order
            seen = np.zeros(order, dtype=bool)
            classes: list[list[int]] = []
            for element in range(order):
                if seen[element]:
                    continue
                orbit = {int(self._table[self._table[conjugator, element],
                                         self._inverse[conjugator]])
                         for conjugator in range(order)}
                members = sorted(orbit)
                for member in members:
                    seen[member] = True
                classes.append(members)
            identity_class = next(k for k, members in enumerate(classes)
                                  if self._identity in members)
            classes[0], classes[identity_class] = classes[identity_class], classes[0]
            self._classes = classes
            self._class_of = np.empty(order, dtype=int)
            for k, members in enumerate(classes):
                self._class_of[members] = k
        return self._classes

    def class_of(self) -> np.ndarray:
        '''The class of every element. Returns: integer array of length ``n``.'''
        if self._class_of is None:
            self.classes()
        return self._class_of

    def class_sizes(self) -> np.ndarray:
        '''The size of every conjugacy class. Returns: integer array, one entry per class.'''
        return np.array([len(members) for members in self.classes()], dtype=int)

    # ── the character table ─────────────────────────────────────────────────

    def character_table(self) -> dict[str, np.ndarray]:
        '''The ordinary character table. Returns: dict from the canonical label to a complex array of length ``n``, the character at every element.'''
        if self._characters is None:
            self._characters = self._compute_characters()
        return self._characters

    def irrep_labels(self) -> list[str]:
        '''The canonical irrep labels, in the table's order.'''
        return list(self.character_table())

    def irrep_dim(self, label: str) -> int:
        '''The dimension of one irrep: its character at the identity.'''
        characters = self.character_table()
        if label not in characters:
            raise ValueError(f"unknown irreducible representation {label!r}; the labels are {list(characters)}")
        return int(round(float(np.real(characters[label][self._identity]))))

    def character(self, label: str, element: int) -> complex:
        '''The character of one irrep at one element.'''
        characters = self.character_table()
        if label not in characters:
            raise ValueError(f"unknown irreducible representation {label!r}; the labels are {list(characters)}")
        return complex(characters[label][element])

    def _compute_characters(self) -> dict[str, np.ndarray]:
        '''The character table from the class multiplication constants: class sums are diagonalised and the dimension is fixed by the orthogonality relation.'''
        order = self._order
        classes = self.classes()
        class_of = self.class_of()
        sizes = self.class_sizes()
        count = len(classes)
        if count == 1:
            return {'0': np.ones(order, dtype=complex)}

        # structure[i][j][k] = number of pairs (x, y) in class i x class j with
        # x y equal to a fixed element of class k
        structure = np.zeros((count, count, count), dtype=float)
        for i, members in enumerate(classes):
            counts = np.zeros((count, count), dtype=float)
            for x in members:
                for y in range(order):
                    counts[class_of[y], class_of[self._table[x, y]]] += 1.0
            structure[i] = counts / sizes[np.newaxis, :]
        # matrices[i][k, j] is the number of pairs (x, y) in class i x class j
        # whose product is a fixed element of class k: multiplying by the class
        # sum C_i in the class algebra, written in the basis {C_k}
        matrices = np.transpose(structure, (0, 2, 1))

        rng = np.random.default_rng(0x1A77)
        for _ in range(16):
            weights = rng.standard_normal(count)
            combined = np.tensordot(weights, matrices, axes=1)
            _, vectors = np.linalg.eig(combined)
            eigenvalues = np.empty((count, count), dtype=complex)
            consistent = True
            for column in range(count):
                vector = vectors[:, column]
                denominator = np.vdot(vector, vector)
                for i in range(count):
                    eigenvalue = np.vdot(vector, matrices[i] @ vector) / denominator
                    eigenvalues[column, i] = eigenvalue
                    if not np.allclose(matrices[i] @ vector, eigenvalue * vector,
                                       atol=1e-7):
                        consistent = False
                        break
                if not consistent:
                    break
            if consistent:
                break
        else:
            raise RuntimeError("the character table did not separate: no random combination of the class sums has one eigenvector per irrep")

        # one irrep per distinct eigenvalue vector; the multiplicity of an irrep in
        # the regular representation makes the same vector appear d^2 times
        irreps: list[np.ndarray] = []
        for row in eigenvalues:
            if not any(np.allclose(row, known, atol=1e-6) for known in irreps):
                irreps.append(row)
        if len(irreps) != count:
            raise RuntimeError(f"the class algebra gave {len(irreps)} irreps for {count} classes: the numeric character table is inconsistent")

        rows: list[tuple[int, np.ndarray]] = []
        for eigenvalue in irreps:
            norm = float(np.sum(np.abs(eigenvalue) ** 2 / sizes))
            dimension = np.sqrt(order / norm)
            rounded = int(round(dimension))
            if abs(dimension - rounded) > 1e-5:
                raise RuntimeError(f"the irrep dimension came out as {dimension}, not an integer: the numeric character table is inconsistent")
            characters = _clean(eigenvalue * rounded / sizes)
            if abs(characters[0] - rounded) > 1e-5:
                raise RuntimeError("an irrep's character at the identity is not its dimension: the numeric character table is inconsistent")
            rows.append((rounded, characters))
        rows.sort(key=lambda item: (item[0],
                                    tuple(np.round(np.real(item[1]), 6)),
                                    tuple(np.round(np.imag(item[1]), 6))))

        # the orthogonality relations are the check on the whole table
        for a, (first_dimension, first) in enumerate(rows):
            for b, (second_dimension, second) in enumerate(rows):
                overlap = np.sum(sizes * first * np.conj(second))
                expected = order if a == b else 0.0
                if abs(overlap - expected) > _CHARACTER_TOL * order:
                    raise RuntimeError(
                        "the numeric character table does not obey the orthogonality "
                        f"relations at the irreps {a} and {b}")

        table: dict[str, np.ndarray] = {}
        for index, (_, characters) in enumerate(rows):
            per_element = np.empty(order, dtype=complex)
            for k, members in enumerate(classes):
                per_element[members] = characters[k]
            table[str(index)] = per_element
        return table

    def projective_character_table(self, exponents: np.ndarray,
                                   order: int) -> dict[str, np.ndarray]:
        '''The projective character table of ``omega(g, h) = exp(2*pi*i*exponents[g, h]/order)``, read off the central extension. Args: exponents -- ``(n, n)`` integer array, entry ``[g, h]`` the exponent of the cocycle modulo *order*; order -- a multiple of the order of the cocycle's values. Returns: dict from the canonical label to the projective character at every element; the trivial cocycle gives the ordinary table. Raises: ValueError if the shape is wrong or the exponents are not a cocycle.'''
        extension, central, exact = FiniteGroup.central_extension(self, exponents, order)
        table = extension.character_table()
        generator = np.exp(2j * np.pi / exact)
        rows: list[tuple[int, np.ndarray]] = []
        for characters in table.values():
            dimension = int(round(float(np.real(characters[extension.identity]))))
            if abs(complex(characters[central]) - dimension * generator) > 1e-6:
                continue
            rows.append((dimension, np.array([characters[element * exact]
                                              for element in range(self._order)],
                                             dtype=complex)))
        if sum(dimension * dimension for dimension, _ in rows) != self._order:
            raise RuntimeError("the central extension did not give the projective table: the cocycle's exact order is not the one of its values")
        rows.sort(key=lambda item: (item[0],
                                    tuple(np.round(np.real(item[1]), 6)),
                                    tuple(np.round(np.imag(item[1]), 6))))
        return {str(index): row for index, (_, row) in enumerate(rows)}

    # ── subgroups ───────────────────────────────────────────────────────────

    def right_coset_representatives(self, elements: Sequence[int]) -> list[int]:
        '''One element per right coset of a subgroup. Args: elements -- the subgroup's element indices, in the subgroup's order. Returns: one parent element per coset ``H g``, in parent element order.'''
        self.subgroup(elements)                     # validates the subgroup
        members = [int(element) for element in elements]
        seen: set[frozenset[int]] = set()
        representatives: list[int] = []
        for element in range(self._order):
            coset = frozenset(self.multiply(member, element) for member in members)
            if coset not in seen:
                seen.add(coset)
                representatives.append(element)
        return representatives

    def subgroup(self, elements: Sequence[int]) -> tuple['FiniteGroup', np.ndarray]:
        '''The subgroup of a closed set of elements. Args: elements -- element indices that form a subgroup; their order is kept as the subgroup's element order. Returns: ``(subgroup, embedding)`` with ``embedding[i]`` the parent element of the subgroup's element ``i``. Raises: ValueError if the set has no identity or is not closed.'''
        indices = [int(element) for element in elements]
        if len(set(indices)) != len(indices):
            raise ValueError("a subgroup cannot repeat an element")
        if self._identity not in indices:
            raise ValueError("a subgroup has to contain the identity")
        position = {element: index for index, element in enumerate(indices)}
        for first in indices:
            for second in indices:
                product = self.multiply(first, second)
                if product not in position:
                    raise ValueError(f"the set is not closed: {first} * {second} = {product} is not in it")
            if self.inverse(first) not in position:
                raise ValueError(f"the set does not contain the inverse of {first}")
        table = np.array([[position[self.multiply(first, second)] for second in indices]
                          for first in indices], dtype=int)
        return FiniteGroup(table), np.array(indices, dtype=int)

    @staticmethod
    def from_elements(elements: Sequence[object],
                            multiply: Callable[[object, object], object],
                            key: Callable[[object], object]
                            ) -> tuple['FiniteGroup', tuple[object, ...]]:
        '''The group of a closed list of concrete elements. Args: elements -- the concrete elements; multiply -- the composition, ``multiply(a, b)``; key -- a hashable value with ``key(a) == key(b)`` iff ``a == b``. Returns: ``(group, elements)`` with the elements reordered to the group's integer order.'''
        table = _multiply_table(elements, multiply, key)
        return FiniteGroup(table), tuple(elements)

    @staticmethod
    def from_generators(generators: Sequence[object],
                              multiply: Callable[[object, object], object],
                              key: Callable[[object], object]
                              ) -> tuple['FiniteGroup', tuple[object, ...]]:
        '''The group generated by a list of elements, by closure. Args: generators -- the generators; multiply and key as in :meth:`FiniteGroup.from_elements`. Returns: the group.'''
        elements: list[object] = []
        index: dict[object, int] = {}
        queue: list[int] = []

        def add(element: object) -> None:
            token = key(element)
            if token not in index:
                index[token] = len(elements)
                elements.append(element)
                queue.append(index[token])

        for generator in generators:
            add(generator)
        while queue:
            position = queue.pop()
            first = elements[position]
            for second in list(elements):
                add(multiply(first, second))
                add(multiply(second, first))
        return FiniteGroup.from_elements(elements, multiply, key)

    @staticmethod
    def direct_product(first: 'FiniteGroup', second: 'FiniteGroup'
                       ) -> tuple['FiniteGroup', np.ndarray, np.ndarray]:
        '''The direct product. Args: first, second -- the factors. Returns: ``(group, first_index, second_index)``; the product's element ``i*|B| + j`` is ``(i, j)`` and the arrays give the two factor indices.'''
        elements = [(i, j) for i in range(first.order) for j in range(second.order)]

        def multiply(left, right):
            return (first.multiply(left[0], right[0]), second.multiply(left[1], right[1]))

        group, _ = FiniteGroup.from_elements(elements, multiply, lambda element: element)
        first_index = np.repeat(np.arange(first.order), second.order)
        second_index = np.tile(np.arange(second.order), first.order)
        return group, first_index, second_index

    @staticmethod
    def central_extension(group: 'FiniteGroup', exponents: np.ndarray,
                          order: int) -> tuple['FiniteGroup', int, int]:
        '''The central extension of a 2-cocycle. Args: group -- the group the cocycle is on; exponents -- ``(n, n)`` integer array, entry ``[g, h]`` the exponent modulo *order*; order -- a multiple of the order of the cocycle's values. Returns: ``(extension, central, exact)`` with elements ``(g, m)``, the index of the central element ``(e, 1)`` and the exact order of the cocycle's values; a trivial cocycle gives the group back. Raises: ValueError if the exponents are not a cocycle.'''
        from math import gcd

        count = group.order
        exponents = np.asarray(exponents, dtype=int) % order
        if exponents.shape != (count, count):
            raise ValueError(f"the cocycle has to be indexed by the group's elements: expected shape {(count, count)}, got {exponents.shape}")
        # the exact order of the subgroup the cocycle generates
        divisor = order
        for value in exponents.ravel():
            divisor = gcd(divisor, int(value))
        exact = order // divisor
        exponents = (exponents // divisor) % exact
        # the cocycle condition, in the exponents mod exact
        for first in range(count):
            for second in range(count):
                product = group.multiply(first, second)
                for third in range(count):
                    left = (exponents[first, second] + exponents[product, third]) % exact
                    right = (exponents[second, third]
                             + exponents[first, group.multiply(second, third)]) % exact
                    if left != right:
                        raise ValueError(
                            f"the exponents are not a cocycle: at ({first}, {second}, {third}) the two sides differ")

        elements = [(element, phase) for element in range(count) for phase in range(exact)]

        def multiply(left, right):
            return (group.multiply(left[0], right[0]),
                    (left[1] + right[1] + int(exponents[left[0], right[0]])) % exact)

        extension, _ = FiniteGroup.from_elements(elements, multiply, lambda element: element)
        central = group.identity * exact + (1 % exact)
        return extension, central, exact
