'''Point groups: finite groups realized by 2x2 operations, their irreps named from the geometry (the rotation power and the reflection character).'''

from typing import Iterator, NamedTuple

import numpy as np

from .group import FiniteGroup


# operations of a point group are compared up to this tolerance
_OP_TOL = 1e-8
_OP_TOL_DIGITS = 12


def _op_key(op: np.ndarray) -> tuple[int | float, ...]:
    '''Rounding-insensitive hashable key of a 2x2 operation matrix.'''
    flat: list[int | float] = []
    for x in np.asarray(op, dtype=float).ravel():
        r = round(float(x))
        flat.append(int(r) if abs(x - r) < _OP_TOL
                    else round(float(x), _OP_TOL_DIGITS))
    return tuple(flat)


class PointGroup:
    '''A finite group realized by 2x2 orthogonal operations, with the irreps named after the rotation power and the reflection character.'''

    #: a named group may rename the labels of its table; empty means it does not
    _labels: dict[str, str] = {}
    #: what kind of group this is, for equality; a cyclic group is never dihedral
    _kind = 'point'

    def __init__(self, operations: list[np.ndarray], group: FiniteGroup | None = None):
        '''Validate the operations and name the character table. Args: operations -- the 2x2 operations of the group, distinct, closed and containing the identity; group -- the multiplication table, when it is already known, otherwise read off the operations. Raises: ValueError if an operation is not a 2x2 orthogonal matrix, if the list repeats an operation, if it is not closed, or if it does not realize the given table.'''
        self._operations = tuple(np.asarray(op, dtype=float) for op in operations)
        for position, op in enumerate(self._operations):
            if op.shape != (2, 2):
                raise ValueError(f"operation {position} has shape {op.shape}; a point group of the plane acts by 2x2 matrices")
            if not np.allclose(op @ op.T, np.eye(2), atol=1e-10):
                raise ValueError(f"operation {position} is not orthogonal: it is not a point-group operation")
        self._index = {_op_key(op): position
                       for position, op in enumerate(self._operations)}
        if len(self._index) != len(self._operations):
            raise ValueError("the group repeats an operation")
        if group is None:
            self.group, elements = FiniteGroup.from_elements(self._operations, np.matmul, _op_key)
        else:
            if group.order != len(self._operations):
                raise ValueError(f"the group has {group.order} elements but {len(self._operations)} operations realize it")
            # the realization has to be a homomorphism, or the table would be
            # paired with the wrong operations
            for first in range(group.order):
                for second in range(group.order):
                    expected = group.multiply(first, second)
                    if _op_key(self._operations[first] @ self._operations[second]) != \
                            _op_key(self._operations[expected]):
                        raise ValueError(
                            f"the operations are not a realization of the given table: the product of elements {first} and {second} is element {expected}, which the matrices do not agree with")
            self.group = group
        self._rotations = tuple(position for position, op in enumerate(self._operations)
                                if np.linalg.det(op) > 0)
        self._reflections = tuple(position for position, op in enumerate(self._operations)
                                  if np.linalg.det(op) < 0)
        self.n = len(self._rotations)
        #: the canonical character table, one row per irrep, and the mapping from
        #: this group's labels to the rows: one table, two names for a row
        self._table = self.group.character_table()
        self._names = self._name_irreps()

    # ── the operations ─────────────────────────────────────────────────────

    def __iter__(self) -> Iterator[np.ndarray]:
        '''Yield the operations as fresh copies of their matrices.'''
        return iter([op.copy() for op in self._operations])

    def __len__(self) -> int:
        '''The order of the group.'''
        return len(self._operations)

    def identity(self) -> np.ndarray:
        '''The identity operation.'''
        return self._operations[self.group.identity].copy()

    def _rotation_power(self, op: np.ndarray) -> int:
        '''The power ``m`` (mod ``n``) such that the rotation is ``2*pi*m/n``.'''
        angle = np.arctan2(op[1, 0], op[0, 0]) % (2 * np.pi)
        return int(round(angle * self.n / (2 * np.pi))) % self.n

    # ── the character table ────────────────────────────────────────────────

    def _name_irreps(self) -> dict[str, str]:
        '''Name the numeric character table from the group's structure: cyclically by the power of the rotation generator, dihedrally by the characters at the generator and a reflection.'''
        if self._reflections:
            return self._name_dihedral()
        return self._name_cyclic()

    def _name_cyclic(self) -> dict[str, str]:
        '''Map the canonical rows of a cyclic group to ``j0 .. j(n-1)``.'''
        order = len(self._operations)
        generator = self.group.identity if order == 1 else next(
            position for position in self._rotations
            if self._rotation_power(self._operations[position]) == 1)
        named: dict[str, str] = {}
        for canonical, characters in self._table.items():
            value = complex(characters[generator])
            if abs(abs(value) - 1.0) > 1e-6:
                raise ValueError("a cyclic group has one-dimensional irreps only")
            power = int(round(np.angle(value) * order / (2 * np.pi))) % order
            named[f'j{power}'] = canonical
        expected = [f'j{power}' for power in range(order)]
        if set(named) != set(expected):
            raise ValueError(f"the numeric table does not name as a cyclic group: got {sorted(named)}, expected {expected}")
        return {label: named[label] for label in expected}

    def _name_dihedral(self) -> dict[str, str]:
        '''Map the canonical rows of a dihedral group to ``A1``, ``A2``, ``B1``, ``B2`` and ``E_j``.'''
        n = self.n
        identity = self.group.identity
        generator = identity if n == 1 else next(
            position for position in self._rotations
            if self._rotation_power(self._operations[position]) == 1)
        mirror = self._reflections[0]
        named: dict[str, str] = {}
        for canonical, characters in self._table.items():
            dimension = int(round(float(np.real(characters[identity]))))
            chi_rotation = complex(characters[generator])
            chi_mirror = complex(characters[mirror])
            if dimension == 1:
                if abs(chi_rotation - 1.0) < 1e-6:
                    label = 'A1' if abs(chi_mirror - 1.0) < 1e-6 else 'A2'
                elif abs(chi_rotation + 1.0) < 1e-6 and n % 2 == 0:
                    label = 'B1' if abs(chi_mirror - 1.0) < 1e-6 else 'B2'
                else:
                    raise ValueError(f"a one-dimensional irrep with character {chi_rotation:.3f} on the rotation generator is not an irrep of a dihedral group of this order")
            elif dimension == 2:
                power = int(round(np.arccos(np.real(chi_rotation) / 2.0) * n / (2 * np.pi)))
                label = f'E{power}'
            else:
                raise ValueError(f"a dihedral group has one- and two-dimensional irreps, got one of dimension {dimension}")
            if label in named:
                raise ValueError(f"two irreps name as {label}: the numeric table is not that of a dihedral group")
            named[label] = canonical
        expected = ['A1', 'A2'] + (['B1', 'B2'] if n % 2 == 0 else []) + \
                   [f'E{power}' for power in range(1, (n - 1) // 2 + 1)]
        if set(named) != set(expected):
            raise ValueError(f"the numeric table does not name as a dihedral group: got {sorted(named)}, expected {expected}")
        return {label: named[label] for label in expected}

    def all_irrps(self) -> list[str]:
        '''The irrep labels in this group's naming. Returns: the labels in table order.'''
        return list(self._labels) if self._labels else list(self._names)

    def index(self, op: np.ndarray) -> int:
        '''The integer element of one operation. Args: op -- a 2x2 operation. Returns: its element index. Raises: ValueError if the operation is not in the group.'''
        position = self._index.get(_op_key(op))
        if position is None:
            raise ValueError("the operation is not an element of this group")
        return position

    def character_at(self, irrep: str, element: int) -> complex:
        '''The character of one irrep at one integer element. Args: irrep -- one of the labels of ``all_irrps``; element -- element index. Returns: the character. Raises: ValueError if the label is unknown.'''
        label = self._labels[irrep] if self._labels and irrep in self._labels else irrep
        if label not in self._names:
            raise ValueError(f"Unknown irreducible representation: {irrep}")
        return complex(self._table[self._names[label]][element])

    def character(self, irrep: str, op: np.ndarray) -> complex:
        '''The character of one irrep at one operation. Args: irrep -- label; op -- a 2x2 operation of the group. Returns: the character. Raises: ValueError if the label or the operation is unknown.'''
        return self.character_at(irrep, self.index(op))

    def irrep_dim(self, irrep: str) -> int:
        '''The dimension of one irrep. Args: irrep -- label. Returns: the character at the identity.'''
        return int(round(float(np.real(self.character_at(irrep, self.group.identity)))))

    def irrep_row(self, irrep: str) -> np.ndarray:
        '''The first row of one irrep's matrices. Args: irrep -- label. Returns: a complex array of length ``|G|``; for a one-dimensional irrep the characters, for a two-dimensional irrep the row built from the rotation power and the reflection.'''
        label = self._labels[irrep] if self._labels and irrep in self._labels else irrep
        if label not in self._names:
            raise ValueError(f"Unknown irreducible representation: {irrep}")
        dimension = self.irrep_dim(irrep)
        if dimension == 1:
            characters = self._table[self._names[label]]
            return np.array([characters[element]
                             for element in range(len(self._operations))], dtype=complex)
        if not self._reflections:
            raise ValueError(f"the irrep {irrep!r} is two-dimensional, but a cyclic group has one-dimensional irreps only")
        power = int(label[1:])
        omega = np.exp(2j * np.pi * power / self.n)
        row = np.zeros(len(self._operations), dtype=complex)
        for element, op in enumerate(self._operations):
            if np.linalg.det(op) > 0:
                row[element] = omega ** self._rotation_power(op)
        return row


    @staticmethod
    def trivial() -> 'PointGroup':
        '''The point group of one element. Returns: a fresh ``PointGroup`` with the conventional label ``A``.'''
        group = PointGroup([np.eye(2)])
        group._labels = {'A': 'j0'}
        return group

class Subgroup(NamedTuple):
    '''A subgroup with the parent's element of every member: ``embedding[i]`` is the parent element of the subgroup's element ``i``.'''

    group: PointGroup
    embedding: np.ndarray
