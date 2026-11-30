'''
Representation theory: finite groups realized by operations on the plane.

A point group is a :class:`group.FiniteGroup` -- integer elements and a
multiplication table -- together with a faithful realization of every element by
a 2x2 matrix.  The character table is the numeric table of the finite group;
this module only names its rows the way the irreps of a two-dimensional point
group are named: by the character of the rotation generator and of a reflection.
The names are a rule about the structure of the group, not a second table.

An operation is compared through the canonical key ``_op_key``: the layers that
work in coordinates address an element by its matrix, and the key is what turns
that matrix back into the integer element.  The integer element is the group's
own name for it.
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .group import FiniteGroup, group_from_elements


# operations of a point group are compared up to this tolerance
_OP_TOL = 1e-8
_OP_TOL_DIGITS = 12


def _op_key(op: np.ndarray) -> tuple[int | float, ...]:
    '''
    Rounding-insensitive hashable key of an operation matrix.

    Entries within ``_OP_TOL`` of an integer are snapped to ``int``; the others
    are rounded to ``_OP_TOL_DIGITS`` decimal places.

    Args:
        op: a square matrix, typically a point-group operation.
    Returns:
        A hashable, rounding-insensitive representation of the matrix.
    '''
    flat: list[int | float] = []
    for x in np.asarray(op, dtype=float).ravel():
        r = round(float(x))
        flat.append(int(r) if abs(x - r) < _OP_TOL
                    else round(float(x), _OP_TOL_DIGITS))
    return tuple(flat)


class PointGroup:
    '''
    A finite group with a faithful realization by 2x2 operations.

    The group structure and the character table are the integer table of
    :class:`group.FiniteGroup`; the matrices are the realization, used to apply
    an element to the plane.  An element is addressed by its matrix here because
    the geometry layer works in coordinates; the group's own name for the same
    element is its integer index, ``self.group``.

    The irreps are named from the structure: a group without reflections is
    cyclic and its irreps are ``'j0' … 'j{n-1}'``, with
    ``chi_j(r^m) = exp(2 pi i j m / n)`` on the rotation generator ``r``; a group
    with reflections is dihedral and its irreps are ``'A1'``, ``'A2'`` (plus
    ``'B1'``, ``'B2'`` when the rotation order is even) and the two-dimensional
    ``'E1' …``.  A named group may rename those labels for its conventional
    names; the numbers are the numeric table either way.
    '''

    #: a named group may rename the labels of its table; empty means it does not
    _labels: dict[str, str] = {}
    #: what kind of group this is, for equality; a cyclic group is never dihedral
    _kind = 'point'

    def __init__(self, operations: list[np.ndarray], group: FiniteGroup | None = None):
        '''
        Args:
            operations: the elements of the group, as 2x2 matrices, one per
                element; the list has to be closed under composition.
            group: the multiplication table of the group, when the caller
                already has it (a subgroup of another point group, say); the
                operations then have to realize that table in their own order.
                ``None`` reads the table off *operations*.
        Raises:
            ValueError: if an operation is not a 2x2 orthogonal matrix, if the
                list repeats an operation, if it is not closed under
                composition, or if *group* is given and *operations* is not a
                realization of it.
        '''
        self._operations = tuple(np.asarray(op, dtype=float) for op in operations)
        for position, op in enumerate(self._operations):
            if op.shape != (2, 2):
                raise ValueError(f"operation {position} has shape {op.shape}; a point "
                                 f"group of the plane acts by 2x2 matrices")
            if not np.allclose(op @ op.T, np.eye(2), atol=1e-10):
                raise ValueError(f"operation {position} is not orthogonal: it is not a "
                                 f"point-group operation")
        self._index = {_op_key(op): position
                       for position, op in enumerate(self._operations)}
        if len(self._index) != len(self._operations):
            raise ValueError("the group repeats an operation")
        if group is None:
            self.group, elements = group_from_elements(self._operations, np.matmul, _op_key)
        else:
            if group.order != len(self._operations):
                raise ValueError(f"the group has {group.order} elements but "
                                 f"{len(self._operations)} operations realize it")
            # the realization has to be a homomorphism, or the table would be
            # paired with the wrong operations
            for first in range(group.order):
                for second in range(group.order):
                    expected = group.multiply(first, second)
                    if _op_key(self._operations[first] @ self._operations[second]) != \
                            _op_key(self._operations[expected]):
                        raise ValueError(
                            f"the operations are not a realization of the given table: "
                            f"the product of elements {first} and {second} is element "
                            f"{expected}, which the matrices do not agree with")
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
        '''
        Yield the operations of the group, each as a copy of its matrix.

        Returns:
            An iterator over the operation matrices.
        '''
        return iter([op.copy() for op in self._operations])

    def __len__(self) -> int:
        '''The order of the group.'''
        return len(self._operations)

    def identity(self) -> np.ndarray:
        '''The identity operation of the group.'''
        return self._operations[self.group.identity].copy()

    def _rotation_power(self, op: np.ndarray) -> int:
        '''
        The power *m* (mod *n*) such that *op* is the rotation by ``2 pi m / n``.

        Args:
            op: a rotation of the group.
        Returns:
            The power.
        '''
        angle = np.arctan2(op[1, 0], op[0, 0]) % (2 * np.pi)
        return int(round(angle * self.n / (2 * np.pi))) % self.n

    def _key(self) -> tuple[tuple[int | float, ...], ...]:
        '''The operations as a hashable value, for comparison.'''
        return tuple(_op_key(op) for op in self._operations)

    def __eq__(self, other):
        if not isinstance(other, PointGroup):
            return NotImplemented
        return self._kind == other._kind and self._key() == other._key()

    def __hash__(self):
        return hash((self._kind, self._key()))

    # ── the character table ────────────────────────────────────────────────

    def _name_irreps(self) -> dict[str, str]:
        '''
        Name the rows of the numeric character table from the group's structure.

        Returns:
            A dict from the generic label to the canonical label of its row; the
            order is the conventional order of the labels.
        Raises:
            ValueError: if the table cannot be the table of a cyclic or dihedral
                group -- which cannot happen for a closed list of plane
                operations, and is a check on the numeric table when it does.
        '''
        if self._reflections:
            return self._name_dihedral()
        return self._name_cyclic()

    def _name_cyclic(self) -> dict[str, str]:
        '''The names of a cyclic group: the power of the rotation generator.'''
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
            raise ValueError(f"the numeric table does not name as a cyclic group: got "
                             f"{sorted(named)}, expected {expected}")
        return {label: named[label] for label in expected}

    def _name_dihedral(self) -> dict[str, str]:
        '''The names of a dihedral group: A1, A2, B1, B2 and the doublets E_j.'''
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
                    raise ValueError(f"a one-dimensional irrep with character "
                                     f"{chi_rotation:.3f} on the rotation generator is not "
                                     f"an irrep of a dihedral group of this order")
            elif dimension == 2:
                power = int(round(np.arccos(np.real(chi_rotation) / 2.0) * n / (2 * np.pi)))
                label = f'E{power}'
            else:
                raise ValueError(f"a dihedral group has one- and two-dimensional irreps, "
                                 f"got one of dimension {dimension}")
            if label in named:
                raise ValueError(f"two irreps name as {label}: the numeric table is not "
                                 f"that of a dihedral group")
            named[label] = canonical
        expected = ['A1', 'A2'] + (['B1', 'B2'] if n % 2 == 0 else []) + \
                   [f'E{power}' for power in range(1, (n - 1) // 2 + 1)]
        if set(named) != set(expected):
            raise ValueError(f"the numeric table does not name as a dihedral group: got "
                             f"{sorted(named)}, expected {expected}")
        return {label: named[label] for label in expected}

    def all_irrps(self) -> list[str]:
        '''
        The labels of the irreducible representations, in this group's naming.

        Returns:
            The labels, in the order the table is written.
        '''
        return list(self._labels) if self._labels else list(self._names)

    def index(self, op: np.ndarray) -> int:
        '''
        The integer element of one operation.

        Args:
            op: an operation of the group.
        Returns:
            The element index.
        Raises:
            ValueError: if *op* is not an operation of the group.
        '''
        position = self._index.get(_op_key(op))
        if position is None:
            raise ValueError("the operation is not an element of this group")
        return position

    def character_at(self, irrep: str, element: int) -> complex:
        '''
        The character of one irreducible representation at one integer element.

        Args:
            irrep: one of the labels ``all_irrps`` returns.
            element: an element index.
        Returns:
            The character.
        Raises:
            ValueError: if *irrep* is not a label of this group.
        '''
        label = self._labels[irrep] if self._labels and irrep in self._labels else irrep
        if label not in self._names:
            raise ValueError(f"Unknown irreducible representation: {irrep}")
        return complex(self._table[self._names[label]][element])

    def character(self, irrep: str, op: np.ndarray) -> complex:
        '''
        The character of one irreducible representation at one operation.

        Args:
            irrep: one of the labels ``all_irrps`` returns.
            op: an operation of the group.
        Returns:
            The character.
        Raises:
            ValueError: if *irrep* is not a label of this group, or if *op* is
                not an operation of the group.
        '''
        return self.character_at(irrep, self.index(op))

    def irrep_dim(self, irrep: str) -> int:
        '''
        The dimension of an irrep, i.e. its character at the identity.

        Args:
            irrep: label of the irrep.
        Returns:
            The dimension as an integer.
        '''
        return int(round(float(np.real(self.character_at(irrep, self.group.identity)))))

    def irrep_row(self, irrep: str) -> np.ndarray:
        '''
        The first row of the irrep's matrices, one entry per element.

        The projection onto one row of a two-dimensional irrep uses these numbers
        in place of the character: ``P^alpha_11 = (d/|G|) sum_g conj(D_11(g)) U(g)``.
        For a one-dimensional irrep the row is the character itself.

        The two-dimensional irreps are the dihedral doublets ``E_j``, written in
        the basis where the rotation generator is diagonal:
        ``D(r^m) = diag(omega^{jm}, omega^{-jm})`` with ``omega = exp(2 pi i / n)``.
        The first reflection swaps the two components, so the first row of a
        reflection is 0.

        Args:
            irrep: one of the labels ``all_irrps`` returns.
        Returns:
            The first row, one complex entry per element.
        Raises:
            ValueError: if *irrep* is not a label of this group, or if a
                two-dimensional irrep is asked of a group that has none.
        '''
        label = self._labels[irrep] if self._labels and irrep in self._labels else irrep
        if label not in self._names:
            raise ValueError(f"Unknown irreducible representation: {irrep}")
        dimension = self.irrep_dim(irrep)
        if dimension == 1:
            characters = self._table[self._names[label]]
            return np.array([characters[element]
                             for element in range(len(self._operations))], dtype=complex)
        if not self._reflections:
            raise ValueError(f"the irrep {irrep!r} is two-dimensional, but a cyclic group "
                             f"has one-dimensional irreps only")
        power = int(label[1:])
        omega = np.exp(2j * np.pi * power / self.n)
        row = np.zeros(len(self._operations), dtype=complex)
        for element, op in enumerate(self._operations):
            if np.linalg.det(op) > 0:
                row[element] = omega ** self._rotation_power(op)
        return row


@dataclass(frozen=True)
class Subgroup:
    '''
    A subgroup of a point group, with the parent's element of every member.

    The subgroup is a point group in its own right -- it has its own numeric
    table -- and ``embedding[i]`` is the parent element of its element ``i``.
    That is what induction needs: the little group's characters and the parent's
    element that each of them belongs to.

    Attributes:
        group: the subgroup.
        embedding: ``embedding[i]`` is the parent's element of element ``i``.
    '''

    group: PointGroup
    embedding: np.ndarray

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self.group)

    def __len__(self) -> int:
        return len(self.group)

    def all_irrps(self) -> list[str]:
        '''The irrep labels of the subgroup.'''
        return self.group.all_irrps()

    def irrep_dim(self, irrep: str) -> int:
        '''The dimension of one irrep of the subgroup.'''
        return self.group.irrep_dim(irrep)

    def character(self, irrep: str, op: np.ndarray) -> complex:
        '''The character of one irrep at one operation of the subgroup.'''
        return self.group.character(irrep, op)

    def character_at(self, irrep: str, element: int) -> complex:
        '''The character of one irrep at one integer element of the subgroup.'''
        return self.group.character_at(irrep, element)

    def irrep_row(self, irrep: str) -> np.ndarray:
        '''The first row of one irrep's matrices, one entry per subgroup element.'''
        return self.group.irrep_row(irrep)


class TrivialGroup(PointGroup):
    '''
    A trivial point group containing only the identity operation.

    The only irrep is 'A', which has a character of 1 at the identity.
    '''

    _kind = 'trivial'
    _labels = {'A': 'j0'}

    def __init__(self):
        super().__init__([np.eye(2)])
