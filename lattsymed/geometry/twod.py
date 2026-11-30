from typing import Iterator

import numpy as np

from ..group import FiniteGroup
from ..representation import PointGroup


def rotation(rad: float) -> np.ndarray:
    '''
    Create a 2D rotation matrix for a given angle in radians.
    Args:
        rad: The angle in radians to rotate.
    Returns:
        A 2x2 numpy array representing the rotation matrix.
    '''
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s],
                     [s,  c]])


def reflection(rad: float) -> np.ndarray:
    '''
    Create a 2D reflection matrix about an axis at angle `rad` from the x-axis.
    The reflection maps (x,y) to its mirror image across the line through the
    origin with direction angle `rad`.

    Args:
        rad: The angle (in radians) of the reflection axis from the x-axis.
    Returns:
        A 2x2 numpy array representing the reflection matrix (det = -1).
    '''
    c, s = np.cos(2 * rad), np.sin(2 * rad)
    return np.array([[c,  s],
                     [s, -c]])


# ═══════════════════════════════════════════════════════════════════════════════
# Cyclic groups  C₂ · C₃ · C₄ · C₆
# ═══════════════════════════════════════════════════════════════════════════════

def cyclic_operations(n: int) -> list[np.ndarray]:
    '''
    The *n* rotations of C*n*.

    Args:
        n: the order of the rotation subgroup.
    Returns:
        The rotations by 2πk/n for k = 0, …, n−1.
    '''
    return [rotation(2 * np.pi * k / n) for k in range(n)]


def dihedral_operations(n: int) -> list[np.ndarray]:
    '''
    The *n* rotations and *n* reflections of D*n*.

    Args:
        n: the order of the rotation subgroup.
    Returns:
        The rotations by 2πk/n, then the reflections about the axes at πk/n.
    '''
    return cyclic_operations(n) + [reflection(np.pi * k / n) for k in range(n)]


class CyclicGroup(PointGroup):
    '''
    A cyclic group C*n*: *n* rotations and nothing else.

    Its irreps are *n* one-dimensional ones, ``'j0' … 'j{n-1}'``, with
    ``chi_j(r^m) = exp(2 pi i j m / n)``.  The table is the numeric table of
    :class:`representation.PointGroup`; the names come from the power of the
    rotation generator.
    '''

    _kind = 'cyclic'

    def __init__(self, operations: list[np.ndarray],
                 group: 'FiniteGroup | None' = None):
        '''
        Args:
            operations: the rotations of the group, as matrices.
            group: the multiplication table, when it is already known.
        Raises:
            ValueError: if an operation is a reflection, or if the list is not a
                group.
        '''
        super().__init__(operations, group)
        if self._reflections:
            raise ValueError("a cyclic group is made of rotations only")


class DihedralGroup(PointGroup):
    '''
    A dihedral group D*n*: *n* rotations and *n* reflections.

    Its irreps are ``'A1'``, ``'A2'`` (plus ``'B1'``, ``'B2'`` for even *n*) and
    the two-dimensional ``'E1' …``, with ``chi_{E_j}(r^m) = 2 cos(2 pi j m / n)``
    on rotations and 0 on reflections.  A reflection is written
    ``sigma = sigma_0 r^m`` with ``sigma_0`` the first reflection of the list; its
    character is ``(-1)^m`` for ``B1`` and ``-(-1)^m`` for ``B2``.  The table is
    the numeric table of :class:`representation.PointGroup`; the names come from
    the characters at the rotation generator and at ``sigma_0``.
    '''

    _kind = 'dihedral'

    def __init__(self, operations: list[np.ndarray],
                 group: 'FiniteGroup | None' = None):
        '''
        Args:
            operations: the rotations and reflections of the group, as matrices.
            group: the multiplication table, when it is already known.
        Raises:
            ValueError: if an operation is not a reflection or a rotation, or if
                the list is not a group.
        '''
        super().__init__(operations, group)
        if not self._reflections:
            raise ValueError("a dihedral group has reflections")
        if len(self._reflections) != self.n:
            raise ValueError(f"a dihedral group has as many reflections as rotations, "
                             f"got {len(self._reflections)} reflections and {self.n} "
                             f"rotations")


def cyclic_of_order(n: int) -> CyclicGroup:
    '''
    The cyclic group of order *n*.

    Args:
        n: the order.
    Returns:
        C*n*.
    '''
    return CyclicGroup(cyclic_operations(n))


def dihedral_of_order(n: int) -> DihedralGroup:
    '''
    The dihedral group of order *2n*.

    Args:
        n: the order of its rotation subgroup.
    Returns:
        D*n*.
    '''
    return DihedralGroup(dihedral_operations(n))


def group_of_subgroup(subgroup: 'FiniteGroup',
                      operations: list[np.ndarray]) -> PointGroup:
    '''
    The point group of a subgroup whose table is already known.

    Args:
        subgroup: the multiplication table of the subgroup, its elements in the
            order of *operations*.
        operations: the operations of the subgroup, as matrices.
    Returns:
        The point group, with the given table and the conventional naming of its
        kind.
    Raises:
        ValueError: if the operations are not a realization of the table, or if
            the table is not that of a cyclic or dihedral group.
    '''
    reflections = sum(1 for op in operations if np.linalg.det(np.asarray(op, dtype=float)) < 0)
    kind = CyclicGroup if reflections == 0 else DihedralGroup
    return kind(operations, subgroup)


def group_of(operations: list[np.ndarray]) -> PointGroup:
    '''
    The group a list of operations is, as the kind it turns out to be.

    Args:
        operations: the operations, as matrices.
    Returns:
        A :class:`CyclicGroup` or a :class:`DihedralGroup`.
    '''
    reflections = sum(1 for op in operations if np.linalg.det(np.asarray(op, dtype=float)) < 0)
    return CyclicGroup(operations) if reflections == 0 else DihedralGroup(operations)


# ── C₂ ──────────────────────────────────────────────────────────────────────

class C2(CyclicGroup):
    '''
    Cyclic group of order 2: {E, C₂}.

    Irreps
    ------
    =====  ===  ====
    Irrep   E   C₂
    =====  ===  ====
    A       1    1
    B       1   −1
    =====  ===  ====
    '''

    _labels = {
        'A': 'j0',
        'B': 'j1',
    }

    def __init__(self):
        super().__init__(cyclic_operations(2))


class C3(CyclicGroup):
    '''
    Cyclic group of order 3: {E, C₃, C₃²}.

    Irreps
    ------
    =====  ===  =====  ======
    Irrep   E    C₃     C₃²
    =====  ===  =====  ======
    A       1    1      1
    E₁      1    ω      ω²
    E₂      1    ω²     ω
    =====  ===  =====  ======

    ω = exp(2πi/3).
    '''

    _labels = {
        'A': 'j0',
        'E1': 'j1',
        'E2': 'j2',
    }

    def __init__(self):
        super().__init__(cyclic_operations(3))


class C4(CyclicGroup):
    '''
    Cyclic group of order 4: {E, C₄, C₂, C₄³}.

    Irreps
    ------
    =====  ===  ====  ===  =====
    Irrep   E    C₄    C₂   C₄³
    =====  ===  ====  ===  =====
    A       1    1     1    1
    B       1   −1     1   −1
    E₁      1    i    −1   −i
    E₂      1   −i    −1    i
    =====  ===  ====  ===  =====
    '''

    _labels = {
        'A': 'j0',
        'B': 'j2',
        'E1': 'j1',
        'E2': 'j3',
    }

    def __init__(self):
        super().__init__(cyclic_operations(4))


class C6(CyclicGroup):
    '''
    Cyclic group of order 6: {E, C₆, C₃, C₂, C₃², C₆⁵}.

    Irreps
    ------
    =====  ===  ====  ===  ===  =====  =====
    Irrep   E    C₆    C₃   C₂   C₃²    C₆⁵
    =====  ===  ====  ===  ===  =====  =====
    A       1    1     1    1    1      1
    B       1   −1     1   −1    1     −1
    E₁      1    ω    ω²   −1   ω⁴     ω⁵
    E₂      1   ω²    ω⁴   1    ω²     ω⁴
    E₁*     1   ω⁵    ω⁴  −1    ω²     ω
    E₂*     1   ω⁴    ω²   1    ω⁴     ω²
    =====  ===  ====  ===  ===  =====  =====

    ω = exp(πi/3).
    '''

    _labels = {
        'A': 'j0',
        'B': 'j3',
        'E1': 'j1',
        'E2': 'j2',
        'E1*': 'j5',
        'E2*': 'j4',
    }

    def __init__(self):
        super().__init__(cyclic_operations(6))


class D3(DihedralGroup):
    '''
    Dihedral group of order 6: {E, C₃, C₃², 3×σ}.

    Conjugacy classes: {E}, {C₃, C₃²}, {all 3 reflections}.

    =====  ===  ======  =======
    Irrep   E   2 C₃    3 σ
    =====  ===  ======  =======
    A₁      1    1       1
    A₂      1    1      −1
    E       2   −1       0
    =====  ===  ======  =======
    '''

    _labels = {
        'A1': 'A1',
        'A2': 'A2',
        'E': 'E1',
    }

    def __init__(self):
        super().__init__(dihedral_operations(3))


class D4(DihedralGroup):
    '''
    Dihedral group of order 8: {E, C₄, C₂, C₄³, σᵥ, σᵥ′, σ_d, σ_d′}.

    Conjugacy classes: {E}, {C₂}, {C₄, C₄³}, {σᵥ, σᵥ′}, {σ_d, σ_d′}.

    =====  ===  ===  ======  =======  =======
    Irrep   E   C₂   2 C₄    2 σᵥ     2 σ_d
    =====  ===  ===  ======  =======  =======
    A₁      1    1    1       1        1
    A₂      1    1    1      −1       −1
    B₁      1    1   −1       1       −1
    B₂      1    1   −1      −1        1
    E       2   −2    0       0        0
    =====  ===  ===  ======  =======  =======
    '''

    _labels = {
        'A1': 'A1',
        'A2': 'A2',
        'B1': 'B1',
        'B2': 'B2',
        'E': 'E1',
    }

    def __init__(self):
        super().__init__(dihedral_operations(4))


class D6(DihedralGroup):
    '''
    Dihedral group of order 12: 6 rotations + 6 reflections.

    Conjugacy classes: {E}, {C₂}, {C₃, C₃²}, {C₆, C₆⁵},
    {3 σᵥ through vertices}, {3 σ_d through edges}.

    =====  ===  ===  ======  ======  =====  =====
    Irrep   E   C₂   2 C₃   2 C₆   3 σᵥ   3 σ_d
    =====  ===  ===  ======  ======  =====  =====
    A₁      1    1    1       1      1      1
    A₂      1    1    1       1     −1     −1
    B₁      1   −1    1      −1      1     −1
    B₂      1   −1    1      −1     −1      1
    E₁      2   −2   −1       1      0      0
    E₂      2    2   −1      −1      0      0
    =====  ===  ===  ======  ======  =====  =====
    '''

    _labels = {
        'A1': 'A1',
        'A2': 'A2',
        'B1': 'B1',
        'B2': 'B2',
        'E1': 'E1',
        'E2': 'E2',
    }

    def __init__(self):
        super().__init__(dihedral_operations(6))
