'''The two-dimensional point groups: rotations and reflections, and the named cyclic and dihedral groups.'''

import numpy as np

from ..group import FiniteGroup
from ..representation import PointGroup


def rotation(rad: float) -> np.ndarray:
    '''The 2x2 rotation by one angle. Args: angle -- radians, counter-clockwise.'''
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s],
                     [s,  c]])


def reflection(rad: float) -> np.ndarray:
    '''The 2x2 reflection about an axis. Args: rad -- angle of the axis from the x axis, in radians.'''
    c, s = np.cos(2 * rad), np.sin(2 * rad)
    return np.array([[c,  s],
                     [s, -c]])


# ═══════════════════════════════════════════════════════════════════════════════
# Cyclic groups  C₂ · C₃ · C₄ · C₆
# ═══════════════════════════════════════════════════════════════════════════════

def cyclic_operations(n: int) -> list[np.ndarray]:
    '''The rotations of ``C_n``. Args: n -- order of the rotation subgroup, a positive integer. Returns: the *n* rotation matrices, by ``2*pi*k/n``.'''
    return [rotation(2 * np.pi * k / n) for k in range(n)]


def dihedral_operations(n: int) -> list[np.ndarray]:
    '''The rotations and reflections of ``D_n``. Args: n -- order of the rotation subgroup. Returns: the *n* rotations followed by the *n* reflections about the axes at ``pi*k/n``.'''
    return cyclic_operations(n) + [reflection(np.pi * k / n) for k in range(n)]


class CyclicGroup(PointGroup):
    '''A cyclic group ``C_n``: rotations only, irreps ``j0 .. j(n-1)``.'''

    _kind = 'cyclic'

    def __init__(self, operations: list[np.ndarray],
                 group: 'FiniteGroup | None' = None):
        '''Raise if the list contains a reflection or is not a group.'''
        super().__init__(operations, group)
        if self._reflections:
            raise ValueError("a cyclic group is made of rotations only")


class DihedralGroup(PointGroup):
    '''A dihedral group ``D_n``: irreps ``A1``, ``A2`` (``B1``, ``B2`` for even *n*) and the two-dimensional ``E_j``.'''

    _kind = 'dihedral'

    def __init__(self, operations: list[np.ndarray],
                 group: 'FiniteGroup | None' = None):
        '''Raise if the list has no reflection or is not a group.'''
        super().__init__(operations, group)
        if not self._reflections:
            raise ValueError("a dihedral group has reflections")
        if len(self._reflections) != self.n:
            raise ValueError(f"a dihedral group has as many reflections as rotations, got {len(self._reflections)} reflections and {self.n} rotations")


def dihedral_of_order(n: int) -> DihedralGroup:
    '''The dihedral group of order *2n*.'''
    return DihedralGroup(dihedral_operations(n))


def group_of_subgroup(subgroup: 'FiniteGroup',
                      operations: list[np.ndarray]) -> PointGroup:
    '''The point group of a subgroup whose table is already known.'''
    reflections = sum(1 for op in operations if np.linalg.det(np.asarray(op, dtype=float)) < 0)
    kind = CyclicGroup if reflections == 0 else DihedralGroup
    return kind(operations, subgroup)


def group_of(operations: list[np.ndarray]) -> PointGroup:
    '''The group of a list of operations, as the kind it turns out to be.'''
    reflections = sum(1 for op in operations if np.linalg.det(np.asarray(op, dtype=float)) < 0)
    return CyclicGroup(operations) if reflections == 0 else DihedralGroup(operations)


# ── C₂ ──────────────────────────────────────────────────────────────────────

def C2() -> CyclicGroup:
    '''``C2``: the cyclic group of order 2, irreps ``A`` (trivial) and ``B`` (the rotation acts as -1).'''
    group = CyclicGroup(cyclic_operations(2))
    group._labels = {
        'A': 'j0',
        'B': 'j1',
    }
    return group


def C3() -> CyclicGroup:
    '''``C3``: the cyclic group of order 3, irreps ``A``, ``E1`` and ``E2``.'''
    group = CyclicGroup(cyclic_operations(3))
    group._labels = {
        'A': 'j0',
        'E1': 'j1',
        'E2': 'j2',
    }
    return group


def C4() -> CyclicGroup:
    '''``C4``: the cyclic group of order 4, irreps ``A``, ``B``, ``E1`` and ``E2``.'''
    group = CyclicGroup(cyclic_operations(4))
    group._labels = {
        'A': 'j0',
        'B': 'j2',
        'E1': 'j1',
        'E2': 'j3',
    }
    return group


def C6() -> CyclicGroup:
    '''``C6``: the cyclic group of order 6, irreps ``A``, ``B``, ``E1``, ``E2``, ``E1*`` and ``E2*``.'''
    group = CyclicGroup(cyclic_operations(6))
    group._labels = {
        'A': 'j0',
        'B': 'j3',
        'E1': 'j1',
        'E2': 'j2',
        'E1*': 'j5',
        'E2*': 'j4',
    }
    return group


def D3() -> DihedralGroup:
    '''``D3``: the dihedral group of order 6, irreps ``A1``, ``A2`` and the doublet ``E``.'''
    group = DihedralGroup(dihedral_operations(3))
    group._labels = {
        'A1': 'A1',
        'A2': 'A2',
        'E': 'E1',
    }
    return group


def D4() -> DihedralGroup:
    '''``D4``: the dihedral group of order 8, irreps ``A1``, ``A2``, ``B1``, ``B2`` and the doublet ``E``.'''
    group = DihedralGroup(dihedral_operations(4))
    group._labels = {
        'A1': 'A1',
        'A2': 'A2',
        'B1': 'B1',
        'B2': 'B2',
        'E': 'E1',
    }
    return group


def D6() -> DihedralGroup:
    '''``D6``: the dihedral group of order 12, irreps ``A1``, ``A2``, ``B1``, ``B2``, ``E1`` and ``E2``.'''
    group = DihedralGroup(dihedral_operations(6))
    group._labels = {
        'A1': 'A1',
        'A2': 'A2',
        'B1': 'B1',
        'B2': 'B2',
        'E1': 'E1',
        'E2': 'E2',
    }
    return group
