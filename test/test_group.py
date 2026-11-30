'''
Test of the group core: integer elements, multiplication tables, numeric characters.

The numeric character table is compared with independent formulas -- the
characters of a cyclic and of a dihedral group, written in terms of the power of
a rotation and a reflection.  The formulas are the oracle here; the library
computes its table numerically from the class algebra and never reads a formula.

The same check is made for the little groups the decomposition actually builds,
which are generic subgroups rather than named groups, and for the groups built by
closure from generators.  Also checked: subgroups, and the refusal of arrays that
are not group tables.
'''

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lattsymed.geometry import twod
from lattsymed.group import FiniteGroup, group_from_elements, group_from_generators
from lattsymed.lattice_action import preserves_momentum
from lattsymed.representation import _op_key


# the conventional labels of the named groups, and the generic label of each:
# this is the naming contract the test checks, written out independently
NAMED = {
    'C2': ('cyclic', 2, [('A', 'j0'), ('B', 'j1')]),
    'C3': ('cyclic', 3, [('A', 'j0'), ('E1', 'j1'), ('E2', 'j2')]),
    'C4': ('cyclic', 4, [('A', 'j0'), ('B', 'j2'), ('E1', 'j1'), ('E2', 'j3')]),
    'C6': ('cyclic', 6, [('A', 'j0'), ('B', 'j3'), ('E1', 'j1'), ('E2', 'j2'),
                         ('E1*', 'j5'), ('E2*', 'j4')]),
    'D3': ('dihedral', 3, [('A1', 'A1'), ('A2', 'A2'), ('E', 'E1')]),
    'D4': ('dihedral', 4, [('A1', 'A1'), ('A2', 'A2'), ('B1', 'B1'), ('B2', 'B2'),
                           ('E', 'E1')]),
    'D6': ('dihedral', 6, [('A1', 'A1'), ('A2', 'A2'), ('B1', 'B1'), ('B2', 'B2'),
                           ('E1', 'E1'), ('E2', 'E2')]),
}


def product(first, second):
    '''The group law on operations: composition of matrices.'''
    return first @ second


def rotation_power(n: int, op: np.ndarray) -> int:
    '''The power m (mod n) such that *op* is the rotation by 2 pi m / n.'''
    angle = np.arctan2(op[1, 0], op[0, 0]) % (2 * np.pi)
    return int(round(angle * n / (2 * np.pi))) % n


def reference_character(kind: str, n: int, label: str, op: np.ndarray,
                        mirror: np.ndarray | None) -> complex:
    '''
    The character of one irrep of C*n* or D*n* at one operation.

    Args:
        kind: ``'cyclic'`` or ``'dihedral'``.
        n: the order of the rotation subgroup.
        label: the generic label of the irrep (``'j0'``, ``'A1'``, ``'E1'``, ...).
        op: the operation.
        mirror: the first reflection of the group, for the dihedral case.
    Returns:
        The character.
    '''
    if kind == 'cyclic':
        return np.exp(2j * np.pi * int(label[1:]) * rotation_power(n, op) / n)
    if np.linalg.det(op) > 0:
        power = rotation_power(n, op)
        if label in ('A1', 'A2'):
            return 1.0
        if label in ('B1', 'B2'):
            return 1.0 if power % 2 == 0 else -1.0
        return 2.0 * np.cos(2 * np.pi * int(label[1:]) * power / n)
    power = rotation_power(n, mirror @ op)
    if label == 'A1':
        return 1.0
    if label == 'A2':
        return -1.0
    if label == 'B1':
        return 1.0 if power % 2 == 0 else -1.0
    if label == 'B2':
        return -1.0 if power % 2 == 0 else 1.0
    return 0.0


def kind_of(operations: list[np.ndarray]) -> tuple[str, int]:
    '''
    The kind of a plane point group and the order of its rotation subgroup.

    Args:
        operations: the operations of the group.
    Returns:
        ``(kind, n)``: ``'cyclic'`` or ``'dihedral'``, and the rotation order.
    '''
    reflections = sum(1 for op in operations if np.linalg.det(op) < 0)
    rotations = len(operations) - reflections
    return ('dihedral' if reflections else 'cyclic'), rotations


def deviation(group, kind: str, n: int, operations, labels, generic) -> float:
    '''
    Largest deviation of a group's characters from the reference formulas.

    Args:
        group: the group.
        kind: ``'cyclic'`` or ``'dihedral'``.
        n: the order of the rotation subgroup.
        operations: the operations in the group's element order.
        labels: the labels to check.
        generic: the generic label of each label, in the same order.
    Returns:
        The largest deviation.
    '''
    mirror = next((op for op in operations if np.linalg.det(op) < 0), None)
    worst = 0.0
    for label, name in zip(labels, generic):
        for op in operations:
            want = reference_character(kind, n, name, op, mirror)
            worst = max(worst, abs(complex(group.character(label, op)) - want))
    return worst


def generic_labels(kind: str, n: int) -> list[str]:
    '''
    The generic irrep labels of C*n* or D*n*, independently of any naming layer.

    Args:
        kind: ``'cyclic'`` or ``'dihedral'``.
        n: the order of the rotation subgroup.
    Returns:
        The labels.
    '''
    if kind == 'cyclic':
        return [f'j{power}' for power in range(n)]
    labels = ['A1', 'A2']
    if n % 2 == 0:
        labels += ['B1', 'B2']
    return labels + [f'E{power}' for power in range(1, (n - 1) // 2 + 1)]


def core_deviation(group: FiniteGroup, kind: str, n: int, operations) -> float:
    '''
    Largest deviation of a group core's characters from the reference formulas.

    The core labels its rows canonically, so the rows are matched as a multiset;
    the naming of the rows is the realization layer's job, checked elsewhere.

    Args:
        group: the finite group; its elements are the indices of *operations*.
        kind: ``'cyclic'`` or ``'dihedral'``.
        n: the order of the rotation subgroup.
        operations: the concrete operations in the group's element order.
    Returns:
        The largest deviation, or infinity if a reference row has no match.
    '''
    operations = list(operations)
    mirror = next((op for op in operations if np.linalg.det(op) < 0), None)
    expected = [np.array([reference_character(kind, n, label, op, mirror)
                          for op in operations])
                for label in generic_labels(kind, n)]
    got = [np.array([complex(group.character(label, element))
                     for element in range(group.order)])
           for label in group.irrep_labels()]
    if len(got) != len(expected):
        return float('inf')
    used: set[int] = set()
    worst = 0.0
    for row in expected:
        matches = [index for index, other in enumerate(got)
                   if index not in used and np.max(np.abs(other - row)) < 1e-6]
        if not matches:
            return float('inf')
        used.add(matches[0])
        worst = max(worst, float(np.max(np.abs(got[matches[0]] - row))))
    return worst


def test_named_tables(verbose: bool = True) -> bool:
    '''The named groups' labels, dimensions and characters match the formulas.'''
    ok = True
    worst = 0.0
    failures = []
    for name, (kind, n, mapping) in NAMED.items():
        group = getattr(twod, name)()
        operations = list(group)
        labels = [label for label, _ in mapping]
        generic = [label for _, label in mapping]
        good = group.all_irrps() == labels
        good = good and deviation(group, kind, n, operations, labels, generic) < 1e-10
        squared = sum(group.irrep_dim(label) ** 2 for label in labels)
        good = good and squared == len(operations)
        ok &= good
        if good:
            worst = max(worst, deviation(group, kind, n, operations, labels, generic))
        else:
            failures.append(name)
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  named groups: labels, dimensions and "
              f"characters agree with the formulas, max deviation {worst:.0e}"
              + ('' if ok else ': failed for ' + ', '.join(failures)))
    return ok


def test_closure(verbose: bool = True) -> bool:
    '''The closure of generators is a group with the same table as its kind.'''
    quarter = twod.rotation(np.pi / 2)
    mirror = twod.reflection(0.0)
    c4, c4_elements = group_from_generators([quarter], product, _op_key)
    d4, d4_elements = group_from_generators([quarter, mirror], product, _op_key)
    ok = c4.order == 4 and d4.order == 8
    ok = ok and core_deviation(c4, 'cyclic', 4, c4_elements) < 1e-10
    ok = ok and core_deviation(d4, 'dihedral', 4, d4_elements) < 1e-10
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  closure from generators: <C4> has order "
              f"{c4.order}, <C4, sigma> has order {d4.order}, both match the formulas")
    return ok


def test_subgroup(verbose: bool = True) -> bool:
    '''A subgroup keeps the parent's elements and its own table.'''
    parent = list(twod.C6())
    c6, _ = group_from_elements(parent, product, _op_key)
    subgroup, embedding = c6.subgroup([0, 2, 4])
    operations = [parent[element] for element in embedding]
    worst = core_deviation(subgroup, 'cyclic', 3, operations)
    ok = (subgroup.order == 3 and np.array_equal(embedding, [0, 2, 4])
          and worst < 1e-10)
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  subgroup: C3 < C6, embedding "
              f"{embedding.tolist()}, characters agree with the formulas "
              f"(max deviation {worst:.0e})")
    return ok


def test_little_groups(verbose: bool = True) -> bool:
    '''
    The little groups of the decomposition, as generic subgroups.

    Every momentum label of a square and a triangular torus is taken, the little
    group is built by the geometry layer, and its numeric table is compared with
    the formulas of the kind of group it turns out to be.  This is the guarantee
    the decomposition relies on: a subgroup gets its own numeric table, not a
    hand-written one.
    '''
    ok = True
    worst = 0.0
    checked = 0
    counts = np.array([4, 4])
    cases = ((twod.D4(), np.array([[4., 0.], [0., 4.]])),
             (twod.D6(), np.array([[4., 0.], [2., 2. * np.sqrt(3.)]])))
    for group, vectors in cases:
        for k1 in range(4):
            for k2 in range(4):
                operations = [op for op in list(group)
                              if preserves_momentum(op, (k1, k2), vectors, counts)]
                subgroup, elements = group_from_elements(operations, product, _op_key)
                kind, n = kind_of(operations)
                deviation_here = core_deviation(subgroup, kind, n, elements)
                ok = ok and deviation_here < 1e-10
                worst = max(worst, deviation_here)
                checked += 1
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  little groups: {checked} momenta, numeric "
              f"tables agree with the formulas, max deviation {worst:.0e}")
    return ok


def test_projective_tables(verbose: bool = True) -> bool:
    """
    Projective character tables from the central extension.

    A trivial cocycle has to give the ordinary table; the nontrivial one of
    C2 with omega(g, g) = -1 has to give the two one-dimensional projective
    irreps chi(g) = +-i; and a cocycle on C4 has to give a table that obeys the
    twisted orthogonality relations with sum d^2 = |G|.  An array that is not a
    cocycle is refused.
    """
    c2 = FiniteGroup(np.array([[0, 1], [1, 0]]))
    ordinary = c2.character_table()
    trivial = c2.projective_character_table(np.zeros((2, 2), dtype=int), 2)
    same = (len(trivial) == len(ordinary)
            and all(any(np.allclose(row, other) for other in ordinary.values())
                    for row in trivial.values()))
    twisted = c2.projective_character_table(np.array([[0, 0], [0, 1]]), 2)
    imaginary = sorted(complex(row[1]).imag for row in twisted.values())
    doubled = (len(twisted) == 2
               and np.allclose(imaginary, [-1.0, 1.0])
               and all(abs(complex(row[0]) - 1.0) < 1e-9 for row in twisted.values()))

    c4 = FiniteGroup(np.array([[0, 1, 2, 3], [1, 2, 3, 0],
                               [2, 3, 0, 1], [3, 0, 1, 2]]))
    exponents = np.outer(np.arange(4), np.arange(4)) % 4
    table = c4.projective_character_table(exponents, 4)
    dimensions = [int(round(float(np.real(row[0])))) for row in table.values()]
    squared = sum(d * d for d in dimensions) == c4.order
    rows = list(table.values())
    gram = np.array([[np.sum(np.asarray(a) * np.conj(np.asarray(b))) for b in rows]
                     for a in rows])
    orthogonal = np.allclose(gram, c4.order * np.eye(len(rows)), atol=1e-8)

    c3 = FiniteGroup(np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]]))
    bad = np.zeros((3, 3), dtype=int)
    bad[1, 1] = 1
    bad[2, 1] = 1
    refused = False
    try:
        c3.projective_character_table(bad, 2)
    except ValueError:
        refused = True

    ok = same and doubled and squared and orthogonal and refused
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  projective tables: trivial cocycle gives the "
              f"ordinary table {same}, the C2 twist gives chi(g) = +-i {doubled}, the C4 "
              f"table is orthogonal {orthogonal} with sum d^2 = |G| {squared}, a "
              f"non-cocycle is refused {refused}")
    return ok


def test_validation(verbose: bool = True) -> bool:
    '''Arrays that are not group tables, and sets that are not subgroups, are refused.'''
    failures = []
    not_a_table = [
        (np.array([[0, 1], [1, 1]]), 'a row is not a permutation'),
        (np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0]]), 'there is no identity'),
        (np.array([[0, 1, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4], [2, 3, 4, 5, 0, 1],
                   [3, 2, 5, 4, 1, 0], [4, 5, 0, 1, 3, 2], [5, 4, 1, 0, 2, 3]]),
         'the product is not associative'),
        (np.array([[0, 1], [1, 0], [0, 1]]), 'not square'),
    ]
    for table, why in not_a_table:
        try:
            FiniteGroup(table)
        except ValueError:
            pass
        else:
            failures.append(f'accepted a table where {why}')
    try:
        group_from_elements([np.eye(2), twod.rotation(np.pi / 4)], product, _op_key)
    except ValueError:
        pass
    else:
        failures.append('accepted a list that is not closed')
    c4, _ = group_from_elements(list(twod.C4()), product, _op_key)
    for elements, why in (([1, 2], 'no identity'), ([0, 1], 'not closed'),
                          ([0, 1, 2, 2], 'a repeated element')):
        try:
            c4.subgroup(elements)
        except ValueError:
            pass
        else:
            failures.append(f'accepted a subgroup set with {why}')
    ok = not failures
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  validation: {len(not_a_table)} bad tables and "
              f"3 bad subgroup sets refused" + ('' if ok else ': ' + '; '.join(failures)))
    return ok


def test_trivial(verbose: bool = True) -> bool:
    '''The trivial group has one element and one character.'''
    group, elements = group_from_elements([np.eye(2)], product, _op_key)
    ok = (group.order == 1 and group.identity == 0
          and list(group.character_table()) == ['0']
          and group.irrep_dim('0') == 1
          and np.allclose(group.character('0', 0), 1.0))
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  trivial group: order {group.order}, one "
              f"one-dimensional irrep")
    return ok


def main():
    results = {
        'named groups': test_named_tables(),
        'closure': test_closure(),
        'subgroup': test_subgroup(),
        'little groups': test_little_groups(),
        'validation': test_validation(),
        'projective tables': test_projective_tables(),
        'trivial group': test_trivial(),
    }
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        print('FAILED: ' + ', '.join(failed))
        sys.exit(1)
    print('The group core agrees with the independent formulas.')


if __name__ == '__main__':
    main()
