'''Test of the induced-character formula of doc/main.tex against the great orthogonality theorem. For a momentum *label* k (an integer tuple) with little group G_k, the irrep ``(k, α)`` of the lattice group ``G_latt = G_tr ⋊ G_pt`` is induced from ``χ_k ⊗ χ_α``; its character is χ_{k,α}(t, r) = Σ_{γ ∈ G_pt / G_k} χ_k(γ t) · χ̃_α(γ r γ^{-1}), where χ̃_α is χ_α on G_k and zero outside, and γ runs over a transversal of G_k in G_pt (``Model.little_group`` returns the parent element of one representative of each right coset). Only one momentum per star is induced, because k and r k give equivalent representations. The test verifies, for every lattice and point group in CASES, Σ_{g ∈ G_latt} χ_i(g) χ_j*(g) = |G_latt| δ_ij , Σ_i d_i² = |G_latt| , χ_i(e) = |G_pt / G_k| · d_α .'''

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lattsymed.geometry import twod
from lattsymed.model import Model
from lattsymed.lattice_action import label_action

A1 = np.array([1., 0.])
A2 = np.array([0., 1.])
T1 = np.array([1., 0.])
T2 = np.array([0.5, np.sqrt(3.) / 2.])


def build(N1, N2, point_group, a1=A1, a2=A2) -> Model:
    '''Empty lattice with the given point group.'''
    return Model(2, [(a1, N1), (a2, N2)], {('A', 0): np.array([0., 0.])},
                 point_group=point_group)


def star(model: Model, k: tuple[int, ...]) -> set[tuple[int, ...]]:
    '''Momenta equivalent to *k* under the point group.'''
    return {tuple((label_action(op, model.supercell_vectors).T
                   @ np.array(k)) % model.Nvec)
            for op in model.point_group}


def test_sector_specs(model: Model, label: str, tol: float = 1e-10,
                      verbose: bool = True) -> bool:
    '''A spec carries the whole sector: its keys, its dimension and its character. The dimension is the character of the identity, the two factors of the spec multiply back into the induced character over the whole group, and the specs cover every momentum exactly once per little-group irrep.'''
    specs = list(model.sector_specs())
    rotations = list(model.point_group)
    order = len(model.tr_group) * len(rotations)
    identity = model.point_group.identity()
    identity_index = next(index for index, op in enumerate(rotations)
                          if np.allclose(op, identity))
    failures = []
    # the two definitions of chi_k: integer labels and real-space vectors
    for k in model.tr_group.all_momenta():
        for t in model.tr_group:
            integer = model.tr_group.character(k, t)
            real_space = np.exp(1j * (model.tr_group.momentum_vector(
                k, model.bz_cellvectors) @ model.tr_group.translation_vector(t)))
            if abs(integer - real_space) > tol:
                failures.append(f'chi_k({k}, {t}) differs: {integer:.6f} vs {real_space:.6f}')
    for spec in specs:
        identity_value = spec.characters[identity_index]
        if abs(identity_value - spec.irrep_dim) > tol:
            failures.append(f'{spec.key}: chi(e) = {identity_value:.3f} but irrep_dim = {spec.irrep_dim}')
        # chi_{k,alpha}(t, r) = sum_gamma chi_k(gamma t) chi~_alpha(gamma r gamma^-1)
        k, alpha, _ = spec.key
        little, cosets = model.little_group(k)
        little_ops = list(little.group)
        # the model hands the coset representatives back as parent element
        # indices; the rebuild below works in matrices, so map them once
        point_operations = list(model.point_group)
        little_dim = little.group.irrep_dim(alpha)
        if spec.little_dim != little_dim:
            failures.append(f'{spec.key}: little_dim = {spec.little_dim} but the little group says {little_dim}')
        if spec.irrep_dim != len(cosets) * little_dim:
            failures.append(f'{spec.key}: irrep_dim = {spec.irrep_dim} but |cosets|*d_alpha = {len(cosets) * little_dim}')
        rebuild = np.zeros(order, dtype=complex)
        for i, t in enumerate(model.tr_group):
            t_array = np.asarray(t)
            for j, r in enumerate(rotations):
                value = 0j
                for element in cosets:
                    gamma = point_operations[element]
                    M = label_action(gamma, model.supercell_vectors)
                    moved = tuple(int(x) % int(n) for x, n in zip(M @ t_array, model.Nvec))
                    weight = model.tr_group.character(k, moved)
                    conjugated = gamma @ r @ np.linalg.inv(gamma)
                    if any(np.allclose(conjugated, op) for op in little_ops):
                        value += weight * little.group.character(alpha, conjugated)
                rebuild[i * len(rotations) + j] = value
        worst = float(np.max(np.abs(rebuild - spec.characters)))
        if worst > tol:
            failures.append(f'{spec.key}: the factors do not rebuild the character ({worst:.1e})')
    # with the spin flip resolved the character lives on G_latt x Z_2: the array is
    # doubled and the second block is the parity times the first
    for spec in model.sector_specs(spin_flip=True):
        if len(spec.characters) != 2 * order:
            failures.append(f'{spec.key}: {len(spec.characters)} characters for |G_latt x Z_2| = {2 * order}')
            continue
        parity = spec.key[2]
        if not np.allclose(spec.characters[order:], parity * spec.characters[:order]):
            failures.append(f'{spec.key}: the Z_2 block is not parity times the first')
    momenta = len(model.tr_group.all_momenta())
    covered = len({spec.key[0] for spec in specs})
    if covered != momenta:
        failures.append(f'{covered} momenta covered of {momenta}')
    ok = not failures
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  {label}: {len(specs)} specs over {covered} momenta, dimension and factors agree with the induced character"
              + ('' if ok else ': ' + '; '.join(failures[:2])))
    return ok


def test_orthogonality(model: Model, label: str, tol: float = 1e-10,
                       verbose: bool = True) -> bool:
    '''Orthogonality, completeness and dimension of the induced characters. Args: model: the lattice. label: name used in the log. tol: absolute tolerance on the inner products. verbose: print the result. Returns: True if all checks passed.'''
    ops = list(model.point_group)
    order = len(model.tr_group) * len(ops)
    # one momentum per star
    # the characters come from the model, which is the one place the formula lives
    sectors = model.sector_characters()
    chars = {key: value[1] for key, value in sectors.items()}
    dims = {key: value[0] for key, value in sectors.items()}
    keys = list(chars)
    failures = []
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            inner = np.vdot(chars[ki], chars[kj]).real
            expected = order if i == j else 0.0
            if abs(inner - expected) > tol:
                failures.append(f'<{ki}|{kj}> = {inner:.6f} (expected {expected})')
    # dimensions: χ(e) = |G_pt / G_k| d_α, and Σ d² = |G_latt|
    identity = model.point_group.identity()
    rotations = list(model.point_group)
    identity_index = next(index for index, op in enumerate(rotations)
                          if np.allclose(op, identity))
    for key in keys:
        identity_value = chars[key][identity_index]
        if abs(identity_value - dims[key]) > tol:
            failures.append(f'χ_{key}(e) = {identity_value:.6f} but dim = {dims[key]}')
    if abs(sum(d ** 2 for d in dims.values()) - order) > tol:
        failures.append(f"Σ d² = {sum(d ** 2 for d in dims.values()):.6f} (expected |G_latt| = {order})")
    if verbose:
        print(f"  {'✓' if not failures else 'FAIL'}  {label}: {len(keys)} sectors, {len(keys)} induced irreps, |G_latt| = {order}, Σ d² = {sum(d ** 2 for d in dims.values()):.0f}")
        for line in failures[:3]:
            print('       ' + line)
    return not failures


CASES = [
    ('2x2 square, D4', 2, 2, twod.D4(), A1, A2),
    ('2x2 square, C4', 2, 2, twod.C4(), A1, A2),
    ('2x1 rectangle, C2', 2, 1, twod.C2(), A1, A2),
    ('2x2 triangular, D3', 2, 2, twod.D3(), T1, T2),
    ('2x2 triangular, D6', 2, 2, twod.D6(), T1, T2),
    ('2x2 triangular, C6', 2, 2, twod.C6(), T1, T2),
    ('4x4 square, D4', 4, 4, twod.D4(), A1, A2),
]


def test_induced_characters() -> bool:
    '''The induced character and the sector records, for every case.'''
    ok = True
    for label, N1, N2, pg, a1, a2 in CASES:
        model = build(N1, N2, pg, a1, a2)
        ok = test_orthogonality(model, label) and ok
        ok = test_sector_specs(model, label) and ok
    return ok


def test_induced_characters(verbose: bool = True) -> bool:
    '''The induced character and the sector records, for every case.'''
    ok = True
    for label, N1, N2, pg, a1, a2 in CASES:
        model = build(N1, N2, pg, a1, a2)
        ok = test_orthogonality(model, label, verbose=verbose) and ok
        ok = test_sector_specs(model, label, verbose=verbose) and ok
    return ok


def main():
    passed = test_induced_characters(verbose=False)
    print(f"  {'✓' if passed else 'FAIL'}  induced characters")
    if not passed:
        sys.exit(1)
    print('All induced-character tests passed.')

if __name__ == '__main__':
    main()
