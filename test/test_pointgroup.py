'''Tests for the point-group part of the symmetry machinery. What is checked: 1. **Little group.** For every momentum label the star is computed from the action of the point group on the labels, and the orbit-stabiliser theorem ``|Star(k)| * |G_k| = |G_pt|`` must hold. This is what fails when the little-group criterion is applied to the geometric momentum instead of to the integer label. 2. **Character tables.** The table of a group built from its operations (the form the little groups take, which are generic subgroups) must agree with the table of the same group under its conventional names, and both must obey the orthogonality relations. 3. **Sectors.** The sector decomposition is compared with direct diagonalisation, the dimensions are recomputed from characters, and every sector vector is tested against the full-space symmetry operators: momentum ``chi_k(t)``, point-group irrep ``Pi_alpha``, spin-flip parity ``s``. 4. **Stars.** ``spectra`` computes one momentum per star and copies the levels; the copied levels must agree with the block at every momentum, and the little groups' irreps are matched by conjugating the character, not by their labels. 5. **Cells with several orbits.** Species are what a symmetry may exchange, a sublattice exchange is allowed only within a species, and a glide is expressible in the geometry layer and accepted by the model as a space group. 6. **Orbitals and guards.** A nontrivial monomial orbital action is resolved and its group law checked; the spin flip, the charge sector, the two-dimensional scope, the Hermiticity, and a spin flip that does not commute with the orbitals are refused when they should be. 7. **Space groups.** A glide, given as affine elements, is a symmetry of a cell with two sites. On a torus where its square is a supercell translation the little-group cocycle is trivial and the ordinary path runs; on a torus where its square is a lattice translation the little group at the zone boundary is projective, its characters come from the central extension, and the decomposition still reproduces the direct spectrum. 8. **The space-group record.** The lattice group is an extension of the point group by the translations; the section, its cocycle, the little groups and the label action all come from that one record, and a section that is not a section is refused. Everything is checked for the Heisenberg model, which commutes with all of these operations.'''

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from itertools import product

import numpy as np

from lattsymed.geometry import twod
try:
    from lattsymed import _ext as _edkern
except ImportError:                          # pragma: no cover
    _edkern = None
from lattsymed import _kernel as kernel
import reference
from lattsymed.model import Coupling, Model
from lattsymed.model import (action_on_state, circle_doublet, compose_site,
                             from_lattice_action)
from lattsymed.lattice_action import (AffineAction, Lattice, compose_affine,
                                      label_action, site_map)
from lattsymed.spacegroup import SpaceGroup

X = np.array([[0., 1.], [1., 0.]], dtype=complex)
Y = np.array([[0., -1j], [1j, 0.]], dtype=complex)
Z = np.array([[1., 0.], [0., -1.]], dtype=complex)

A1 = np.array([1., 0.])
A2 = np.array([0., 1.])
T1 = np.array([1., 0.])
T2 = np.array([0.5, np.sqrt(3.) / 2.])


# ══════════════════════════════════════════════════════════════════════════════
# models
# ══════════════════════════════════════════════════════════════════════════════

def heisenberg(N1, N2, point_group, a1=A1, a2=A2) -> Model:
    '''Nearest-neighbour Heisenberg model on an N1 x N2 torus.'''
    m = Model(2, [(a1, N1), (a2, N2)], {('A', 0): np.array([0., 0.])},
              point_group=point_group)
    # a1 - a2 is a nearest-neighbour direction on the triangular lattice, and the
    # 60-degree rotation maps an a1 bond onto it
    directions = [(0, 1), (1, 0)]
    if np.allclose(np.linalg.norm(np.asarray(a1) - np.asarray(a2)), np.linalg.norm(a1)):
        directions.append((1, -1))
    m.add_coupling(Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z)))
    # one seed per orbit: the first bond generates every image under the group;
    # a direction the group does not mix needs a seed of its own
    for di, dj in directions[1:]:
        partner = (di % N1) * N2 + (dj % N2)
        if not any(tuple(sorted(c.sites)) == tuple(sorted((0, partner)))
                   for c in m.couplings):
            m.add_coupling(Coupling(2, (0, partner), (X, X), (Y, Y), (Z, Z)))
    return m


CASES = [
    ('3x3 square, D4', 3, 3, twod.D4(), A1, A2),
    ('3x3 square, C4', 3, 3, twod.C4(), A1, A2),
    ('3x3 triangular, D6', 3, 3, twod.D6(), T1, T2),
    ('3x3 triangular, D3', 3, 3, twod.D3(), T1, T2),
    ('2x4 rectangle, C2', 2, 4, twod.C2(), A1, A2),
]


# ══════════════════════════════════════════════════════════════════════════════
# full-space symmetry operators
# ══════════════════════════════════════════════════════════════════════════════

def action_point_group(model: Model, op):
    '''Action of a point-group operation on the computational basis.'''
    element = int(op) if isinstance(op, (int, np.integer)) else model.point_group.index(op)
    return (model.on_sites(element),
            [model.on_locals(element, site) for site in range(model.size_of_unit_cell)])


def action_translation(model: Model, t):
    '''Action of a translation on the computational basis.'''
    perm = compose_site(model._translation_perm(t), model.on_sites(0))
    return lambda state: tuple(np.asarray(state)[perm])


def action_flip(model: Model):
    '''Action of the spin flip on a computational basis state.'''
    d = model.physical_dim
    return lambda state: tuple(d - 1 - s for s in state)


def apply_operator(model: Model, state_map, states, s2i, v: np.ndarray) -> np.ndarray:
    '''Apply a symmetry operator to a dense vector. ``state_map`` is either a function ``state -> state`` or a monomial action ``(site, local)``.'''
    out = np.zeros_like(v)
    for i, state in enumerate(states):
        if isinstance(state_map, tuple):
            image, phase = action_on_state(state_map[0], state_map[1], state)
            out[s2i[image]] += phase * v[i]
        else:
            out[s2i[state_map(state)]] += v[i]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 1. little groups
# ══════════════════════════════════════════════════════════════════════════════

def test_little_groups(verbose: bool = True) -> bool:
    '''Orbit-stabiliser theorem for every momentum of every test case.'''
    ok = True
    for label, N1, N2, pg, a1, a2 in CASES:
        m = heisenberg(N1, N2, pg, a1, a2)
        ops = list(pg)
        bad = []
        for k in m.tr_group.all_momenta():
            star = {tuple((label_action(op, m.supercell_vectors).T @ np.array(k))
                          % m.Nvec) for op in ops}
            lg, reps = m.little_group(k)
            if len(star) * len(lg.group) != len(ops):
                bad.append((k, len(star), len(lg.group)))
            if len(reps) * len(lg.group) != len(ops):
                bad.append((k, 'cosets', len(reps), len(lg.group)))
        ok &= not bad
        if verbose:
            sizes = sorted({len(list(m.little_group(k)[0]))
                            for k in m.tr_group.all_momenta()})
            print(f"  {'✓' if not bad else 'FAIL'}  {label}: little-group sizes {sizes} obey |Star|·|G_k| = {len(ops)}"
                  + ('' if not bad else f'  first failure {bad[0]}'))
    return ok


# ══════════════════════════════════════════════════════════════════════════════
# 2. character tables
# ══════════════════════════════════════════════════════════════════════════════

def test_character_tables(tol: float = 1e-10, verbose: bool = True) -> bool:
    '''A group's table agrees with its named table and is orthogonal.'''
    ok = True
    for pg in [twod.C2(), twod.C3(), twod.C4(), twod.C6(),
               twod.D3(), twod.D4(), twod.D6()]:
        ops = list(pg)
        generic = twod.group_of(ops)
        named = np.array([[pg.character(a, op) for op in ops] for a in pg.all_irrps()])
        auto = np.array([[generic.character(a, op) for op in ops]
                         for a in generic.all_irrps()])
        # same set of rows, possibly under another name
        same = (len(named) == len(auto)
                and all(any(np.allclose(row, other) for other in auto) for row in named))
        gram = auto @ auto.conj().T
        ortho = np.allclose(gram, len(ops) * np.eye(len(auto)), atol=tol)
        dims = sum(generic.irrep_dim(a) ** 2 for a in generic.all_irrps())
        sumsq = dims == len(ops)
        ok &= same and ortho and sumsq
        if verbose:
            print(f"  {'✓' if same and ortho and sumsq else 'FAIL'}  {type(pg).__name__}: generic table = named table {same}, orthogonal {ortho}, Σd² = {dims} = |G| {sumsq}")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
# 3. sectors
# ══════════════════════════════════════════════════════════════════════════════

def test_sector_spectra(verbose: bool = True, tol: float = 1e-9) -> bool:
    '''Union of the sector spectra is the full spectrum, and Σ dim = dim H.'''
    ok = True
    for label, N1, N2, pg, a1, a2 in CASES:
        m = heisenberg(N1, N2, pg, a1, a2)
        direct = np.sort(reference.spectrum(reference.hamiltonian(m)))
        n_states = len(direct)
        for spin_flip in (False, True):
            sectors = m.build_sectors(spin_flip=spin_flip)
            ev = np.sort(np.concatenate(
                [np.linalg.eigvalsh(s.hamiltonian.toarray()) for s in sectors.values()]))
            dim = sum(s.dim for s in sectors.values())
            good = (len(ev) == n_states and dim == n_states
                    and np.max(np.abs(ev - direct)) < tol)
            ok &= good
            if verbose:
                print(f"  {'✓' if good else 'FAIL'}  {label}{' + F' if spin_flip else ''}: {len(sectors)} sectors, Σ dim = {dim}/{n_states}, max |ΔE| = {np.max(np.abs(ev - direct)):.1e}")
    return ok


def test_sector_labels(tol: float = 1e-8, verbose: bool = True) -> bool:
    '''Every sector vector carries the labels that the sector claims. For each column v of a sector basis: ``<v|U(t)|v> = χ_k(t)`` for every translation, ``<v|U(r)|v> = χ_α(r)`` for every r in the little group (only for one-dimensional α), ``Π_α v = v`` and ``Π_β v = 0`` for β ≠ α, and ``<v|F|v> = s`` for the spin-flip parity.'''
    ok = True
    for label, N1, N2, pg, a1, a2 in CASES:
        m = heisenberg(N1, N2, pg, a1, a2)
        states = reference.basis_states(m)
        s2i = {state: row for row, state in enumerate(states)}
        sectors = m.build_sectors(spin_flip=True)
        worst = 0.0
        for key, sector in sectors.items():
            k, alpha, s = key
            lg, _ = m.little_group(k)
            ops = list(lg.group)
            for column in range(sector.dim):
                v = np.asarray(sector.basis[:, column].todense()).ravel()
                # momentum
                for t in m.tr_group:
                    overlap = np.vdot(v, apply_operator(
                        m, action_translation(m, t), states, s2i, v))
                    worst = max(worst, abs(overlap - m.tr_group.character(k, t)))
                # point group: one-dimensional irreps are diagonal on the sector
                for op in ops:
                    if lg.group.irrep_dim(alpha) != 1:
                        continue
                    overlap = np.vdot(v, apply_operator(
                        m, action_point_group(m, op), states, s2i, v))
                    worst = max(worst, abs(overlap - lg.group.character(alpha, op)))
                if lg.group.irrep_dim(alpha) > 1:
                    for beta in lg.group.all_irrps():
                        u = np.zeros_like(v)
                        for op in ops:
                            u += np.conj(lg.group.character(beta, op)) * apply_operator(
                                m, action_point_group(m, op), states, s2i, v)
                        u *= lg.group.irrep_dim(beta) / len(ops)
                        worst = max(worst, np.linalg.norm(
                            u - (v if beta == alpha else 0.0)))
                # spin flip
                overlap = np.vdot(v, apply_operator(
                    m, action_flip(m), states, s2i, v))
                worst = max(worst, abs(overlap - s))
        good = worst < tol
        ok &= good
        if verbose:
            print(f"  {'✓' if good else 'FAIL'}  {label}: sector labels hold, max deviation = {worst:.1e}")
    return ok


def test_dimensions_from_characters(tol: float = 1e-8, verbose: bool = True) -> bool:
    '''Sector dimensions recomputed from characters. ``dim H_{k,α} = (d_α/|G_k|) Σ_r χ_α*(r) Tr_{H_k}(U_r)``, where the trace is taken over the momentum sector only; this is independent of how the isotypic basis is built and catches a wrong little group or a dropped Bloch phase.'''
    ok = True
    for label, N1, N2, pg, a1, a2 in CASES:
        m = heisenberg(N1, N2, pg, a1, a2)
        sectors = m.build_sectors()
        for k in m.tr_group.all_momenta():
            lg, _ = m.little_group(k)
            ops = list(lg.group)
            basis = kernel.basis_of(m, None)
            translations = kernel.translations(m)
            orbits = _edkern.sector_map(basis, translations)
            characters = [complex(m.tr_group.character(k, t)) for t in m.tr_group]
            sector = _edkern.sector_subset(orbits, characters)
            if sector.orbits == 0:
                continue
            traces = {}
            for op in ops:
                element = m.point_group.index(op)
                site = m.on_sites(element)
                local = [m.on_locals(element, index)
                         for index in range(m.size_of_unit_cell)]
                action = kernel.monomial_of(m, site, local)
                perm = _edkern.action_on_orbits(basis, sector, action, characters)
                count = len(perm.act)
                traces[tuple(np.asarray(op, dtype=float).ravel().round(8))] = float(np.real(
                    np.sum([perm.phase[x] for x in range(count) if perm.act[x] == x])))
            for alpha in (['A'] if len(ops) == 1 else lg.group.all_irrps()):
                d = 1 if len(ops) == 1 else lg.group.irrep_dim(alpha)
                expected = 0.0
                for op in ops:
                    chi = 1.0 if len(ops) == 1 else lg.group.character(alpha, op)
                    key = tuple(np.asarray(op, dtype=float).ravel().round(8))
                    expected += np.conj(chi) * traces[key]
                expected = float(np.real(expected) * d / len(ops))
                found = sectors[(k, alpha, None)].dim if (k, alpha, None) in sectors else 0
                if abs(expected - found) > tol:
                    ok = False
                    if verbose:
                        print(f"  FAIL  {label}: dim (k={k}, α={alpha}) = {found} but {expected:.6f} from characters")
        if verbose and ok:
            print(f"  ✓  {label}: sector dimensions match the character formula")
    return ok


def test_rejects_bad_groups(verbose: bool = True) -> bool:
    '''Operations that are not symmetries of the torus must be refused.'''
    ok = True
    checks = [
        ('C4 on a 4x2 torus', lambda: Model(2, [(A1, 4), (A2, 2)],
                                            {('A', 0): np.array([0., 0.])},
                                            point_group=twod.C4())),
        ('D6 on a square lattice', lambda: Model(2, [(A1, 3), (A2, 3)],
                                                 {('A', 0): np.array([0., 0.])},
                                                 point_group=twod.D6())),
        ('C3 minus C3^2', lambda: Model(2, [(A1, 3), (A2, 3)],
                                        {('A', 0): np.array([0., 0.])},
                                        point_group=twod.group_of(
                                            [np.eye(2), twod.rotation(2 * np.pi / 3)]))),
    ]
    for label, build in checks:
        try:
            build()
        except ValueError as error:
            if verbose:
                print(f"  ✓  {label}: refused ({str(error)[:60]}…)")
        else:
            ok = False
            if verbose:
                print(f"  FAIL  {label}: accepted, but it is not a symmetry")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
# 4. multi-site cells, species and non-symmorphic elements
# ══════════════════════════════════════════════════════════════════════════════

def test_multi_site_cells(verbose: bool = True) -> bool:
    '''Species, sublattice exchange and an affine (glide) element. A symmetry operation may exchange sites of the *same species*: the two sublattices of a honeycomb are exchanged by the sixfold rotation. It may not exchange sites of different species, and it may carry a fractional translation, which is what a glide plane is.'''
    ok = True
    a1 = np.array([1., 0.])
    a2 = np.array([0.5, np.sqrt(3.) / 2.])
    bond = (a1 + a2) / 3.
    centre = (a1 + a2) / 2.          # a hexagon centre of the honeycomb

    # (i) same species: the sixfold rotation is a symmetry and swaps the sublattices
    cell = {('C', 0): -bond / 2. - centre, ('C', 1): +bond / 2. - centre}
    model = Model(2, [(a1, 6), (a2, 6)], cell, point_group=twod.D6())
    distinct = len({tuple(model.on_sites(element))
                    for element in range(len(model._operations))})
    swap = distinct == len(list(twod.D6()))
    # sites alternate between the two sublattices, so a swap sends even to odd
    rotation = AffineAction(np.asarray(list(model.point_group)[1], dtype=float),
                            model.space_group.section[1])
    swaps = int(site_map(rotation, model.lattice)[0]) % 2 == 1
    ok &= swap and swaps
    if verbose:
        print(f"  {'✓' if swap and swaps else 'FAIL'}  honeycomb, one species: {distinct}/{len(list(twod.D6()))} distinct permutations, the 60° rotation exchanges the sublattices {swaps}")

    # (ii) different species: exchanging them is not a symmetry
    cell = {('C', 0): -bond / 2. - centre, ('O', 1): +bond / 2. - centre}
    rejected = False
    try:
        Model(2, [(a1, 6), (a2, 6)], cell, point_group=twod.D6())
    except ValueError:
        rejected = True
    ok &= rejected
    if verbose:
        print(f"  {'✓' if rejected else 'FAIL'}  honeycomb with two species: the sublattice exchange is refused")

    # (iii) a glide: reflection in x followed by half a cell along y.  The
    # geometry layer expresses it and its square is the translation by one cell;
    # the model takes the affine list as a space group and the projective
    # little groups go through the central extension.
    glide = AffineAction(np.array([[-1., 0.], [0., 1.]]), np.array([0., 0.5]))
    square = compose_affine(glide, glide)
    is_translation = bool(np.allclose(square.rotation, np.eye(2))
                          and np.allclose(square.translation, [0., 1.]))
    # on a torus one cell tall the square of the glide is the identity
    cell = {('C', 0): np.array([0., 0.]), ('C', 1): np.array([0., 0.5])}
    lattice = Lattice([(np.array([1., 0.]), 4), (np.array([0., 1.]), 1)], cell)
    permutation = from_lattice_action(glide, lattice)
    accepted = np.array_equal(compose_site(permutation, permutation),
                              np.arange(lattice.size_of_unit_cell))
    affine_identity = AffineAction.from_matrix(np.eye(2), 2)
    affine_model = Model(2, [(np.array([1., 0.]), 4), (np.array([0., 1.]), 1)], cell,
                         point_group=[affine_identity, glide])
    accepted_by_model = len(affine_model._operations) == 2
    ok &= is_translation and accepted and accepted_by_model
    if verbose:
        print(f"  {'✓' if is_translation and accepted and accepted_by_model else 'FAIL'}  glide on a two-site cell: glide^2 is the translation {square.translation.tolist()} {is_translation}, the geometry action is a permutation with square one {accepted}, and the model accepts the affine list {accepted_by_model}")

    # (iv) moving the origin has to move the site lookup with the coordinates: the
    # identity must still act as the identity afterwards, or every operation is
    # read as a translation by the old centre
    lattice = Lattice([(a1, 3), (a2, 3)], {('A', 0): np.zeros(2)})
    lattice.set_center_at(4)
    identity = site_map(AffineAction.from_matrix(np.eye(2), 2), lattice)
    centred = np.array_equal(identity, np.arange(lattice.size_of_unit_cell))
    ok &= centred
    if verbose:
        print(f"  {'✓' if centred else 'FAIL'}  set_center_at: the identity still acts as the identity on the recentred lattice {centred}")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
# 5. orbitals: a non-trivial local action
# ══════════════════════════════════════════════════════════════════════════════

def build_two_orbital_model() -> Model:
    '''Heisenberg on a 2x2 torus, with two p-like orbitals on every site. The local space is ``orbital ⊗ spin`` of dimension four and the orbital pair transforms as a circular doublet ``(x ± iy)``, so a rotation gives a phase and a reflection swaps the pair -- monomial in both cases. The Hamiltonian is the identity on the orbital factor, hence invariant under ``P ⊗ R``.'''
    spin = np.eye(2, dtype=complex)
    pauli = [np.array([[0., 1.], [1., 0.]], dtype=complex),
             np.array([[0., -1j], [1j, 0.]], dtype=complex),
             np.array([[1., 0.], [0., -1.]], dtype=complex)]
    local_ops = [np.kron(spin, p) for p in pauli]
    model = Model(4, [(A1, 2), (A2, 2)], {('C', 0): np.array([0., 0.])},
                  point_group=twod.D4(),
                  orbital_mixing={'C': lambda rot: np.kron(circle_doublet(1)(rot), spin)},
                  local_charge=(0, 1, 0, 1))
    model.add_coupling(Coupling(4, (0, 1), (local_ops[0], local_ops[0]),
                                (local_ops[1], local_ops[1]),
                                (local_ops[2], local_ops[2])))
    if not any(tuple(sorted(c.sites)) == (0, 2) for c in model.couplings):
        model.add_coupling(Coupling(4, (0, 2), (local_ops[0], local_ops[0]),
                                    (local_ops[1], local_ops[1]),
                                    (local_ops[2], local_ops[2])))
    return model


def test_orbital_mixing(tol: float = 1e-9, verbose: bool = True) -> bool:
    '''A non-trivial local action: spectra, sector labels and the group law. The local action is a phase per orbital, so the only thing that can go wrong is the phase itself -- which is exactly what the sector labels and the group-law check test.'''
    model = build_two_orbital_model()
    states = reference.basis_states(model)
    s2i = {state: row for row, state in enumerate(states)}
    direct = np.sort(reference.spectrum(reference.hamiltonian(model)))
    sectors = model.build_sectors()
    ev = np.sort(np.concatenate(
        [np.linalg.eigvalsh(sec.hamiltonian.toarray()) for sec in sectors.values()]))
    dim = sum(sec.dim for sec in sectors.values())
    spectra = (len(ev) == len(direct) == dim
               and np.max(np.abs(ev - direct)) < tol)

    # sector labels, with the full action (site permutation times local phase)
    worst = 0.0
    for key, sector in sectors.items():
        k, alpha, _ = key
        lg, _ = model.little_group(k)
        for column in range(sector.dim):
            v = np.asarray(sector.basis[:, column].todense()).ravel()
            for op in list(lg.group):
                if lg.group.irrep_dim(alpha) != 1:
                    continue
                overlap = np.vdot(v, apply_operator(
                    model, action_point_group(model, op), states, s2i, v))
                worst = max(worst, abs(overlap - lg.group.character(alpha, op)))
    labels = worst < tol

    # group law: U(a) U(b) = U(ab) on the computational basis
    pairs_ok = True
    probe = [states[0], states[len(states) // 3], states[-1]]
    group = model.point_group.group
    for first, second in product(range(len(model._operations)), repeat=2):
        target = group.multiply(first, second)
        ua, ub = action_point_group(model, first), action_point_group(model, second)
        uab = action_point_group(model, target)
        for state in probe:
            after_b, phase_b = action_on_state(ub[0], ub[1], state)
            twice, phase_a = action_on_state(ua[0], ua[1], after_b)
            once, phase_once = action_on_state(uab[0], uab[1], state)
            pairs_ok &= (twice == once and abs(phase_a * phase_b - phase_once) < 1e-10)
    ok = spectra and labels and pairs_ok
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  two p-like orbitals, D4: {len(sectors)} sectors, Σ dim = {dim}/{len(direct)}, max |ΔE| = {np.max(np.abs(ev - direct)):.1e}, labels {worst:.1e}, group law {pairs_ok}")
    return ok


def test_star_replication(verbose: bool = True) -> bool:
    """``spectra`` solves one momentum per star and copies the levels to the star. Two things are checked. The copy is right only if the little groups' irreps are matched through the conjugation, not through their labels (B1 at one momentum can be B2 at another), so the block spectra of the matched sectors must agree at every momentum of the star. And the levels ``spectra`` returns must be eigenvalues of the sector's block, with the lowest one exact."""
    ok = True
    worst = 0.0
    sectors = 0
    for model, sztot in ((heisenberg(4, 4, twod.D4()), 8),
                         (heisenberg(3, 3, twod.D6(), T1, T2), None)):
        blocks = model.build_sectors(sztot=sztot)
        levels = model.spectra(sztot=sztot, count=2)
        ok &= set(levels) == set(blocks)
        representatives = model.star_representatives()
        # the matched sectors of a star must have the same block spectrum
        for k0 in set(representatives.values()):
            little, _ = model.little_group(k0)
            for k in representatives:
                if representatives[k] != k0 or tuple(k) == k0:
                    continue
                for alpha0 in little.group.all_irrps():
                    key0 = (k0, alpha0, None)
                    key = (tuple(k), model._irrep_in_star(k0, tuple(k), alpha0), None)
                    if key0 not in blocks or key not in blocks:
                        continue
                    first = np.sort(np.linalg.eigvalsh(blocks[key0].hamiltonian.toarray()))
                    second = np.sort(np.linalg.eigvalsh(blocks[key].hamiltonian.toarray()))
                    if len(first) != len(second):
                        ok = False
                        continue
                    worst = max(worst, float(np.max(np.abs(first - second))))
        # and what spectra returns must be levels of the sector
        for key, values in levels.items():
            dense = np.sort(np.linalg.eigvalsh(blocks[key].hamiltonian.toarray()))
            distance = np.min(np.abs(np.asarray(values)[:, None] - dense[None, :]), axis=1)
            worst = max(worst, float(np.max(distance)))
            ok &= abs(float(np.sort(values)[0]) - float(dense[0])) < 1e-8
            sectors += 1
    ok &= worst < 1e-8
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  star replication: {sectors} sectors over two lattices, matched block spectra and returned levels agree, max deviation {worst:.1e}")
    return ok


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════

def test_affine_space_group(verbose: bool = True) -> bool:
    """A space group given by affine elements: a glide on a two-site cell. The glide maps the two sites of the cell onto each other, so it is a symmetry of a cell with two sites but not of a monatomic lattice. On a torus one cell tall its square is a supercell translation and the cocycle of every little group is trivial; on a torus two cells tall its square is a lattice translation, and the little group at ``k_y = N_y / 2`` has the cocycle ``omega(g, g) = -1``, whose characters come from the central extension. Both decompositions are compared with the direct spectrum."""
    a1 = np.array([1., 0.])
    a2 = np.array([0., 1.])
    cell = {('C', 0): np.array([0., 0.]), ('C', 1): np.array([0., 0.5])}
    glide = AffineAction(np.array([[-1., 0.], [0., 1.]]), np.array([0., 0.5]))
    identity = AffineAction.from_matrix(np.eye(2), 2)
    up = np.array([[0., 0.], [1., 0.]])
    down = up.T

    short = Model(2, [(a1, 4), (a2, 1)], cell, point_group=[identity, glide])
    short.add_coupling(Coupling(2, (0, 1), (up, down), (down, up)))
    little, _ = short.little_group((0, 0))
    ordinary = not np.any(short.space_group.little_cocycle(little, (0, 0))[0])
    direct = np.sort(reference.spectrum(reference.hamiltonian(short, 4)))
    sectors = short.build_sectors(sztot=4)
    values = np.sort(np.concatenate(
        [np.linalg.eigvalsh(sector.hamiltonian.toarray()) for sector in sectors.values()]))
    first = ordinary and len(values) == len(direct) \
        and np.max(np.abs(values - direct)) < 1e-9

    square = Model(2, [(a1, 2), (a2, 2)], cell, point_group=[identity, glide])
    square.add_coupling(Coupling(2, (0, 1), (up, down), (down, up)))
    little, _ = square.little_group((0, 1))
    exponents, _ = square.space_group.little_cocycle(little, (0, 1))
    projective = bool(np.any(exponents))
    direct = np.sort(reference.spectrum(reference.hamiltonian(square, 4)))
    sectors = square.build_sectors(sztot=4)
    values = np.sort(np.concatenate(
        [np.linalg.eigvalsh(sector.hamiltonian.toarray()) for sector in sectors.values()]))
    projective_keys = {key for key in sectors if key[0] == (0, 1)} == {
        ((0, 1), '0', None), ((0, 1), '1', None)}
    second = projective and projective_keys and len(values) == len(direct) \
        and np.max(np.abs(values - direct)) < 1e-9
    # the spin flip commutes with this model, so its parity refines the
    # projective sectors as well: the doubled group is G_k x Z_2 either way
    flipped = square.build_sectors(sztot=4, spin_flip=True)
    values = np.sort(np.concatenate(
        [np.linalg.eigvalsh(sector.hamiltonian.toarray())
         for sector in flipped.values()]))
    third = len(values) == len(direct) and np.max(np.abs(values - direct)) < 1e-9

    ok = first and second and third
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  affine space group: glide on a two-site cell, the one-cell torus has a trivial cocycle and reproduces the direct spectrum {first}; the two-cell torus has omega(g, g) = -1, the projective labels at the zone boundary {projective_keys}, and its decomposition reproduces the spectrum {second}; the spin-flip parities refine it too {third}")
    return ok


def test_space_group(verbose: bool = True) -> bool:
    '''The lattice group as an extension of the point group by the translations. The section of the glide model has one lift per point-group element; its cocycle at ``(g, g)`` is the lattice translation the glide squares to, the little group at the zone boundary carries its momentum character, and a translation that is not a lattice vector is refused as a section.'''
    a1 = np.array([1., 0.])
    a2 = np.array([0., 1.])
    cell = {('C', 0): np.array([0., 0.]), ('C', 1): np.array([0., 0.5])}
    glide = AffineAction(np.array([[-1., 0.], [0., 1.]]), np.array([0., 0.5]))
    identity = AffineAction.from_matrix(np.eye(2), 2)
    model = Model(2, [(a1, 2), (a2, 2)], cell, point_group=[identity, glide])
    extension = model.space_group
    accepted = extension.check() is None
    square = extension.cocycle(1, 1) == (0, 1)
    section_ok = (np.allclose(extension.section[0], [0., 0.])
                  and np.allclose(extension.section[1], [0., 0.5]))
    labels_ok = np.array_equal(
        extension.on_labels(1),
        label_action(list(model.point_group)[1], model.lattice.supercell_vectors))
    little, _ = extension.little_group((0, 1))
    exponents, _ = extension.little_cocycle(little, (0, 1))
    projective = bool(np.any(exponents))
    refused = False
    try:
        SpaceGroup(model.point_group, model.lattice.translations,
                   np.array([[0., 0.], [0., 0.3]]))
    except ValueError:
        refused = True
    ok = accepted and square and section_ok and labels_ok and projective and refused
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  space-group record: section accepted {accepted}, glide squared is the cocycle {square}, the section is the glide's translation {section_ok}, the label action {labels_ok}, the little cocycle at the zone boundary {projective}, and a non-lattice section refused {refused}")
    return ok


def test_symmetry_guards(verbose: bool = True) -> bool:
    """The guards around spin_flip and the two-dimensional scope. A uniform spin-flip-odd field is symmetrized by ``add_coupling`` but still does not commute with F, so resolving the parity has to raise; a charge assignment the spin flip maps onto itself must not be refused; and a three-dimensional lattice is refused by Model with the right scope."""
    failures = []
    field = Model(2, [(A1, 2), (A2, 2)], {('A', 0): np.array([0., 0.])},
                  point_group=twod.D4())
    field.add_coupling(Coupling(2, (0,), (Z,)))
    try:
        field.build_sectors(spin_flip=True)
    except ValueError:
        pass
    else:
        failures.append('a spin-flip-odd field was accepted with spin_flip=True')
    orbital = Model(4, [(A1, 2), (A2, 2)], {('C', 0): np.array([0., 0.])},
                    point_group=twod.D4(), local_charge=(0, 1, 0, 1))
    try:
        list(orbital.sector_specs(sztot=2, spin_flip=True))
    except ValueError:
        failures.append('a self-conjugate charge sector was refused')
    # a local action that does not commute with the flip is not a representation
    # of G x Z_2: the spin flip has to be refused even though the charge sector is
    # self-conjugate and the Hamiltonian is empty
    shift = np.array([[0., 0., 0., 1.], [1., 0., 0., 0.],
                      [0., 1., 0., 0.], [0., 0., 1., 0.]])

    def twist(rot):
        power = int(round((np.arctan2(rot[1, 0], rot[0, 0]) % (2 * np.pi))
                          / (np.pi / 2))) % 4
        return np.linalg.matrix_power(shift, power)

    non_commuting = Model(4, [(A1, 2), (A2, 2)], {('C', 0): np.array([0., 0.])},
                          point_group=twod.C4(), orbital_mixing={'C': twist},
                          local_charge=(0, 1, 0, 1))
    try:
        list(non_commuting.sector_specs(sztot=2, spin_flip=True))
    except ValueError:
        pass
    else:
        failures.append('a spin flip that does not commute with the orbitals was accepted')
    three_d = np.array([0., 0., 1.])
    try:
        Model(2, [(A1, 2), (A2, 1), (three_d, 1)], {('A', 0): np.zeros(3)})
    except ValueError:
        pass
    else:
        failures.append('a three-dimensional lattice was accepted')
    # a term added without its conjugate is not a Hermitian operator; the
    # decomposition has to refuse it instead of diagonalizing the wrong operator
    non_hermitian = Model(2, [(A1, 3), (A2, 3)], {('A', 0): np.zeros(2)})
    non_hermitian.add_coupling(Coupling(2, (0, 1),
                                        (np.array([[0., 0.], [1., 0.]]),
                                         np.array([[0., 1.], [0., 0.]]))))
    try:
        non_hermitian.spectra(sztot=2)
    except ValueError:
        pass
    else:
        failures.append('a non-Hermitian Hamiltonian was accepted')
    ok = not failures
    if verbose:
        print(f"  {'✓' if ok else 'FAIL'}  symmetry guards: F-odd field refused, self-conjugate charge accepted, non-commuting flip refused, 3D lattice refused, non-Hermitian Hamiltonian refused"
              + ('' if ok else ': ' + '; '.join(failures)))
    return ok


def main():
    if _edkern is None:
        print('  skipped: the C++ kernel is not built (python cpp/build.py)')
        sys.exit(0)
    checks = [
        ('little groups', lambda: test_little_groups(verbose=False)),
        ('character tables', lambda: test_character_tables(verbose=False)),
        ('bad groups refused', lambda: test_rejects_bad_groups(verbose=False)),
        ('sector spectra', lambda: test_sector_spectra(verbose=False)),
        ('sector dimensions', lambda: test_dimensions_from_characters(verbose=False)),
        ('sector labels', lambda: test_sector_labels(verbose=False)),
        ('star replication', lambda: test_star_replication(verbose=False)),
        ('multi-site cells', lambda: test_multi_site_cells(verbose=False)),
        ('orbital mixing', lambda: test_orbital_mixing(verbose=False)),
        ('symmetry guards', lambda: test_symmetry_guards(verbose=False)),
        ('affine space group', lambda: test_affine_space_group(verbose=False)),
        ('space-group record', lambda: test_space_group(verbose=False)),
    ]
    ok = True
    for name, check in checks:
        passed = check()
        print(f"  {'✓' if passed else 'FAIL'}  {name}")
        ok = ok and passed
    if not ok:
        sys.exit(1)
    print('All point-group tests passed.')

if __name__ == '__main__':
    main()
