# LattSymED

Exact diagonalisation of lattice models resolved by the symmetry of the lattice:
translation sectors (momentum labels), the little group at each momentum, induced
representations of the point group, monomial orbital actions, and the spin flip.

The group theory, the model description and the API are Python: a group is an
integer multiplication table with a numeric character table, and the little
groups, the induced characters and the star correspondences are read from it.
Everything that loops over states or columns of the Hilbert space is a C++
extension, and the Python side builds nothing but the arrays the kernel takes:
the sectors are produced by the kernel and handed back as sparse matrices.

Every object that scales with the Hilbert space is sparse, and the sector is
carried as one thing: `SectorSpec` holds a sector's key, the induced irrep
dimension `irrep_dim`, the little-group irrep dimension `little_dim`, and the
induced character of the whole lattice group, together with the momentum and
little-group characters that character is built from.  When the spin flip is
resolved the character is the character of `G_latt x Z_2`: the array is doubled,
the first block is parity +1 and the second parity -1.  The projection applies
the two factors separately; the full character is the one object that says which
sector this is.  Nothing of the size of the basis is written down except the
state list and the orbit labels; the block of a sector is either built once
(`cache=True`) or never built (`cache=False`).  Dense matrices appear only in the
tests, where they are the oracle the sparse results are compared against.

## Layout

| path | contents |
| --- | --- |
| `lattsymed/__init__.py` | the public surface: `Model`, `Coupling`, `Sector`, `SectorSpec` |
| `lattsymed/group.py` | finite groups as integer-indexed multiplication tables, with numeric character tables |
| `lattsymed/representation.py` | a point group: a finite group realized by 2x2 operations, its irreps named |
| `lattsymed/lattice_action.py` | `Lattice`, the translation group, affine (space-group) geometry |
| `lattsymed/spacegroup.py` | the lattice group as an extension of the point group by the translations: section, cocycle, little groups |
| `lattsymed/geometry/twod.py` | `C_n` and `D_n` in two dimensions |
| `lattsymed/model.py` | `Model`, `Coupling`, `SectorSpec`, the action values, sectors and their spectra |
| `lattsymed/_kernel.py` | the bridge: the model as the arrays the kernel takes, and back |
| `cpp/` | the kernel: basis, monomial actions, Hamiltonian, sectors, solvers |
| `test/` | one script per layer, each checked against an independent reference |
| `doc/` | the write-up |
| `demo.ipynb` | a tour of the lattice layer |

`Model` works in two dimensions only: the point groups are the finite subgroups
of O(2) built by `geometry.twod`.  A space group may be given as affine elements
-- a rotation plus a fractional translation, which is what a glide or a screw
is -- and the model divides out the translations.  A little group whose cocycle
is trivial is projected as usual; one with a nontrivial cocycle is projected
with the projective characters of its central extension, so the glide's zone
boundary is resolved rather than refused.

The kernel numbers states with an `int` and packs an orbit's translation into one
byte of the same word: a basis past `2^31` states, a lattice with more than 256
translations, or a momentum with more than `2^23` orbits is refused rather than
mislabelled.

## What it computes

```python
model.add_coupling(Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z)))
model.spectra(sztot=8, count=4)                 # the lowest levels, one momentum per star
model.spectra(sztot=8, count=4, cache=False)    # never build it: apply the product per step
model.build_sectors(sztot=8)                    # keep the adapted vectors and the blocks
for spec in model.sector_specs(sztot=8):        # one sector with the whole group's character
    ...
```

`spectra` solves one momentum per star: the blocks at the momenta of a star are
unitarily equivalent, so the levels are computed once and copied to the other
momenta, with the little groups' irreps matched by conjugating the character --
the labels are orientation dependent, so B1 at one momentum can be B2 at another.
Inside a sector it projects onto one row of a two-dimensional little-group irrep
(the other rows are unitarily equivalent), so the internal block is half the size;
the returned list still has one entry per copy of a level.  `build_sectors` builds
every block, isotypic and complete.

A `Coupling` is a **seed**.  `add_coupling` adds the seed and its orbit under the
declared lattice group -- every translation and every distinct point-group image,
with the local operators conjugated by the action's monomial local part -- and
copies the coefficient unchanged to every image.  The contract is one seed per
orbit.  A model that should not be invariant under the declared group is
expressed with a smaller group, not with a literal non-invariant term: the
constructor checks that the monomial actions realize the group: the site
permutation and the local monomial at every site have to compose as the
multiplication table says, including `orbital_mixing`, and the spin flip goes
through the same check as an element of `G x Z_2`.  There is no post-hoc check of
the couplings to repair.  The couplings have to give a
Hermitian operator: `spectra` and `build_sectors` refuse a term whose conjugate
is missing, which would otherwise be diagonalised as if it were Hermitian.

A sector is an irrep of the lattice group; `SectorSpec` carries its induced
character on every element of the group.  The projection is the one sum over the
group's elements, evaluated in the Mackey factorization -- the momentum character
on the translations first, then the little group's on its own elements -- which is
the same projector, split for cost.  `Sector.dim` is the dimension of the block; the two
irrep dimensions on the spec are named separately.  `spin_flip=True` splits each
sector by the parity of the spin flip.  The flip has to commute with every term
and with the group, and it has to preserve the charge sector -- the test is
derived from `local_charge`, not from `physical_dim`; `build_sectors` and
`spectra` raise when it does not.  Resolving the parity doubles the character
into `G_latt x Z_2`, as above.  A `local_charge` may be any integers, including
all positive or all negative; the sector is selected by their total.

## Setup

```sh
uv venv .venv
uv pip install -r requirements.txt
.venv/bin/python cpp/build.py
```

`Model.build_sectors` runs on the kernel through `lattsymed/_kernel.py`.  Sectors
are independent, so the work inside one of them is spread over threads -- the
count is internal, not a public argument.  The kernel releases the interpreter
lock on its heavy entry points (the orbit map, the projections, the blocks and
the eigenvalue solves), so these are real threads and not a formality.  The tests
take their oracle from `test/reference.py`, which writes the computational basis
out with `itertools` and assembles the Hamiltonian densely straight from the
couplings: dense matrices live there and nowhere else.

`cpp/build.py` compiles `cpp/*.cpp` into `lattsymed/_ext<ext>`, which the package
imports as `lattsymed._ext`;
that file is a build artefact and is not committed.  It needs a C++17 compiler
and nothing else: the kernel's linear algebra is sparse, and the only dense
diagonalization it does is its own cyclic Jacobi on the small projected matrix of
the Lanczos recurrence.  Add `--native` to build with `-march=native`.

The build script passes GCC/Clang flags and is checked on Linux; it is not set up
for MSVC or for the macOS link line, and there is no `pyproject.toml` -- the
package is imported from the checkout.

## Tests

Each file is a standalone script, not a pytest module: the checks take a model as
an argument, so pytest would collect them as broken tests.  The seven scripts
together run 39 one-line tests.  Run them from the repository root:

```sh
.venv/bin/python test/test_group.py          # the group core against independent formulas
.venv/bin/python test/test_heisenberg.py     # momentum sectors against direct ED
.venv/bin/python test/test_pointgroup.py     # little groups, sectors, labels, star copies, orbitals
.venv/bin/python test/test_induced_char.py   # induced characters, one momentum per star
.venv/bin/python test/test_chilbert.py       # kernel basis, actions, momentum basis
.venv/bin/python test/test_csector.py        # sector blocks, their spectra, row projection, Lanczos, a complex ring
.venv/bin/python test/test_spin_one.py       # AKLT: spin one, a bulk singlet, edge states
```

`test_chilbert.py` and `test_csector.py` skip themselves when the kernel is not
built.  `bench/state.py --check` compares a fingerprint of four models (per sector
the shape, non-zeros, trace and norm of the block, and the lowest levels) and
prints `0 differences`; it is what to run while changing the kernels.
