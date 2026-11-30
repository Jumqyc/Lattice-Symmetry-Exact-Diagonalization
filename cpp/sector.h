#pragma once

#include <complex>
#include <vector>

#include "base_types.h"
#include "hamiltonian.h"
#include "hilbert.h"

namespace ed {

/**
 * @detail Inside one momentum sector a symmetry operation acts as a phased
 *         permutation of the adapted basis: it sends one column onto one column
 *         and multiplies by a phase.  That phase is the Bloch phase of the
 *         change of orbit representative, times whatever the local orbitals
 *         contribute, and it is part of the representation -- dropping it makes
 *         the projector wrong.
 * @short A phased permutation of the columns of a momentum sector.
 */
struct PhasedPermutation {
    std::vector<int> act;              // act[x]: column that column x is sent to
    std::vector<Complex> phase;        // coefficient of that column
};



/**
 * @detail The isotypic component of one irrep is a direct sum over the orbits of
 *         the little group: the projector commutes with the group and the group
 *         permutes the columns inside an orbit, so no orbit mixes with another.
 *         Working per orbit keeps every linear algebra step of the size of the
 *         orbit (at most |G|) instead of the size of the sector (up to 2e5 at
 *         5x5), which is what makes a dense M x M projector unnecessary.
 * @short An orthonormal basis of one irrep's subspace, one block per orbit.
 */
struct SectorVectors {
    std::vector<int> start;            // size = #vectors + 1, into the entries
    std::vector<int> columns;          // sector column of every entry
    std::vector<Complex> data;         // coefficient of every entry

    int vectors() const { return static_cast<int>(start.size()) - 1; }
};

/**
 * @param actions the action of every element of the little group on the columns.
 * @param coefficients the projector's coefficients, one per element of *actions*:
 *        the character chi_alpha for the isotypic projector, or the first row
 *        D^alpha_11 of the irrep matrices for the projector onto one row of a
 *        two-dimensional irrep.
 * @param dim dimension d_alpha of the irrep.
 * @param column_count number of columns of the sector.
 * @detail For every orbit the projected vectors
 *         (d_alpha/|G|) sum_r conj(coefficients[r]) U(r) e_x are formed and
 *         orthonormalized in place; the image of the projector is spanned by
 *         them, so this is an orthonormal basis of its image on the orbit.  With
 *         the character as the coefficients that image is the alpha-isotypic
 *         component; with one row of the irrep matrices it is one row of it,
 *         which is what halves the block of a two-dimensional irrep.  The work is
 *         done on the size of the orbit, and the dimension that comes out is
 *         compared against the trace of the projector, which the coefficients
 *         fix: a mismatch means the action and the coefficients disagree.
 * @short Orthonormal basis of the image of one projector.
 * @throws std::runtime_error if the orbit's rank is not the one the coefficients
 *         predict.
 */
SectorVectors projected_basis(const std::vector<PhasedPermutation>& actions,
                              const std::vector<Complex>& coefficients,
                              int dim, int column_count, int threads = 0);







}  // namespace ed

namespace ed {

/**
 * @detail The momentum sector seen as orbit labels: which translation orbit a
 *         state belongs to, and which translation carries the orbit's
 *         representative to it.  That is all the projected product needs -- the
 *         phase of a matrix element is a power of the character at the second
 *         index -- so neither the momentum basis nor the sector Hamiltonian has to
 *         exist as a matrix.
 * @short State -> (orbit, translation) for one momentum sector.
 */
struct SectorMap {
    // one entry per state: the orbit label in the upper bits and the translation
    // that reaches it in the low byte, so the two are read with a single access
    std::vector<int> placement;
    int orbit_of(int state) const { return placement[static_cast<std::size_t>(state)] >> 8; }
    int translation_of(int state) const { return placement[static_cast<std::size_t>(state)] & 0xff; }
    std::vector<int> representative; // the word of every orbit
    std::vector<int> start;          // the states of an orbit: start[o]..start[o + 1]
    std::vector<int> states;
    std::vector<int> stabiliser_start;   // and the translations that fix the orbit
    std::vector<short> stabiliser;
    int orbits = 0;
};

/**
 * @param basis the computational basis.
 * @param translations one action per translation, in character order.
 * @detail Walks the basis once: every orbit is collected, its representative is
 *         the smallest word in it, and the translation that reaches each of its
 *         states is recorded -- the representative is what fixes the column's
 *         phase, since the weight of a state is the character over the square root
 *         of the orbit's size.
 * @short Label the translation orbits of a momentum sector.
 */
SectorMap sector_map(const Basis& basis, const std::vector<MonomialAction>& translations);

/**
 * @param full the orbit labels, as sector_map builds them.
 * @param characters the character of the momentum at every translation.
 * @detail An orbit whose column vanishes for this momentum -- the character is
 *         nontrivial on the orbit's stabiliser -- is dropped and its states are
 *         labelled -1, so the product skips the images that fall in it.  This is
 *         the same selection the momentum basis makes when it discards a column of
 *         vanishing norm.
 * @short Restrict the orbit labels to one momentum.
 */
SectorMap sector_subset(const SectorMap& full, const std::vector<Complex>& characters);

/**
 * @param basis the computational basis.
 * @param couplings the terms of the Hamiltonian.
 * @param sector the orbit labels of the momentum sector.
 * @param characters the character of the momentum at every translation.
 * @param vector the sector vector, one entry per orbit.
 * @param threads how many workers to use; 0 means one per hardware thread.
 * @detail One row per orbit: the Hamiltonian is applied to the orbit's
 *         representative term by term, and each image contributes to the orbit it
 *         belongs to, weighted by the character at the translation that reaches
 *         it.  A term is applied to a ket, so the entry that comes back is the
 *         column element; the row element is its conjugate, which is the same
 *         number for the Hermitian operators this product is for.  No basis matrix
 *         and no sector Hamiltonian is ever formed, which is what lets a lattice
 *         too large for either of them be handled.
 * @short The product with one momentum's Hamiltonian, in the space of orbit labels.
 */
std::vector<Complex> sector_apply(const Basis& basis, const std::vector<CouplingTerm>& couplings,
                                  const SectorMap& sector, const std::vector<Complex>& characters,
                                  const std::vector<Complex>& vector, int threads = 0);

/**
 * @param basis the computational basis.
 * @param sector the orbit labels of a momentum sector.
 * @param action one band of the little group, as a monomial action on states.
 * @param characters the character of the momentum at every translation.
 * @detail The action of a little-group element on the *orbits*: the label a state
 *         belongs to is taken to the label its image belongs to, with the phase the
 *         action gives it, times the character of the translation that reaches the
 *         image -- which the sector's placement word already records, so the factor
 *         is a lookup.  One entry per orbit is enough, because the action commutes
 *         with translations, and with it the little-group projection needs no basis
 *         matrix.
 * @short One little-group element acting on the orbit labels.
 */
PhasedPermutation action_on_orbits(const Basis& basis, const SectorMap& sector,
                                   const MonomialAction& action,
                                   const std::vector<Complex>& characters);

/**
 * @param basis the computational basis.
 * @param couplings the terms of the Hamiltonian.
 * @param sector the orbit labels of the momentum sector.
 * @param characters the character of the momentum at every translation.
 * @param vectors the adapted vectors of one irreducible sector, as coefficients on
 *        the orbits.
 * @param vector the sector vector, one entry per adapted vector.
 * @param threads how many workers to use; 0 means one per hardware thread.
 * @detail ``V^T B^T H B V`` applied to a vector, with neither ``B V``, ``B^T H B``
 *         nor the block written down: the vector is expanded into the states of the
 *         adapted orbits, the Hamiltonian is applied term by term, and the result
 *         is projected back.  The two state-space vectors that the expansion needs
 *         are the only large objects.
 * @short The Hamiltonian of one sector, applied matrix-free.
 */
std::vector<Complex> sector_apply_block(const Basis& basis,
                                        const std::vector<CouplingTerm>& couplings,
                                        const SectorMap& sector,
                                        const std::vector<Complex>& characters,
                                        const SectorVectors& vectors,
                                        const std::vector<Complex>& vector, int threads = 0);

/**
 * @param basis the computational basis.
 * @param couplings the terms of the Hamiltonian.
 * @param sector the orbit labels of the momentum sector.
 * @param characters the character of the momentum at every translation.
 * @param vectors the adapted vectors of one irreducible sector.
 * @param threads how many workers to use; 0 means one per hardware thread.
 * @detail The block written down once, ``V^T B^T H B V``, with the momentum
 *         Hamiltonian never formed: the adapted vectors are expanded into states
 *         (the only large object is that listing), the Hamiltonian is applied to
 *         each column, and every image is scattered through the same listing.  The
 *         price against building ``B^T H B`` first is ``|G_k|`` times the term
 *         applications -- the adapted vectors are delocalised over the little
 *         group -- and the saving is the sector Hamiltonian itself, which is the
 *         object that does not fit once the lattice gets large.
 * @short The block of one sector, built without the sector Hamiltonian.
 */
SparseMatrix sector_block(const Basis& basis, const std::vector<CouplingTerm>& couplings,
                          const SectorMap& sector, const std::vector<Complex>& characters,
                          const SectorVectors& vectors, int threads = 0);

/**
 * @param basis the computational basis.
 * @param couplings the terms of the Hamiltonian.
 * @param sector the orbit labels of one momentum sector.
 * @param characters the character of the momentum at every translation.
 * @param vectors the adapted vectors of one sector, as coefficients on the orbits.
 * @param cache build the block once, or apply the sector operator matrix-free.
 * @param count how many eigenvalues, smallest first.
 * @param iterations the budget, in steps of the recurrence, over all cycles.
 * @param tolerance convergence threshold on the residual.
 * @param threads how many workers to use; 0 means one per hardware thread.
 * @detail One sector is one operator: either its block is written down once and
 *         diagonalized, or the same product is applied term by term.  The flag
 *         chooses the materialization, not the meaning of the result; the
 *         eigenvalues are those of the same operator either way.
 * @short Lowest eigenvalues of one sector.
 * @throws std::runtime_error if a requested Ritz value is not converged.
 */
std::vector<double> lowest_eigenvalues_sector(const Basis& basis,
                                              const std::vector<CouplingTerm>& couplings,
                                              const SectorMap& sector,
                                              const std::vector<Complex>& characters,
                                              const SectorVectors& vectors, bool cache,
                                              int count, int iterations = 200,
                                              double tolerance = 1e-10, int threads = 0);

/**
 * @param basis the computational basis.
 * @param sector the orbit labels of the momentum sector.
 * @param characters the character of the momentum at every translation.
 * @param vectors the adapted vectors of one sector, as coefficients on the orbits.
 * @param threads how many workers to use; 0 means one per hardware thread.
 * @detail The adapted vectors written out in the computational basis, one column
 *         per vector -- what a caller needs to look at a wavefunction, and the only
 *         object here of the size of the basis.
 * @short The adapted vectors of one sector, in the computational basis.
 */
SparseMatrix sector_basis(const Basis& basis, const SectorMap& sector,
                          const std::vector<Complex>& characters,
                          const SectorVectors& vectors, int threads = 0);

}  // namespace ed
