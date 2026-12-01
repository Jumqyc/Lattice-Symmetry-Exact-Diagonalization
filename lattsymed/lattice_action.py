'''Geometry of the finite lattice: the translation group and its momentum labels, the sites and their exact position lookup, and the affine operations of a space group.'''

from itertools import product
from typing import TYPE_CHECKING, Iterator, NamedTuple, Optional

import numpy as np
from numpy.typing import NDArray


if TYPE_CHECKING:                    # pragma: no cover - typing only
    import matplotlib.pyplot as plt


# positions are compared after rounding to this many decimals; a symmetry
# operation maps a site onto another site only up to a supercell-lattice vector
_POS_TOL_DIGITS = 8
class TranslationGroup:
    '''The translations ``Z_N1 x ...`` of the supercell; their characters are the momentum labels.'''
    def __init__(self, Nvec: tuple[int, ...],
                 cell_vectors: np.ndarray):
        self.Nvec = Nvec
        self.cell_vectors = cell_vectors

    def __len__(self) -> int:
        return int(np.prod(self.Nvec))

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        for ns in product(*[range(Ni) for Ni in self.Nvec]):
            yield ns

    def translation_vector(self, t: tuple[int, ...]) -> np.ndarray:
        '''The Cartesian translation. Args: t -- translation label. Returns: ``sum t_i a_i``.'''
        return sum(ti * self.cell_vectors[i] for i, ti in enumerate(t))

    def all_momenta(self) -> list[tuple[int, ...]]:
        '''Every momentum label in the Brillouin zone. Returns: the list of labels.'''
        return list(self)

    def momentum_vector(self, k: tuple[int, ...],
                        reciprocal_basis: np.ndarray) -> np.ndarray:
        '''The Cartesian momentum. Args: k -- momentum label; reciprocal_basis -- rows are the reciprocal vectors. Returns: ``sum (k_i/N_i) b_i``.'''
        return np.array(k) @ reciprocal_basis

    def character(self, k: tuple[int, ...],
                  t: tuple[int, ...]) -> complex:
        '''The character of one momentum at one translation: ``chi_k(t) = exp(2*pi*i * sum k_j t_j / N_j)``. Args: k -- momentum label; t -- translation label. Returns: the phase.'''
        phase = 2.0 * np.pi * sum(kj * tj / Nj
                                   for kj, tj, Nj in zip(k, t, self.Nvec))
        return np.exp(1j * phase)


def label_action(op: np.ndarray, supercell_vectors: np.ndarray) -> np.ndarray:
    '''Integer matrix moving the momentum labels under one operation: ``k -> M^T k``. Args: op -- a 2x2 operation; supercell_vectors -- rows are the supercell vectors. Returns: the integer matrix. Raises: ValueError if the operation does not preserve the supercell lattice.'''
    arr = np.asarray(op, dtype=float)
    cell = np.asarray(supercell_vectors, dtype=float)
    M = ((arr @ cell.T).T @ np.linalg.inv(cell)).T
    if not np.allclose(M, np.rint(M), atol=1e-8):
        raise ValueError(
            f"Operation {arr.tolist()} does not preserve the supercell lattice spanned by {cell.tolist()}: it is not a symmetry of this lattice.")
    return np.rint(M).astype(int)


class Lattice:
    '''The finite lattice: the supercell vectors, every site of the unit cell and an exact position lookup.'''

    def __init__(self,
                 supercell_info: list[tuple[np.ndarray, int]],
                 cell_info: dict[tuple[str, int], np.ndarray],
                 MAX_EXTENSION: int = 1):
        '''Build the lattice. Args: supercell_info -- one ``(vector, multiplicity)`` pair per lattice direction; cell_info -- position of every site inside the cell, keyed by ``(species, label)``. Raises: ValueError if the vectors have inconsistent dimensions, if a multiplicity is not a positive integer, or if two sites of one species share a position.'''
        self.spatial_dim = len(supercell_info[0][0])

        if not all(isinstance(vec, np.ndarray) for vec, _ in supercell_info):
            raise TypeError("All supercell vectors must be numpy arrays.")
        if not all(len(vec) == self.spatial_dim for vec, _ in supercell_info):
            raise ValueError("All supercell vectors must have the same dimension {}."
                             .format(self.spatial_dim))
        if not all(isinstance(m, int) and m > 0 for _, m in supercell_info):
            raise ValueError("All multiplicities must be positive integers.")

        self.cell_vectors: NDArray[np.float64] = np.array([vec for vec, _ in supercell_info])
        self.Nvec: NDArray[np.int64] = np.array([m for _, m in supercell_info])
        self.supercell_vectors: NDArray[np.float64] = self.cell_vectors * self.Nvec[:, np.newaxis]
        if not self.cell_vectors.shape == (self.spatial_dim, self.spatial_dim):
            raise ValueError("The number of supercell vectors must match the spatial dimension.")
        self.bz_cellvectors = 2 * np.pi * np.linalg.inv(self.supercell_vectors).T
        # the supercell is translation invariant: its translation group and the
        # momentum labels are a property of the lattice, not of a model
        self.translations = TranslationGroup(tuple(int(n) for n in self.Nvec),
                                             self.cell_vectors)

        self.unit_cell_idx: list[tuple[np.ndarray, str, int]] = []
        for n in product(*[range(m) for _, m in supercell_info]):
            for (s, _), vec in cell_info.items():
                # centering the cell at the origin and giving every atom a unique index
                self.unit_cell_idx.append(
                    (vec + np.array(n) @ self.cell_vectors, s, len(self.unit_cell_idx)))
        self.size_of_unit_cell = len(self.unit_cell_idx)

        self._site_lookup: dict[tuple[str, tuple[float, ...]], int] = {}
        for pos, s, idx in self.unit_cell_idx:
            key = (s, self.position_key(pos))
            if key in self._site_lookup:
                raise ValueError(f"Two sites of type {s!r} occupy the same position {pos}.")
            self._site_lookup[key] = idx

        # periodically extended copy, used for plotting only
        self.extended_cell = []
        for pos, s, idx in self.unit_cell_idx:
            for n in product(range(-MAX_EXTENSION, MAX_EXTENSION + 1),
                             repeat=self.spatial_dim):
                self.extended_cell.append(
                    (pos + np.array(n) @ self.supercell_vectors, s, idx))

    def position_key(self, pos: np.ndarray) -> tuple[float, ...]:
        '''Fractional coordinates of one position. Args: pos -- Cartesian position. Returns: the coordinates in the supercell basis, each reduced to ``[0, 1)`` and rounded, so equal positions compare equal.'''
        frac = np.asarray(pos, dtype=float) @ np.linalg.inv(self.supercell_vectors)
        frac = frac - np.floor(frac + 1e-9)
        return tuple(np.round(frac, _POS_TOL_DIGITS))

    def site_index(self, pos: np.ndarray, s: str) -> int:
        '''The site of one species at one position. Args: pos -- Cartesian position modulo the supercell; s -- the site's species. Returns: the site index. Raises: ValueError if no site of that species is there.'''
        key = (s, self.position_key(pos))
        if key not in self._site_lookup:
            raise ValueError(f"No site of type {s!r} at {np.asarray(pos).round(6).tolist()}.")
        return self._site_lookup[key]

    def plot(self, ax: Optional['plt.Axes'] = None, extend: bool = False) -> 'plt.Axes':
        '''Plot the periodically extended lattice. Args: ax -- the axes to draw on, or ``None`` for the current figure; extend -- draw the periodic copies too. Returns: the axes.'''
        import matplotlib.pyplot as plt      # only the plot needs it

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        if extend:
            for pos, _, idx in self.extended_cell:
                ax.scatter(*pos, color='blue', alpha=0.6)
                ax.text(*pos, str(idx), fontsize=8, ha='center', va='center')
        for pos, _, idx in self.unit_cell_idx:
            ax.scatter(*pos, color='red', alpha=0.8)
            ax.text(*pos, str(idx), fontsize=10, ha='center', va='center', color='white')
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('Lattice Structure')
        return ax

    def set_center_at(self, center: int | np.ndarray):
        '''Move the origin to a site or a position and rebuild the position lookup. Args: center -- a site index, or a Cartesian position.'''
        if isinstance(center, int):
            if not (0 <= center < self.size_of_unit_cell):
                raise ValueError(f"Center index must be between 0 and {self.size_of_unit_cell-1}.")
            center_pos, _, _ = self.unit_cell_idx[center]
        else:
            center_pos = np.asarray(center)
        self.extended_cell = [(pos - center_pos, s, idx) for pos, s, idx in self.extended_cell]
        self.unit_cell_idx = [(pos - center_pos, s, idx) for pos, s, idx in self.unit_cell_idx]
        # the lookup is keyed by position, so it has to be rebuilt from the moved
        # coordinates: a stale one answers every operation with the old labelling
        self._site_lookup = {(s, self.position_key(pos)): idx
                             for pos, s, idx in self.unit_cell_idx}


class AffineAction(NamedTuple):
    '''One affine operation ``x -> R x + t``; the translation is Cartesian and reduced to the unit cell, zero for a symmorphic element.'''
    rotation: np.ndarray
    translation: np.ndarray


    @staticmethod
    def from_matrix(op: np.ndarray, spatial_dim: int) -> 'AffineAction':
        '''An affine element with zero translation from a rotation. Args: op -- a 2x2 rotation; spatial_dim -- expected dimension. Returns: the affine element. Raises: ValueError if the shape is wrong.'''
        arr = np.asarray(op, dtype=float)
        if arr.shape != (spatial_dim, spatial_dim):
            raise ValueError(
                f"Transformation matrix must be of shape ({spatial_dim}, {spatial_dim}), got {arr.shape}.")
        return AffineAction(arr, np.zeros(spatial_dim))

def compose_affine(first: AffineAction, second: AffineAction) -> AffineAction:
    '''The product of two affine elements: ``(R1,t1)(R2,t2) = (R1 R2, t1 + R1 t2)``. Args: first -- the element applied second; second -- the element applied first. Returns: the product.'''
    return AffineAction(first.rotation @ second.rotation,
                        first.translation + first.rotation @ second.translation)


def site_map(action: AffineAction, lattice: Lattice) -> np.ndarray:
    '''The image of every site under one affine operation. Args: action -- the affine element; lattice -- the lattice it acts on. Returns: integer array with the image of every site; raises if the operation does not permute the sites of the lattice.'''
    image = np.zeros(lattice.size_of_unit_cell, dtype=int)
    for pos, s, idx in lattice.unit_cell_idx:
        try:
            image[idx] = lattice.site_index(
                action.rotation @ np.asarray(pos, dtype=float) + action.translation, s)
        except ValueError:
            raise ValueError(
                f"Operation {action.rotation.tolist()} does not map the site {idx} at {np.asarray(pos).round(6).tolist()} onto a site of the supercell: it is not a symmetry of this lattice. Either enlarge the supercell or drop this operation.") from None
    if not np.array_equal(np.sort(image), np.arange(lattice.size_of_unit_cell)):
        raise ValueError(
            f"Operation {action.rotation.tolist()} maps several sites onto the same site: it does not preserve the supercell lattice spanned by {lattice.supercell_vectors.tolist()}.")
    return image
