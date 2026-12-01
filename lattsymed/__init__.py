'''Exact diagonalisation of lattice models, resolved by the symmetry of the lattice group. The public surface is ``Model`` and ``Coupling``; ``Sector`` and ``SectorSpec`` are the records the decomposition returns.'''

from .model import Coupling, Model, Sector, SectorKey, SectorInfo

__all__ = ['Coupling', 'Model', 'Sector', 'SectorKey', 'SectorInfo']
