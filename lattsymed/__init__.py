'''
Exact diagonalisation of lattice models, resolved by the symmetry of the lattice.

The public surface is the model and its couplings::

    import numpy as np
    from lattsymed import Coupling, Model
    from lattsymed.geometry import twod

    a1, a2 = np.array([1., 0.]), np.array([0., 1.])
    X = np.array([[0., 1.], [1., 0.]])
    Y = np.array([[0., -1j], [1j, 0.]])
    Z = np.array([[1., 0.], [0., -1.]])

    model = Model(2, [(a1, 4), (a2, 4)], {('A', 0): np.zeros(2)}, point_group=twod.D4())
    model.add_coupling(Coupling(2, (0, 1), (X, X), (Y, Y), (Z, Z)))
    values = model.spectra(sztot=8, count=4)

Everything else here is a layer under that one: ``group`` the finite groups as
integer-indexed multiplication tables with their numeric character tables;
``representation`` a point group (a finite group realized by 2x2 operations) and
the naming of its irreps; ``lattice_action`` the lattice and the translation group;
``hilbert_action`` how an action acts on the basis; ``geometry.twod`` the 2D groups;
``model`` the model; and ``_kernel`` the bridge to the compiled extension, which is
built by ``cpp/build.py`` and imported as ``lattsymed._ext``.
'''

from .model import Coupling, Model, Sector, SectorKey, SectorSpec

__all__ = ['Coupling', 'Model', 'Sector', 'SectorKey', 'SectorSpec']
