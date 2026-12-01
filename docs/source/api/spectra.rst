spectra, nist
=============

Spectra are named in spectroscopic notation (``"C IV"``, as in NIST ASD) or by
charge (``"C3+"``, ``"C 3+"``, ``"C+++"``); both give the same
:class:`~starkzee.spectra.Spectrum`. The names are accepted by ``species=``
(:class:`~starkzee.line_profile.LineProfile`, Doppler broadening),
:meth:`HydrogenicTransition.from_spectrum <starkzee.radiators.HydrogenicTransition.from_spectrum>`,
:func:`~starkzee.single_valence.load_single_valence` and the functions below.

:func:`~starkzee.nist.nist_single_valence` builds the level table of any ion with
one valence electron outside closed shells from NIST ASD, for
:func:`~starkzee.single_valence.single_valence_transition`:

.. code-block:: python

    from starkzee.nist import nist_single_valence
    from starkzee.single_valence import single_valence_transition

    table = nist_single_valence("Mg II")                     # or "Mg+"
    radiator = single_valence_transition(table, 4, 3, B=2.0)  # Mg II 448.1 nm (4f - 3d)

Hydrogenic profile solvers require one bound electron. For example, use
``"C VI"`` for a hydrogenic carbon line and ``"C IV"`` with the single-valence model.

For offline work, pass the rows from :func:`~starkzee.nist.read_nist_levels`
as ``levels=``. The CSV reader accepts energies and uncertainties in eV or
cm⁻¹ and returns both in cm⁻¹. It skips levels with unknown offsets such as
``+x``, including offsets in a separate NIST suffix column.

The download is cached (``STARKZEE_CACHE`` or ``~/.cache/starkzee``). NIST does not
list every level: a radiating shell with a missing l or J is refused, and fine-structure
pairs NIST does not resolve keep one energy (zero interval).

.. automodule:: starkzee.spectra
   :members:

.. automodule:: starkzee.nist
   :members:
