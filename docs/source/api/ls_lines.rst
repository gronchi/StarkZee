ls_lines
========

StarkZee reads LS-multiplet line entries in the JSON / dict format of zeemanpb
(a file of entries, or one entry as a dict) and turns them into an
:class:`~starkzee.ls_radiator.LSTransition`:

.. code-block:: python

    from starkzee.ls_lines import ls_line, load_lines
    from starkzee.nist import nist_line

    radiator = ls_line("He I 5876", B=3.0, lines="ls_lines.json")      # an entry in a line file
    entry = nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2P*"))    # an entry from NIST ASD
    radiator = ls_line(entry, B=3.0)

    from starkzee.static_profile import radiator_static_profile
    pi, sp, sm = radiator_static_profile(radiator, 1e19, 10.0, grid_eV, Ti_eV=10.0,
                                         frequency_dependent_width=False)

A measured ``g`` replaces the LS value in the diagonal Zeeman term of its level
(``use_tabulated_g``), as in zeemanpb. The entry has no radial integral; R = 1 a0
(``radial_a0``) gives relative strengths. One term per manifold has no Stark-mixing
partner, and no natural or electron-impact width: give ``electron_widths_eV`` or use
per-component Doppler profiles (``frequency_dependent_width=False`` with ``Ti_eV``),
otherwise the profile solver raises an error. For all 60 lines of zeemanpb's ``ls_lines.json`` at 0.5, 3 and 8 T, with
and without the tabulated g, the components of these radiators agree with zeemanpb:
wavenumbers to 2e-7 cm⁻¹ and relative strengths to 5e-10.

.. automodule:: starkzee.ls_lines
   :members:
