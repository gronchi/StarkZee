Quick start
===========

The recommended entry point is the :class:`~starkzee.line_profile.LineProfile`
class.  It wraps all solver calls, stores results as attributes, and provides
convenience properties for common observation geometries.

Static, FFM, and discrete calculations default to ``use_empirical_data=True``.
``LineProfile`` selects H, D, or T data from the emitting isotope. Direct
solver calls must supply the matching ``atom``. Set ``use_empirical_data=False``
for analytical energies, shells outside the bundled tables, or ions with
``Z > 1``. Fine-structure tables cover H through n=8, D through n=6, and T
through n=3. Missing levels raise an error rather than silently changing models.
Low-level Hamiltonian functions retain their analytical default and eV units.

Choosing static, FFM, or discrete output
-----------------------------------------

The Python API does not select a model automatically:
:meth:`~starkzee.line_profile.LineProfile.compute_profile` and
:meth:`~starkzee.line_profile.LineProfile.compute_static_profile` always use
the quasi-static-ion solver, whereas
:meth:`~starkzee.line_profile.LineProfile.compute_ffm_profile` explicitly uses
the Frequency Fluctuation Model (FFM).  Use
:meth:`~starkzee.line_profile.LineProfile.compute_discrete` when a stick
spectrum at one specified electric-field configuration is required instead of
a plasma-averaged profile.

.. mermaid::
   :name: model-selection-flowchart

   flowchart TD
       A(["What output do you need?"]) --> B{"Fixed field<br/>configuration (Fz, Fx)?"}

       B -- Yes --> C["compute_discrete(Fz, Fx)"]
       C --> D["Diagonalize upper/lower<br/>Hamiltonians once"]
       D --> E(["Energies, polarizations,<br/>strengths"])

       B -- "No, plasma-<br/>averaged profile" --> G{"Hydrogen-like radiator,<br/>within-shell Stark mixing<br/>only?"}
       G -- No --> H(["Use a model with multi-<br/>electron / inter-shell coupling"])

       G -- Yes --> I{"Ion microfield frozen on the<br/>emission timescale?<br/>(νᵢ ≪ Stark/SDT spread)"}
       I -- Yes --> J["compute_static_profile()"]
       I -- No --> K["compute_ffm_profile()"]
       I -- Unsure --> L["Run both,<br/>compare the line core"]
       L -.-> J
       L -.-> K

       J --> M["π, σ+, σ− profiles"]
       K --> M
       M --> N["Combine for<br/>observation angle"] --> O["Optional instrument<br/>convolution"] --> P(["Observable spectrum"])

       classDef decision fill:#fff3cd,stroke:#c9971d,color:#4a3800
       classDef discreteNode fill:#f0fdfa,stroke:#0d9488,color:#0f3d38
       classDef staticNode fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
       classDef ffmNode fill:#ede9fe,stroke:#7c3aed,color:#3b1f6b
       classDef deadend fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
       classDef terminal fill:#dcfce7,stroke:#16a34a,color:#14532d

       class B,G,I decision
       class C,D discreteNode
       class J staticNode
       class K ffmNode
       class H deadend
       class A,E,P terminal

Here ``ν_i`` denotes the ion jumping rate in energy units (the code multiplies
the rate in s\ :sup:`-1` by :math:`\hbar`).  FFM becomes more relevant as the
ions move faster (larger ``Ti_eV`` and smaller ion mass), and for line cores
whose Stark-dressed structure is not well separated, often at lower magnetic
field or higher principal quantum number.  Density changes both the
microfield distribution and its fluctuation rate, so density alone is not a
universal decision boundary.

When the two regimes are not clearly separated, compare both solvers using
the same ``num_f``, ``num_mu``, ``max_beta``, microfield distribution,
electron model, and Doppler setting.  For the closest implementation-level
comparison, set ``frequency_dependent_width=False`` on the static solver,
because the FFM currently uses one resonance electron-impact width for all
Stark-dressed transitions by default. The optional FFM setting
``sdt_frequency_dependent_width=True`` instead evaluates the electron width at
each SDT center; this is not identical to the static solver's pointwise
observation-frequency width. In the theoretical limit ``ν_i -> 0``, the FFM
reduces to the corresponding static SDT sum when all other settings match.

Both solvers use state-resolved natural damping by default. To reproduce older
StarkZee results that assigned one shell-average radiative lifetime to every
component, pass ``natural_width_mode='shell_average'``. This compatibility
setting affects natural damping only, not the electron-impact-width options.

Basic profile
-------------

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from starkzee.line_profile import LineProfile

    # Hα (n=3→2), DIII-D edge conditions
    lp = LineProfile(n_u=3, n_l=2, B=5.0, Ne_m3=1e20, Te_eV=5.0)

    # Build an energy grid ±3 nm around the line center
    lam0 = lp.E0_wavelength_nm        # ≈ 656.1 nm
    HC   = 1239.84193                  # hc/e  [eV·nm]
    energies = np.linspace(HC/(lam0+3), HC/(lam0-3), 1000)

    lp.compute_profile(energies, num_f=30, num_mu=8,
                       use_screening=True, quadratic_zeeman=False)

    # Observation at 90° to B (transverse): π + ½(σ+ + σ-)
    plt.plot(lp.wavelengths_nm - lam0, lp.profile_transverse, label="90°")

    # Along B (0°): σ+ + σ-
    plt.plot(lp.wavelengths_nm - lam0, lp.profile_parallel,
             ls="--", label="0°")

    plt.xlabel("Δλ  (nm)")
    plt.legend()
    plt.show()

The profile is stored as three polarization components
(``profile_pi``, ``profile_sig_plus``, ``profile_sig_minus``).
Use :meth:`~starkzee.line_profile.LineProfile.profile_at_angle` for
arbitrary observation angle θ.

Discrete transition stick spectrum
-----------------------------------

.. code-block:: python

    lp.compute_discrete(Fz=0.0, Fx=0.0, min_strength=0.0)

    disc = lp.discrete
    print(disc)          # DiscreteTransitions(89 transitions, ...)

    # Sorted by energy; delta_m = m_u - m_l: 0 (π), +1 (σ+, blue-shifted), -1 (σ-, red-shifted)
    for E, dm, S in zip(disc.energy_eV, disc.delta_m, disc.strength):
        print(f"  E={E:.4f} eV  Δm={dm:+d}  |d|²={S:.4e} a₀²")

    transition_rates = disc.einstein_a_s  # s^-1, one per returned transition
    upper_rates = disc.upper_partial_decay_rate_s  # s^-1, one per upper state

The upper-state rates include only the selected lower shell and the
transitions retained by ``min_strength``; they do not define total lifetimes.
Strengths contain no population weights. See :doc:`atomic_api` for
field-free strengths, radial wavefunctions, rate conventions, and Stark-map
plots.

Both ``compute_profile`` and ``compute_discrete`` return ``self``, so they can
be chained:

.. code-block:: python

    lp.compute_profile(energies).compute_discrete()

Balmer series at once
----------------------

.. code-block:: python

    from starkzee.line_profile import LineProfile
    import numpy as np

    lines = [(3,2,"Hα"), (4,2,"Hβ"), (5,2,"Hγ"), (6,2,"Hδ")]
    B, Ne, Te = 5.0, 1e20, 5.0

    profiles = {}
    for n_u, n_l, label in lines:
        lp = LineProfile(n_u=n_u, n_l=n_l, B=B, Ne_m3=Ne, Te_eV=Te)
        HC = 1239.84193
        lam0 = lp.E0_wavelength_nm
        energies = np.linspace(HC/(lam0+2), HC/(lam0-2), 800)
        lp.compute_profile(energies, num_f=30, num_mu=8)
        profiles[label] = lp

Naming ions, and levels from NIST
----------------------------------

Spectra are named in spectroscopic notation or by charge; ``"C IV"``, ``"C3+"`` and
``"C+++"`` are the same ion.

.. code-block:: python

    from starkzee.radiators import HydrogenicTransition
    from starkzee.single_valence import single_valence_transition
    from starkzee.nist import nist_single_valence

    lp = LineProfile(n_u=3, n_l=2, B=2.0, Ne_m3=1e20, Te_eV=5.0, species="D I")
    he2 = HydrogenicTransition.from_spectrum("He II", 4, 3, B=2.0)     # or "He+"
    c4 = single_valence_transition("C3+", 5, 4, B=2.0)                 # bundled C IV table
    mg2 = single_valence_transition(nist_single_valence("Mg II"), 4, 3, B=2.0)   # levels from NIST ASD

LS-multiplet lines in the JSON / dict format of zeemanpb, from a file or from NIST ASD:

.. code-block:: python

    from starkzee.ls_lines import ls_line
    from starkzee.nist import nist_line

    # For a local zeemanpb line file containing the He I 5876 entry:
    he = ls_line("He I 5876", B=3.0, lines="ls_lines.json")
    c4 = ls_line(nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2P*")), B=3.0)

See :doc:`api/spectra` and :doc:`api/ls_lines`.

Lower-level API
---------------

The class delegates to :func:`~starkzee.static_profile.calculate_static_profile`
and :func:`~starkzee.static_profile.discrete_transitions`.  These can be
called directly for more control:

.. code-block:: python

    from starkzee.static_profile import calculate_static_profile
    import numpy as np
    from starkzee.utils import RYDBERG_EV

    E0 = RYDBERG_EV * (1/4 - 1/9)   # Hα
    energies = E0 + np.linspace(-0.005, 0.005, 1000)

    pi, sig_plus, sig_minus = calculate_static_profile(
        n_u=3, n_l=2, Z=1, B=5.0,
        Ne_m3=1e20, Te_eV=5.0,
        energies_eV=energies,
        num_f=30, num_mu=8,
    )

FFM (dynamic ion) profile
-------------------------

Use the FFM when the ion microfield changes appreciably on the line-formation
timescale.  From ``LineProfile``, set ``Ti_eV`` on the constructor and call
:meth:`~starkzee.line_profile.LineProfile.compute_ffm_profile` instead of
``compute_profile``.  It populates the same result attributes
(``profile_pi``, ``profile``, ``profile_transverse``, ...) and applies Doppler
broadening by default:

.. code-block:: python

    lp_ffm = LineProfile(n_u=3, n_l=2, B=5.0,
                         Ne_m3=1e23, Te_eV=5.0, Ti_eV=0.1)
    lp_ffm.compute_ffm_profile(energies, num_f=30, num_mu=8,
                               sdt_bin_tol=1e-5)
    plt.plot(lp_ffm.wavelengths_nm, lp_ffm.profile_transverse)

``sdt_bin_tol`` (eV) merges Stark-dressed transitions closer together than
this tolerance before the Markov solve. It can substantially reduce runtime,
but it is approximate and has no universal safe nonzero value. Compare the
requested observable against ``None`` while decreasing the tolerance; omit it
for the unbinned calculation.

The lower-level :func:`~starkzee.ffm.calculate_ffm_profile` can also be
called directly for more control:

.. code-block:: python

    from starkzee.ffm import calculate_ffm_profile

    pi, sp, sm = calculate_ffm_profile(
        n_u=3, n_l=2, Z=1, B=5.0,
        Ne_m3=1e23, Te_eV=5.0, Ti_eV=0.1,
        A_ion=1, energies_eV=energies,
        num_f=30, num_mu=8, sdt_bin_tol=1e-5,
    )

``A_ion`` is the emitter mass. If the background ions have another mass, set
``A_perturber`` explicitly. The default ``fluctuation_rate_model='zest'`` uses
the most-probable perturber speed. ``fluctuation_rate_model='ppp'`` instead
uses the PPP-manual relative speed with the emitter--perturber reduced mass.
The formulae coincide for equal masses. For hydrogen-like ions,
``emitter_charge`` defaults to ``Z-1`` and is distinct from background
``Z_bar``. The current Potekhin fit uses neutral/charged status but not the
charge magnitude.

For example, Ar XVII in a proton background can request the PPP convention
with ``use_empirical_data=False``, ``A_ion=40``, ``A_perturber=1``, ``emitter_charge=17``, and
``fluctuation_rate_model='ppp'``. This selects the intended kinematics; it does
not supply the still-missing charge-magnitude-dependent APEX microfield or
Lamb/QED level correction.

Doppler and instrumental broadening
------------------------------------

Doppler broadening can be applied inside either solver:

- The static path includes it when ``Ti_eV`` is set on ``LineProfile`` (or
  passed directly to ``calculate_static_profile``).
- The FFM path requires ``Ti_eV`` for the ion fluctuation rate and applies
  Doppler broadening by default; pass ``apply_doppler=False`` to disable it.

Instrumental broadening is never automatic.  The standalone
:func:`~starkzee.convolutions.apply_doppler_broadening` and
:func:`~starkzee.convolutions.apply_instrument_broadening` helpers are useful
when post-processing explicitly.  Do not apply the Doppler helper to a profile
that already included Doppler inside its solver.  Both helpers require a
**uniform wavelength grid**:

.. code-block:: python

    from starkzee.convolutions import (
        apply_doppler_broadening,
        apply_instrument_broadening,
    )

    # Compute directly on a uniform *wavelength* grid so lam below is uniform
    # (an energy grid mapped through E=hc/lambda is not uniform in wavelength).
    lam = np.linspace(lp.E0_wavelength_nm - 3, lp.E0_wavelength_nm + 3, 12001)
    lp.compute_static_profile(lam, grid_type='wavelength_nm', apply_doppler=False)
    lam, total = lp.spectral_density('wavelength_nm', theta_deg=90)  # per nm

    broadened = apply_doppler_broadening(lam, total, Ti_eV=0.5, species=lp.species,
                                         lambda0_nm=lp.E0_empirical_wavelength_nm)

    # Instrument: FWHM = 0.05 nm
    broadened = apply_instrument_broadening(lam, broadened, fwhm_nm=0.05)

The complete pipeline is :math:`I_\text{obs} = (I_\text{SZ} * G_D) * G_\text{inst}`.
