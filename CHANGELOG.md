# Changelog

## 0.5.1 — 1 December 2026

- NIST CSV imports convert eV energies and uncertainties to cm⁻¹ and skip
  levels with unknown offsets. The table-refresh script requires cm⁻¹.
- Hydrogenic solvers validate the ionization stage. The hydrogen reference
  models validate the isotope, and Rosato accepts `H I` and `D I`.
- Static Voigt profiles with electron broadening disabled retain the physical
  natural width. FFM evaluates a single zero-width frequency in a polarization
  channel as a Gaussian when thermal Doppler broadening is active.

Naming harmonized with zeemanpb. These are breaking changes, without aliases:

- Energy units are written `_eV` in every name (`Te_eV`, `Ti_eV`, `energy_eV`,
  `energies_eV`, `energy_eV_to_wavelength_nm`, ...), including the
  `grid_type='energy_eV'` option and the keys of returned dictionaries.
- The polarization of a discrete transition is `delta_m` = m_u − m_l
  (0 = π, +1 = σ+, −1 = σ−), replacing `q` = m_l − m_u in
  `DiscreteTransitions` and in the dictionary from `discrete_transitions`.
  Note the sign: `delta_m = -q`.
- The observation angle from B is `theta_deg` everywhere, replacing
  `view_angle_deg` in `LineProfile` and the analytical, Rosato and Stehle models.
- `example_balmer_lineprofile.py` labelled σ+ and σ− the wrong way round;
  the regenerated figure shows σ+ on the short-wavelength side.

Spectrum names and NIST levels:

- `starkzee.spectra.parse_spectrum` reads spectra in spectroscopic (`"C IV"`)
  or charge (`"C3+"`, `"C 3+"`, `"C+++"`) notation, with the same rules as zeemanpb.
- `species=` accepts these names (`"D I"`, `"He II"`, `"C5+"`) besides `'H'`,
  `'D'`, `'T'` and the full names; `LineProfile` refuses non-hydrogen-like ions.
- `HydrogenicTransition.from_spectrum("He II", 4, 3, B)` builds a hydrogenic
  line from a one-electron spectrum name.
- `load_single_valence` and `single_valence_transition` accept `"C IV"` or
  `"C3+"` for the bundled tables.
- New `starkzee.nist`: `nist_levels` downloads and caches NIST ASD level tables;
  `nist_single_valence` builds a single-valence-electron table (any Li-like,
  Na-like or alkali spectrum) for `single_valence_transition`, optionally saved
  in the bundled JSON format.
- `single_valence_transition` refuses a radiating shell with a missing l or J
  level instead of building a truncated basis (NIST lists, for example, no
  Ne VIII 6f, 6g, 6h, and only J = 11/2 of C IV 7i).

LS line entries (the JSON / dict format of zeemanpb):

- New `starkzee.ls_lines`: `validate_line`, `load_lines`, `save_lines`,
  `find_line` and `ls_line(entry, B)`, which builds an `LSTransition` from a line
  entry or a line file. For the 60 lines of zeemanpb's `ls_lines.json` the
  components agree with zeemanpb (2e-7 cm^-1, relative strengths 5e-10).
- `LSTerm` takes optional measured Landé factors `g_J`, which replace the LS
  value in the diagonal Zeeman term.
- `starkzee.nist.nist_line` builds a line entry from NIST ASD levels, as in
  zeemanpb; its default mass is the most abundant isotope with the bound
  electrons (zeemanpb: standard atomic weight).
- New `radiator_static_profile(radiator, Ne_m3, Te_eV, energies_eV, ...)` and
  `radiator_ffm_profile(...)`: the profile of a radiator without the unused
  hydrogenic arguments `n_u, n_l, Z`, at the radiator's own field. Radiators
  store `B`; `calculate_static_profile` and `calculate_ffm_profile` raise if
  their `B` differs from the radiator's.
- `calculate_static_profile` raises for a line without any Lorentzian width
  (no decay rates, no electron broadening) instead of returning zeros; such
  lines need `frequency_dependent_width=False` with `Ti_eV` (Voigt components).

## 0.5.0 — 4 October 2026

- Add the opt-in full PPP impact-limit collision operator, complex transition
  residues, interference diagnostics, and analytical FFM solver benchmarks.
- Default static, FFM, and discrete-transition calculations to empirical
  H/D/T level energies. Preserve analytical energies through
  `use_empirical_data=False`; require that choice for `Z > 1` and uncovered
  shells. Derive missing shell averages from complete fine-structure tables.
- Separate emitter and perturber masses and charges, and support both ZEST
  and PPP reduced-mass ion fluctuation rates.
- Correct profile references, convolution centering, grid handling, screened
  microfields, state-resolved natural damping, and scalar collision closures.
- Harden Rosato and Stehle table handling and archive reference-data,
  bibliography, and historical implementation provenance.
- Add numerical convergence tools, an experimental multishell CI reference,
  hydrogenic scaling checks, and Ar XVII manual benchmarks.
- Update the examples, notes, API documentation, and manual.

Validation: 599 tests pass with 90 model/grid warnings; strict Sphinx builds
pass. The full PPP operator and its finite-ion-dynamics probability closure
remain experimental. External PPP/PPPB validation, APEX microfields,
high-Z QED energies, and production multishell profiles remain open.
