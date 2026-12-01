"""Line entries in the JSON / dict format shared with zeemanpb, and nist_line."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from starkzee.ls_lines import find_line, load_lines, ls_line, save_lines, validate_line
from starkzee.nist import infer_active_electron, nist_line, read_nist_levels
from starkzee.utils import BOHR_MAGNETON_EV_T, emitter_mass_amu, energy_eV_to_wavenumber_cm

C_IV_CSV = Path(__file__).parent / "data" / "nist_C_IV.csv"
CM = float(energy_eV_to_wavenumber_cm(1.0))
MU_B_CM = BOHR_MAGNETON_EV_T * CM

# He I 5876 as in zeemanpb's ls_lines.json
HE_5876 = {
    "name": "He I 5876", "transition": "1s2p 3P - 1s3d 3D", "mass_amu": 4.0026, "spin": 1, "L_parent": 0,
    "upper": {"l": 2, "L": 2, "levels": [{"J": 1, "energy_cm": 186101.69622}, {"J": 2, "energy_cm": 186101.65204},
                                         {"J": 3, "energy_cm": 186101.6495}]},
    "lower": {"l": 1, "L": 1, "levels": [{"J": 0, "energy_cm": 169087.93412}, {"J": 1, "energy_cm": 169086.946208},
                                         {"J": 2, "energy_cm": 169086.869782}]},
}
# a singlet line: the normal Zeeman triplet
SINGLET = {"name": "test 1P-1D", "mass_amu": 4.0026, "spin": 0, "L_parent": 0,
           "upper": {"l": 2, "L": 2, "levels": [{"J": 2, "energy_cm": 186105.0}]},
           "lower": {"l": 1, "L": 1, "levels": [{"J": 1, "energy_cm": 171135.0}]}}


def components(radiator):
    """(wavenumber [cm^-1], strength, delta_m) of every component, from the radiator matrices."""
    eu, vu = np.linalg.eigh(radiator.upper.H0)
    el, vl = np.linalg.eigh(radiator.lower.H0)
    rows = []
    for q, D in radiator.dipoles.items():
        S = np.abs(vl.conj().T @ D @ vu) ** 2
        dE = (radiator.upper.E_ref + eu)[None, :] - (radiator.lower.E_ref + el)[:, None]
        j, i = np.nonzero(S > 1e-14 * S.max())
        rows += [(dE[a, b] * CM, S[a, b], -q) for a, b in zip(j, i)]
    return np.array(rows)


# ---------------------------------------------------------------- format

def test_validate_line_errors():
    assert validate_line(HE_5876)["spin"] == 1.0
    for change, message in [
        (lambda d: d.pop("mass_amu"), "missing"),
        (lambda d: d.update(colour="red"), "unknown keys"),
        (lambda d: d["upper"]["levels"].append({"J": 4, "energy_cm": 1.0}), "not allowed"),
        (lambda d: d["upper"]["levels"].append({"J": 1, "energy_cm": 1.0}), "given twice"),
        (lambda d: d["upper"].update(l=3), "change l by 1|cannot be formed"),
        (lambda d: d["upper"]["levels"][0].update(gJ=1.0), "unknown keys"),
    ]:
        d = copy.deepcopy(HE_5876)
        change(d)
        with pytest.raises(ValueError, match=message):
            validate_line(d)


def test_line_file_round_trip(tmp_path):
    path = tmp_path / "lines.json"
    save_lines([HE_5876, SINGLET], path)
    lines = load_lines(path)
    assert [d["name"] for d in lines] == ["He I 5876", "test 1P-1D"]
    assert lines[0] == validate_line(HE_5876)
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"lines": [HE_5876]}), encoding="utf-8")
    assert load_lines(wrapped)[0]["name"] == "He I 5876"
    assert find_line(path, "he i  5876")["name"] == "He I 5876"
    r = ls_line("He I 5876", 1.0, lines=path)
    assert r.entry["name"] == "He I 5876"
    with pytest.raises(ValueError, match="available"):
        find_line(lines, "He I 4471")
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps([HE_5876, HE_5876]), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        load_lines(dup)


# ---------------------------------------------------------------- radiator physics

def test_zero_field_fine_structure_and_ls_strengths():
    r = ls_line(HE_5876, 0.0)
    c = components(r)
    groups = {}
    for E, S, _ in c:
        groups[round(E, 6)] = groups.get(round(E, 6), 0.0) + S
    # 6 fine-structure lines: 1-0, 1-1, 1-2, 2-1, 2-2, 3-2
    assert len(groups) == 6
    up = {lev["J"]: lev["energy_cm"] for lev in HE_5876["upper"]["levels"]}
    lo = {lev["J"]: lev["energy_cm"] for lev in HE_5876["lower"]["levels"]}
    expected = sorted(round(up[a] - lo[b], 6) for a, b in [(1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 2)])
    np.testing.assert_allclose(sorted(groups), expected, atol=1e-6)
    # LS multiplet: 3-2 carries (2*3+1)/(sum of upper 2J+1) of the strength
    total = sum(groups.values())
    assert groups[round(up[3] - lo[2], 6)] / total == pytest.approx(7 / 15, rel=1e-9)
    assert r.line_energy_eV * CM == pytest.approx(
        (3 * up[1] + 5 * up[2] + 7 * up[3]) / 15 - (lo[0] + 3 * lo[1] + 5 * lo[2]) / 9, rel=1e-12)


def test_normal_zeeman_triplet_and_strength_sum():
    r0 = ls_line(SINGLET, 0.0)
    r = ls_line(SINGLET, 2.0)
    c = components(r)
    E0 = components(r0)[0, 0]
    g_L = 1 - 5.48579909e-4 / 4.0026
    for dm in (-1, 0, 1):
        sel = c[:, 2] == dm
        np.testing.assert_allclose(c[sel, 0] - E0, dm * g_L * MU_B_CM * 2.0, atol=1e-9)
    assert c[:, 1].sum() == pytest.approx(components(r0)[:, 1].sum(), rel=1e-12)


def test_tabulated_g_replaces_the_diagonal_factor():
    entry = copy.deepcopy(SINGLET)
    entry["upper"]["levels"][0]["g"] = 1.25
    B = 0.01
    c = components(ls_line(entry, B))
    c_ls = components(ls_line(entry, B, use_tabulated_g=False))
    E0 = components(ls_line(entry, 0.0))[0, 0]
    g_L = 1 - 5.48579909e-4 / 4.0026
    # pi components: shift M (g_u - g_l) mu_B B for M = -1, 0, 1
    pi = np.sort(c[c[:, 2] == 0, 0] - E0)
    np.testing.assert_allclose(pi, np.array([-1, 0, 1]) * (1.25 - g_L) * MU_B_CM * B, atol=1e-12)
    assert np.allclose(c_ls[c_ls[:, 2] == 0, 0], E0, atol=1e-12)


def test_emitter_charge_from_name():
    entry = dict(copy.deepcopy(HE_5876), name="C III 4647")
    assert ls_line(entry, 1.0).default_emitter_charge == 2
    assert ls_line(dict(entry, name="C2+ test"), 1.0).default_emitter_charge == 2
    assert ls_line(dict(entry, name="my line"), 1.0).default_emitter_charge == 0
    assert ls_line(dict(entry, name="my line"), 1.0, emitter_charge=3.0).default_emitter_charge == 3


# ---------------------------------------------------------------- NIST

def test_infer_active_electron():
    assert infer_active_electron("1s.2p", "1s.3d") == (1, 2, 0)
    assert infer_active_electron("1s2.3s", "1s2.3p") == (0, 1, 0)
    assert infer_active_electron("2s2.2p.3s", "2s2.2p.3p") == (0, 1, 1)
    assert infer_active_electron("2s2.2p2", "2s.2p3") is None


def test_nist_line_from_table():
    rows = read_nist_levels(C_IV_CSV)
    entry = nist_line("C3+", ("1s2.3s", "2S"), ("1s2.3p", "2P*"), name="C IV 5805", levels=rows)
    assert entry["name"] == "C IV 5805" and entry["spin"] == 0.5 and entry["L_parent"] == 0
    assert entry["upper"] == {"l": 1, "L": 1, "levels": [{"J": 0.5, "energy_cm": 320050.1},
                                                       {"J": 1.5, "energy_cm": 320081.7}]}
    assert entry["lower"] == {"l": 0, "L": 0, "levels": [{"J": 0.5, "energy_cm": 302849.0}]}
    assert entry["wavelength_A"] == pytest.approx(5804.8652, abs=1e-4)
    assert entry["mass_amu"] == pytest.approx(emitter_mass_amu(6, 12, 3))
    assert nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2P*"), mass_amu=13.0, levels=rows)["mass_amu"] == 13.0
    r = ls_line(entry, 2.0)
    assert r.line_energy_eV * CM == pytest.approx((2 * 320050.1 + 4 * 320081.7) / 6 - 302849.0, rel=1e-12)
    # the strongest C IV 5 -> 4 component, 5g - 4f
    g4 = nist_line("C IV", ("1s2.4f", "2F*"), ("1s2.5g", "2G"), levels=rows)
    assert (g4["upper"]["l"], g4["lower"]["l"]) == (4, 3)
    assert g4["wavelength_A"] == pytest.approx(2529.98, abs=0.01)


def test_nist_line_errors():
    rows = read_nist_levels(C_IV_CSV)
    with pytest.raises(ValueError, match="no NIST level"):
        nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2D"), levels=rows)
    with pytest.raises(ValueError, match="not an LS term"):
        nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2[3/2]*"), levels=rows)
    with pytest.raises(TypeError):
        nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2P*"), levels=rows, mass=12.0)


# ---------------------------------------------------------------- profiles of entry radiators

def _c_iv_5805():
    return nist_line("C IV", ("1s2.3s", "2S"), ("1s2.3p", "2P*"), levels=read_nist_levels(C_IV_CSV))


def test_zero_width_line_raises_instead_of_returning_zeros():
    from starkzee.static_profile import radiator_static_profile
    r = ls_line(_c_iv_5805(), 3.0)
    grid = np.linspace(r.line_energy_eV - 4e-3, r.line_energy_eV + 4e-3, 2001)
    with pytest.raises(ValueError, match="no Lorentzian width"):
        radiator_static_profile(r, 1e18, 10.0, grid, Ti_eV=10.0)
    # per-component Voigt (here pure Doppler) components are exact without a Lorentzian width
    pi, sp, sm = radiator_static_profile(r, 1e18, 10.0, grid, Ti_eV=10.0, frequency_dependent_width=False)
    total = np.trapezoid(pi + sp + sm, grid)
    assert total == pytest.approx(np.sum(components(r)[:, 1]), rel=1e-3)


def test_radiator_entry_points_take_B_from_the_radiator():
    from starkzee.ffm import calculate_ffm_profile, radiator_ffm_profile
    from starkzee.static_profile import calculate_static_profile, radiator_static_profile
    r = ls_line(_c_iv_5805(), 2.0, electron_widths_eV=(2e-5, 1e-5))
    assert r.B == 2.0
    grid = np.linspace(r.line_energy_eV - 4e-3, r.line_energy_eV + 4e-3, 801)
    options = dict(num_f=4, num_mu=2, Ti_eV=5.0)
    a = radiator_static_profile(r, 1e18, 5.0, grid, **options)
    b = calculate_static_profile(9, 9, 9, 2.0, 1e18, 5.0, grid, radiator=r, **options)   # n_u, n_l, Z unused
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="differs from the field of the radiator"):
        calculate_static_profile(3, 3, 4, 3.0, 1e18, 5.0, grid, radiator=r, **options)
    f = radiator_ffm_profile(r, 1e18, 5.0, 5.0, grid, num_f=4, num_mu=2)
    g = calculate_ffm_profile(None, None, None, 2.0, 1e18, 5.0, 5.0, None, grid, num_f=4, num_mu=2, radiator=r)
    for x, y in zip(f, g):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="differs from the field of the radiator"):
        calculate_ffm_profile(None, None, None, 1.0, 1e18, 5.0, 5.0, None, grid, num_f=4, num_mu=2, radiator=r)



def test_zero_width_doppler_line_preserves_strength_and_shape():
    from scipy.constants import atomic_mass, c, e
    from starkzee.ffm import radiator_ffm_profile
    from starkzee.static_profile import radiator_static_profile

    r = ls_line(SINGLET, 0.)
    temperature = 10.
    sigma = r.E0_physical * np.sqrt(temperature * e / (r.mass_amu * atomic_mass * c**2))
    # Even-sized grid deliberately places the line center between samples.
    grid = r.E0_physical + np.linspace(-10 * sigma, 10 * sigma, 200)
    gaussian = np.exp(-0.5 * ((grid - r.E0_physical) / sigma)**2) / (np.sqrt(2 * np.pi) * sigma)
    opts = dict(num_f=4, num_mu=2, electron_model="none")
    profiles = [radiator_static_profile(r, 1e18, 5., grid, Ti_eV=temperature,
                                        frequency_dependent_width=False, method=method, **opts)
                for method in ("exact", "fft")]
    for inversion in (False, True):
        profiles.append(radiator_ffm_profile(r, 1e18, 5., temperature, grid,
                                             numerical_inversion=inversion, **opts))
    for profile in profiles:
        for q, values in zip((0, -1, 1), profile):
            expected = np.sum(abs(r.dipoles[q])**2) * gaussian
            np.testing.assert_allclose(values, expected, atol=1e-8 * expected.max(), rtol=1e-8)
    with pytest.raises(ValueError, match="zero-width"):
        radiator_ffm_profile(r, 1e18, 5., temperature, grid, apply_doppler=False, **opts)
