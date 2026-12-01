"""Spectrum names in both notations, and level tables built from NIST ASD."""
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from starkzee import LineProfile
from starkzee.nist import nist_ionization_limit, nist_levels, nist_single_valence, read_nist_levels
from starkzee.radiators import HydrogenicTransition
from starkzee.single_valence import (
    bundled_single_valence, load_single_valence, single_valence_transition,
)
from starkzee.spectra import Spectrum, from_roman, parse_spectrum, to_roman
from starkzee.utils import hydrogen_like_species, species_to_ZA

DATA = Path(__file__).parent / "data"
C_IV_CSV = DATA / "nist_C_IV.csv"


# ---------------------------------------------------------------- notation

def test_roman_round_trip():
    for k in range(1, 120):
        assert from_roman(to_roman(k)) == k
    for bad in ("IIII", "VX", "", "XIZ"):
        with pytest.raises(ValueError):
            from_roman(bad)


@pytest.mark.parametrize("text", ["C IV", "c iv", "C3+", "C 3+", "C+++", "C (IV)"])
def test_both_notations_give_one_spectrum(text):
    assert parse_spectrum(text) == Spectrum("C", 6, 3)
    assert parse_spectrum(text).name == "C IV"


def test_parse_edge_cases():
    assert parse_spectrum("He") == Spectrum("He", 2, 0)
    assert parse_spectrum("D I") == Spectrum("D", 1, 0) and parse_spectrum("T").Z == 1
    assert parse_spectrum("Fe XXVI").electrons == 1
    for bad in ("C VII", "C6+", "H II", "Xx I", "C 3", "4+"):
        with pytest.raises(ValueError):
            parse_spectrum(bad)


def test_species_names():
    assert species_to_ZA("hydrogen") == species_to_ZA("H") == species_to_ZA("H I") == (1, 1)
    assert species_to_ZA("D") == species_to_ZA("D I") == species_to_ZA("deuterium") == (1, 2)
    assert species_to_ZA("T I") == (1, 3)
    assert species_to_ZA("He II") == species_to_ZA("He+") == (2, 4)
    assert species_to_ZA("C5+") == species_to_ZA("C") == (6, 12)
    with pytest.raises(ValueError, match="C VI"):
        hydrogen_like_species("C IV")
    with pytest.raises(ValueError, match="He II"):
        hydrogen_like_species("He")


def test_line_profile_species():
    assert LineProfile(3, 2, 1.0, 1e20, 5.0, species="D I").A == 2
    lp = LineProfile(4, 3, 1.0, 1e20, 5.0, species="He+")
    assert (lp.Z, lp.A) == (2, 4)
    with pytest.raises(ValueError, match="hydrogen-like"):
        LineProfile(5, 4, 1.0, 1e20, 5.0, species="C IV")


def test_hydrogenic_transition_from_spectrum():
    he = HydrogenicTransition.from_spectrum("He II", 4, 3, 2.0)
    ref = HydrogenicTransition(4, 3, 2, 2.0, use_empirical_data=False)
    np.testing.assert_array_equal(he.upper.H0, ref.upper.H0)
    np.testing.assert_array_equal(he.lower.H0, ref.lower.H0)
    d = HydrogenicTransition.from_spectrum("D I", 3, 2, 2.0)
    assert (d.A, d.atom) == (2, "D")
    np.testing.assert_array_equal(d.upper.H0, HydrogenicTransition(3, 2, 1, 2.0, A=2).upper.H0)
    with pytest.raises(ValueError, match="C VI"):
        HydrogenicTransition.from_spectrum("C IV", 5, 4, 1.0)
    with pytest.raises(ValueError, match="fixes A = 2"):
        HydrogenicTransition.from_spectrum("D I", 3, 2, 1.0, A=1)


def test_bundled_tables_by_name():
    assert bundled_single_valence() == ["C IV", "N V", "O VI"]
    ref = load_single_valence("c_iv")
    for name in ("C IV", "c iv", "C3+", "C 3+", "C+++"):
        table = load_single_valence(name)
        assert {k: t.energies_cm for k, t in table["terms"].items()} == \
               {k: t.energies_cm for k, t in ref["terms"].items()}
    with pytest.raises(ValueError, match="nist_single_valence"):
        load_single_valence("Ne VIII")
    r = single_valence_transition("N4+", 5, 4, 1.0)
    assert r.line_energy_eV == single_valence_transition(load_single_valence("n_v"), 5, 4, 1.0).line_energy_eV


# ---------------------------------------------------------------- NIST tables

def test_read_nist_levels():
    rows = read_nist_levels(C_IV_CSV)
    first = rows[0]
    assert (first["configuration"], first["term"], first["J"], first["energy_cm"]) == ("1s2.2s", "2S", [Fraction(1, 2)], 0.0)
    limit = nist_ionization_limit(rows)
    assert (limit["energy_cm"], limit["uncertainty_cm"], limit["J"]) == (520175.3, 1.5, [])
    seven_i = [r for r in rows if r["configuration"] == "1s2.7i"]
    assert len(seven_i) == 1 and seven_i[0]["bracketed"]
    with pytest.raises(ValueError, match="NIST"):
        read_nist_levels("not,a,table\n1,2,3\n")


def test_nist_c_iv_reproduces_bundled_table(tmp_path):
    rows = read_nist_levels(C_IV_CSV)
    path = tmp_path / "c_iv.json"
    table = nist_single_valence("C3+", levels=rows, n_max=7, save=path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    bundled = json.loads((Path(__file__).parents[1] / "starkzee" / "data" / "c_iv_nist.json").read_text(encoding="utf-8"))
    assert {k: v["levels"] for k, v in raw["terms"].items()} == {k: v["levels"] for k, v in bundled["terms"].items()}
    assert {k for k, v in raw["terms"].items() if v.get("bracketed")} == \
           {k for k, v in bundled["terms"].items() if v.get("bracketed")}
    assert raw["ionization_limit_cm"]["value"] == bundled["ionization_limit_cm"]["value"]
    assert (raw["mass_amu"], raw["core_charge"], raw["ion_charge"]) == (12.0, 4, 3)
    assert table["limit_cm"] == load_single_valence("C IV")["limit_cm"]
    # the saved file loads back to the same table, and gives the same radiator as the bundled one
    again = load_single_valence(str(path))
    a = single_valence_transition(again, 5, 4, 1.5)
    b = single_valence_transition("C IV", 5, 4, 1.5)
    assert a.line_energy_eV == b.line_energy_eV
    np.testing.assert_array_equal(a.upper.H0, b.upper.H0)
    # without n_max the higher shells NIST lists are kept
    assert "9i 2I" in nist_single_valence("C IV", levels=rows)["terms"]


def test_nist_single_valence_arguments():
    rows = read_nist_levels(C_IV_CSV)
    with pytest.raises(TypeError):
        nist_single_valence("C IV", levels=rows, mass=12.0)
    assert nist_single_valence("C IV", levels=rows, mass_amu=13.003)["mass_amu"] == 13.003


def test_incomplete_radiating_shell_is_refused():
    with pytest.raises(ValueError, match=r"7i J = 13/2"):
        single_valence_transition("C IV", 7, 6, 1.0)
    rows = [r for r in read_nist_levels(C_IV_CSV) if r["configuration"] != "1s2.5g"]
    with pytest.raises(ValueError, match="terms 5g"):
        single_valence_transition(nist_single_valence("C IV", levels=rows), 5, 4, 1.0)


@pytest.mark.skipif(not os.environ.get("STARKZEE_NETWORK_TESTS"), reason="set STARKZEE_NETWORK_TESTS=1 to query NIST")
def test_live_nist_download(tmp_path, monkeypatch):
    monkeypatch.setenv("STARKZEE_CACHE", str(tmp_path))
    rows = nist_levels("C3+")
    assert (tmp_path / "nist" / "C_IV.csv").exists()
    assert nist_ionization_limit(rows)["energy_cm"] == pytest.approx(520175.3, abs=5)
    mg = nist_single_valence("Mg II", n_max=6)
    r = single_valence_transition(mg, 4, 3, 1.0)
    assert 1e7 / (r.line_energy_eV * 8065.543937) == pytest.approx(448.25, abs=0.05)   # Mg II 4481 (4f - 3d)



def test_nist_csv_energy_units_and_offset_suffixes():
    from starkzee.utils import energy_eV_to_wavenumber_cm

    csv = "Configuration,Term,J,Level (eV),Uncertainty (eV)\n2p,2P*,1/2,1.0,0.01\n"
    row, = read_nist_levels(csv)
    assert row["energy_cm"] == pytest.approx(energy_eV_to_wavenumber_cm(1.0))
    assert row["uncertainty_cm"] == pytest.approx(energy_eV_to_wavenumber_cm(0.01))
    with pytest.raises(ValueError, match="unit"):
        read_nist_levels(csv.replace("(eV)", "(unknown)"))
    # These C IV configurations include absolute and offset levels in the same table.
    rows = read_nist_levels(C_IV_CSV)
    assert all(r["energy_cm"] not in {2371986.4, 2371989.0, 2372085.3, 2446330.5,
                                      2446407.8, 2446450.8} for r in rows)


def test_direct_hydrogenic_solvers_validate_ion_stage():
    from starkzee.static_profile import calculate_static_profile
    from starkzee.profile_table import StaticProfileTable

    with pytest.raises(ValueError, match="C VI"):
        calculate_static_profile(3, 2, 6, 1, 1e18, 5, [67., 69.], species="C IV",
                                 use_empirical_data=False)
    with pytest.raises(ValueError, match="C VI"):
        StaticProfileTable(3, 2, 6, 1, (1e18, 1e20), species="C IV", use_empirical_data=False)


@pytest.mark.parametrize("model", ["griem", "voigt", "stehle", "stehle_param", "lomanowski"])
@pytest.mark.parametrize("species", ["He II", "C IV"])
def test_reference_models_reject_nonhydrogen_species(model, species):
    from starkzee import models

    with pytest.raises(ValueError, match="hydrogen isotopes"):
        getattr(models, model)(np.linspace(655., 657., 101), 3, 2, 1., 1e20, 5., 1., species=species)


@pytest.mark.parametrize("symbol", ["H", "D"])
def test_rosato_spectrum_names(symbol):
    from starkzee.models import rosato

    args = (np.linspace(655., 657., 101), 3, 2, 1., 1e20, 5., 1.)
    np.testing.assert_array_equal(rosato(*args, species=symbol + " I"), rosato(*args, species=symbol))
