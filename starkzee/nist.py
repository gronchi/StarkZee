"""Energy levels from the NIST Atomic Spectra Database (ASD).

:func:`nist_levels` downloads the level table of one spectrum from
``https://physics.nist.gov/cgi-bin/ASD/energy1.pl`` (CSV output) and caches it on
disk (``STARKZEE_CACHE`` or ``~/.cache/starkzee``); nothing is downloaded unless it
is called. :func:`read_nist_levels` reads a CSV saved from the NIST web form
instead, for offline use (pass the result as ``levels=``).

:func:`nist_single_valence` turns the levels of an ion with one valence electron
outside closed shells (Li-like, Na-like, alkali atoms, ...) into the table read by
:func:`starkzee.single_valence.single_valence_transition`::

    table = nist_single_valence("Mg II")              # or "Mg+"
    radiator = single_valence_transition(table, 4, 3, B=2.0)

:func:`nist_line` builds one LS multiplet as a line entry (the JSON / dict format
shared with zeemanpb, :mod:`starkzee.ls_lines`) for :func:`starkzee.ls_lines.ls_line`::

    entry = nist_line("He I", lower=("1s.2p", "3P*"), upper=("1s.3d", "3D"))
    radiator = ls_line(entry, B=3.0)

Spectra are named in either notation of :func:`starkzee.spectra.parse_spectrum`.
NIST quotes one energy for fine-structure pairs it does not resolve; such pairs
keep equal energies here (zero fine-structure interval).
"""
import csv
import datetime
import io
import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from fractions import Fraction
from pathlib import Path

from starkzee.spectra import ISOTOPE_MASS_NUMBER, parse_spectrum

NIST_LEVELS_URL = "https://physics.nist.gov/cgi-bin/ASD/energy1.pl"
_L_LETTERS = "SPDFGHIKLMNOQRTUVWXYZ"
_l_LETTERS = "spdfghiklmnoq"
_FULL = {letter: 2 * (2 * l + 1) for l, letter in enumerate(_l_LETTERS)}


# ---------------------------------------------------------------- level table

def _cell(text):
    text = text.strip()
    if text.startswith('="') and text.endswith('"'):          # NIST wraps cells as ="..."
        text = text[2:-1]
    return text.strip()


def _column_scale_cm(column):
    """Conversion factor for an ASD energy or uncertainty column."""
    from starkzee.utils import energy_eV_to_wavenumber_cm
    unit = column.partition("(")[2].removesuffix(")").strip()
    if unit in {"cm-1", "cm^-1", "cm⁻¹"}:
        return 1.0
    if unit == "eV":
        return energy_eV_to_wavenumber_cm(1.0)
    raise ValueError(f"Unsupported or missing NIST energy unit in {column!r}. Use cm-1 or eV.")


def read_nist_levels(source):
    """Parse a NIST ASD energy-level table in CSV format.

    Energy and uncertainty columns in cm^-1 or eV are converted to cm^-1.
    Rows whose energy is not a plain number (e.g. with an unknown offset ``+x``) are
    skipped.

    Parameters
    ----------
    source : str or path-like
        The CSV text, or a path to a file.

    Returns
    -------
    list of dict
        One dict per row: ``configuration``, ``term``, ``J`` (list of Fractions; NIST
        may list several J on one row), ``energy_cm`` [cm⁻¹], ``uncertainty_cm``
        (None if not listed), ``g`` (Landé factor or None), ``bracketed`` (True for
        values NIST prints in brackets: theoretical or derived) and ``reference``.
        Ionization limits are rows with ``term == "Limit"`` and ``J == []``.
    """
    if isinstance(source, (str, os.PathLike)) and "\n" not in str(source) and Path(source).exists():
        source = Path(source).read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(source))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise ValueError("empty NIST level table")
    if "Configuration" not in header or "Term" not in header or "J" not in header:
        raise ValueError("not a NIST ASD energy-level table in CSV format (columns Configuration, Term, J, Level)")
    level_col = next((h for h in header if h.startswith("Level")), None)
    unc_col = next((h for h in header if h.startswith("Uncertainty")), None)
    if level_col is None:
        raise ValueError("the NIST table has no Level column")
    level_scale = _column_scale_cm(level_col)
    unc_scale = _column_scale_cm(unc_col) if unc_col else None
    rows = []
    for raw in reader:
        if len(raw) < len(header):
            continue
        d = {h: _cell(v) for h, v in zip(header, raw)}
        text = (d.get("Prefix", "") + d[level_col] + d.get("Suffix", "")).strip("[]() ?")
        try:
            energy = float(text) * level_scale
        except ValueError:
            continue
        limit = d["Term"] == "Limit"
        js = []
        for part in ([] if limit else d["J"].split(",")):
            try:
                js.append(Fraction(part.strip()))
            except (ValueError, ZeroDivisionError):
                pass
        if not js and not limit:
            continue
        g = None
        if d.get("Lande"):
            try:
                g = float(re.sub(r"\(\d+\)", "", d["Lande"]))   # "1.5010623(50)": drop the uncertainty
            except ValueError:
                g = None
        try:
            uncertainty = float(d[unc_col]) * unc_scale if unc_col and d[unc_col] else None
        except ValueError:
            uncertainty = None
        bracketed = "[" in d.get("Prefix", "") or "[" in d[level_col]
        rows.append({"configuration": d["Configuration"], "term": d["Term"], "J": js, "energy_cm": energy,
                     "uncertainty_cm": uncertainty, "g": g, "bracketed": bracketed,
                     "reference": d.get("Reference", "")})
    return rows


def _cache_dir():
    return Path(os.environ.get("STARKZEE_CACHE", Path.home() / ".cache" / "starkzee")) / "nist"


def nist_levels(spectrum, cache=True, refresh=False, timeout=60.0):
    """Energy levels of ``spectrum`` from NIST ASD, cached on disk.

    Parameters
    ----------
    spectrum : str
        E.g. ``"C IV"`` or ``"C3+"``.
    cache : bool
        Read and write the on-disk cache.
    refresh : bool
        Download again even if the table is cached.
    timeout : float
        Network timeout [s].

    Returns
    -------
    list of dict
        As :func:`read_nist_levels`.
    """
    spectrum = parse_spectrum(spectrum).name          # "C3+" -> "C IV", the NIST notation
    path = _cache_dir() / (spectrum.replace(" ", "_") + ".csv")
    if cache and path.exists() and not refresh:
        return read_nist_levels(path.read_text(encoding="utf-8"))
    query = {"de": 0, "spectrum": spectrum, "submit": "Retrieve Data", "units": 0, "format": 2,
             "output": 0, "page_size": 15, "multiplet_ordered": 0, "conf_out": "on", "term_out": "on",
             "level_out": "on", "unc_out": 1, "j_out": "on", "lande_out": "on", "perc_out": "on",
             "biblio": "on", "temp": ""}
    request = urllib.request.Request(NIST_LEVELS_URL + "?" + urllib.parse.urlencode(query),
                                     headers={"User-Agent": "starkzee"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    rows = read_nist_levels(text)              # raises if NIST returned an error page
    if not any(r["J"] for r in rows):
        raise ValueError(f"NIST ASD returned no levels for {spectrum!r}")
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return rows


def nist_ionization_limit(levels):
    """The lowest ionization limit row of a level table (from :func:`read_nist_levels`)."""
    limits = [r for r in levels if r["term"] == "Limit"]
    if not limits:
        raise ValueError("the NIST level table lists no ionization limit")
    return min(limits, key=lambda r: r["energy_cm"])


# ---------------------------------------------------------------- one valence electron

def _single_valence_electron(configuration):
    """(core, n, l) if ``configuration`` is closed subshells plus one electron, else None."""
    parts = configuration.split(".")
    parsed = []
    for part in parts:
        m = re.fullmatch(r"(\d+)([a-z])(\d*)", part)
        if not m or m.group(2) not in _l_LETTERS:
            return None
        parsed.append((int(m.group(1)), _l_LETTERS.index(m.group(2)), int(m.group(3) or 1)))
    *core, (n, l, count) = parsed
    if count != 1 or any(c != 2 * (2 * lc + 1) for _, lc, c in core):
        return None
    return ".".join(parts[:-1]), n, l


def nist_single_valence(spectrum, levels=None, n_max=None, mass_amu=None, save=None, **download):
    """Single-valence-electron level table of ``spectrum`` from NIST ASD.

    Every level whose configuration is the ground core (closed subshells) plus one
    electron n l, with a doublet term of L = l, becomes a term ``"<n><l> 2<L>"``
    with the energies of its listed J. The series limit is the lowest NIST
    ionization limit.

    Parameters
    ----------
    spectrum : str
        Spectrum in either notation (``"C IV"``, ``"C3+"``).
    levels : list of dict, optional
        Rows from :func:`read_nist_levels`; downloaded with :func:`nist_levels` if omitted.
    n_max : int, optional
        Keep the shells n <= n_max.
    mass_amu : float, optional
        Emitter mass [u]; default the neutral atomic mass of the most abundant isotope.
    save : str or path-like, optional
        Also write the table as JSON, in the format of the bundled files.
    **download
        ``cache``, ``refresh``, ``timeout`` of :func:`nist_levels`.

    Returns
    -------
    dict
        As :func:`starkzee.single_valence.load_single_valence`.
    """
    from starkzee.single_valence import single_valence_table
    from starkzee.utils import _MOST_ABUNDANT
    s = parse_spectrum(spectrum)
    unknown = set(download) - {"cache", "refresh", "timeout"}
    if unknown:
        raise TypeError(f"unexpected keyword arguments {sorted(unknown)}")
    if levels is None:
        levels = nist_levels(s.name, **download)
    if mass_amu is None:
        if s.symbol in ISOTOPE_MASS_NUMBER or s.Z not in _MOST_ABUNDANT:
            raise ValueError(f"no default mass for {s.name}; pass mass_amu")
        mass_amu = _MOST_ABUNDANT[s.Z][1]
    candidates = []
    for row in levels:
        found = _single_valence_electron(row["configuration"]) if row["J"] else None
        if found is None:
            continue
        core, n, l = found
        m = re.fullmatch(r"2([A-Z])(\*?)", row["term"])
        if not m or _L_LETTERS.index(m.group(1)) != l or bool(m.group(2)) != (l % 2 == 1):
            continue
        candidates.append((row, core, n, l))
    if not candidates:
        raise ValueError(f"{s.name}: NIST lists no levels of one valence electron outside closed shells")
    ground_core = min(candidates, key=lambda c: c[0]["energy_cm"])[1]
    terms = {}
    for row, core, n, l in candidates:
        if core != ground_core or (n_max is not None and n > n_max):
            continue
        label = f"{n}{_l_LETTERS[l]} 2{_L_LETTERS[l]}"
        term = terms.setdefault(label, {"n": n, "l": l, "levels": {}})
        for J in row["J"]:
            term["levels"][str(J)] = row["energy_cm"]
        if row["bracketed"]:
            term["bracketed"] = True
    terms = dict(sorted(terms.items(), key=lambda kv: (kv[1]["n"], kv[1]["l"])))
    limit = nist_ionization_limit(levels)
    core_text = ground_core or "no core electrons"
    raw = {
        "description": (f"{s.name} levels of one valence electron outside the {core_text} core, from the NIST "
                        f"Atomic Spectra Database (retrieved {datetime.date.today().isoformat()}). Energies in "
                        "cm^-1 relative to the ground level; values NIST prints in brackets are marked "
                        "'bracketed'."),
        "source": "NIST Atomic Spectra Database, https://physics.nist.gov/asd",
        "ion": s.name,
        "mass_amu": mass_amu,
        "core_charge": s.charge + 1,
        "ion_charge": s.charge,
        "ionization_limit_cm": {"value": limit["energy_cm"], "uncertainty": limit["uncertainty_cm"],
                                "reference": limit["reference"]},
        "terms": terms,
    }
    if save is not None:
        Path(save).write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return single_valence_table(raw)


# ---------------------------------------------------------------- LS multiplet line entry

def _ls_term(term):
    m = re.fullmatch(r"(\d+)([A-Z])\*?", term.strip())
    if not m or m.group(2) not in _L_LETTERS:
        raise ValueError(f"term {term!r} is not an LS term symbol (e.g. '3P*'); enter non-LS levels "
                         "(e.g. jK coupling) by hand with their g_J")
    return Fraction(int(m.group(1)) - 1, 2), _L_LETTERS.index(m.group(2))


def _subshells(configuration):
    """(Counter {(n, l letter): electrons}, explicit parent L or None) of a NIST configuration."""
    parent = None
    m = re.search(r"\((\d+)([A-Z])\*?(?:<[^>]*>)?\)", configuration)
    if m:
        parent = _L_LETTERS.index(m.group(2))
    shells = Counter()
    for part in re.sub(r"\([^)]*\)", "", configuration).split("."):
        m = re.fullmatch(r"(\d+)([a-z])(\d*)", part.strip())
        if m:
            shells[(int(m.group(1)), m.group(2))] += int(m.group(3) or 1)
    return shells, parent


def infer_active_electron(lower_configuration, upper_configuration):
    """Orbital momenta of a one-electron jump from the two configurations.

    Returns
    -------
    tuple of int or None
        ``(l_lower, l_upper, L_parent)``, or None if they cannot be inferred (more
        than one electron changes subshell, or the core is not closed, one electron
        or one hole, and no parent term is written).
    """
    lo, p_lo = _subshells(lower_configuration)
    up, p_up = _subshells(upper_configuration)
    lo_only, up_only = lo - up, up - lo
    if sum(lo_only.values()) != 1 or sum(up_only.values()) != 1:
        return None
    (n_lo, l_lo), = lo_only
    (n_up, l_up), = up_only
    parent = p_lo if p_lo is not None else p_up
    if parent is None:
        core = [(k, v) for k, v in (lo - lo_only).items() if v < _FULL[k[1]]]
        if not core:
            parent = 0
        elif len(core) == 1 and (core[0][1] == 1 or _FULL[core[0][0][1]] - core[0][1] == 1):
            parent = _l_LETTERS.index(core[0][0][1])      # one electron or one hole outside closed shells
        else:
            return None
    return _l_LETTERS.index(l_lo), _l_LETTERS.index(l_up), parent


def _select(levels, configuration, term, spectrum):
    want = term.replace("*", "").strip()
    rows = [r for r in levels if r["J"] and r["configuration"] == configuration
            and r["term"].replace("*", "").strip() == want]
    if not rows:
        terms = sorted({r["term"] for r in levels if r["configuration"] == configuration})
        hint = f" (terms of {configuration}: {', '.join(terms)})" if terms else " (configuration not found)"
        raise ValueError(f"{spectrum}: no NIST level {configuration} {term}{hint}")
    out = {}
    for r in rows:
        for J in r["J"]:
            out.setdefault(J, (r["energy_cm"], r["g"]))
    return out


def _mean_wavelength_A(entry):
    """Strength-weighted mean zero-field wavelength [A] of an entry (air between 2000 and 20 000 A)."""
    from starkzee.angular import wigner_6j
    from starkzee.utils import vacuum_to_air_wavelength_nm
    S, up, lo = entry["spin"], entry["upper"], entry["lower"]
    weights, wavelengths = [], []
    for a in up["levels"]:
        for b in lo["levels"]:
            Ja, Jb = float(a["J"]), float(b["J"])
            w = (2 * Ja + 1) * (2 * Jb + 1) * wigner_6j(up["L"], Ja, S, Jb, lo["L"], 1) ** 2
            if w > 0:
                weights.append(w)
                wavelengths.append(10.0 * vacuum_to_air_wavelength_nm(1e7 / (a["energy_cm"] - b["energy_cm"])))
    weights = list(map(float, weights))
    return sum(w * x for w, x in zip(weights, wavelengths)) / sum(weights)


def nist_line(spectrum, lower, upper, name=None, mass_amu=None, l=None, L_parent=None, use_nist_g=True,
              levels=None, **download):
    """Line entry (the format of :mod:`starkzee.ls_lines`, shared with zeemanpb) from NIST ASD levels.

    Parameters
    ----------
    spectrum : str
        E.g. ``"He I"`` or ``"C3+"`` (spectroscopic or charge notation).
    lower, upper : tuple of str
        ``(configuration, term)`` as NIST writes them, e.g. ``("1s.2p", "3P*")``.
    name : str, optional
        Entry name (default: spectrum and configurations).
    mass_amu : float, optional
        Emitter mass [u]; default the most abundant isotope with the bound electrons
        (:func:`~starkzee.utils.emitter_mass_amu`). zeemanpb's default is the standard
        atomic weight, so the two packages' entries can differ in this value.
    l : tuple of int, optional
        ``(l_lower, l_upper)`` of the radiating electron, when it cannot be inferred.
    L_parent : int, optional
        Parent orbital momentum, when it cannot be inferred.
    use_nist_g : bool
        Take :math:`g_J` from NIST where it is listed.
    levels : list of dict, optional
        A parsed level table (:func:`read_nist_levels`) instead of the download.
    **download
        ``cache``, ``refresh``, ``timeout`` of :func:`nist_levels`.

    Returns
    -------
    dict
        A validated line entry, with ``source`` and the reference ``wavelength_A``
        (strength-weighted zero-field mean; air above 2000 Å).
    """
    from starkzee.ls_lines import validate_line
    from starkzee.utils import emitter_mass_amu
    sp = parse_spectrum(spectrum)
    spectrum = sp.name
    unknown = set(download) - {"cache", "refresh", "timeout"}
    if unknown:
        raise TypeError(f"nist_line() got unexpected keyword arguments {sorted(unknown)}")
    if levels is None:
        levels = nist_levels(spectrum, **download)
    (conf_lo, term_lo), (conf_up, term_up) = lower, upper
    S_lo, L_lo = _ls_term(term_lo)
    S_up, L_up = _ls_term(term_up)
    if S_lo != S_up:
        raise ValueError(f"{spectrum}: intercombination line ({term_lo} - {term_up}) is not an LS multiplet entry")
    if l is None or L_parent is None:
        inferred = infer_active_electron(conf_lo, conf_up)
        if inferred is None:
            raise ValueError(f"{spectrum}: cannot infer the radiating electron and parent from "
                             f"{conf_lo} - {conf_up}; pass l=(l_lower, l_upper) and L_parent")
        l = inferred[:2] if l is None else l
        L_parent = inferred[2] if L_parent is None else L_parent
    if mass_amu is None:
        A = ISOTOPE_MASS_NUMBER.get(sp.symbol)
        mass_amu = emitter_mass_amu(sp.Z, A, sp.electrons)

    def side(configuration, term, l_side, L):
        found = _select(levels, configuration, term, spectrum)
        out = []
        for J in sorted(found):
            energy, g = found[J]
            level = {"J": int(J) if J.denominator == 1 else float(J), "energy_cm": energy}
            if use_nist_g and g is not None and J > 0:
                level["g"] = g
            out.append(level)
        return {"l": int(l_side), "L": int(L), "levels": out}

    S = S_lo
    entry = {
        "name": name or f"{spectrum} {conf_lo} {term_lo} - {conf_up} {term_up}",
        "transition": f"{conf_lo} {term_lo} - {conf_up} {term_up}",
        "mass_amu": float(mass_amu),
        "spin": int(S) if S.denominator == 1 else float(S),
        "L_parent": int(L_parent),
        "upper": side(conf_up, term_up, l[1], L_up),
        "lower": side(conf_lo, term_lo, l[0], L_lo),
        "source": f"NIST ASD energy levels (retrieved {datetime.date.today().isoformat()})",
    }
    entry = validate_line(entry)
    entry["wavelength_A"] = round(_mean_wavelength_A(entry), 4)
    return entry
