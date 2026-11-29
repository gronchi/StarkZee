"""LS-multiplet line entries: the JSON / dict line format shared with zeemanpb.

A line entry describes one LS multiplet (one upper and one lower term)::

    {"name": "He I 5876",                     # unique name
     "transition": "1s2p 3P - 1s3d 3D",       # optional, free text
     "mass_amu": 4.0026,                      # emitter mass [u]
     "wavelength_A": 5875.62,                 # optional reference wavelength [A] (air above 2000 A)
     "spin": 1,                               # total spin S
     "L_parent": 0,                           # orbital momentum of the parent (core)
     "upper": {"l": 2, "L": 2,                # radiating electron l, term L
               "levels": [{"J": 1, "energy_cm": 186101.546, "g": 0.5}, ...]},   # g optional
     "lower": {"l": 1, "L": 1, "levels": [...]},
     "source": "...",                         # optional
     "note": "..."}                           # optional

A line file is a JSON list of entries, or an object with the list under ``"lines"``
(the format of zeemanpb's ``ls_lines.json``). :func:`ls_line` turns an entry into an
:class:`~starkzee.ls_radiator.LSTransition`; :func:`starkzee.nist.nist_line` builds
an entry from NIST ASD.

The entry carries no radial integral: the reduced element uses R = 1 a0 by default
(``radial_a0``), which gives relative strengths, as in zeemanpb. Pass the signed
radial integral ``<n_u l_u| r |n_l l_l>`` [a0] for absolute strengths. A single term
per manifold has no Stark-mixing partner: the static field enters only through
terms added to the radiator (see :class:`~starkzee.ls_radiator.LSTransition`).

The entry carries no natural or electron-impact width (the impact operator needs the
neighbouring terms). For a profile, either give ``electron_widths_eV=(upper, lower)``
[eV] or use per-component Doppler (Voigt) profiles::

    r = ls_line(entry, B=3.0)
    pi, sp, sm = radiator_static_profile(r, Ne_m3, Te_eV, grid_eV, Ti_eV=10.0,
                                         frequency_dependent_width=False)
"""
import json
from fractions import Fraction

_LINE_KEYS = {"name", "mass_amu", "spin", "L_parent", "upper", "lower"}
_OPTIONAL_LINE_KEYS = {"transition", "wavelength_A", "source", "note"}
_TERM_KEYS = {"l", "L", "levels"}
_LEVEL_KEYS = {"J", "energy_cm"}
_OPTIONAL_LEVEL_KEYS = {"g"}
_L_LETTERS = "SPDFGHIKLMNOQ"


def _half_integer(x, what):
    f = Fraction(x).limit_denominator(2)
    if f != x or f < 0:
        raise ValueError(f"{what} must be a non-negative integer or half-integer, got {x!r}")
    return f


def _check_keys(d, required, optional, what):
    if not isinstance(d, dict):
        raise ValueError(f"{what} must be a dict, got {type(d).__name__}")
    missing = required - set(d)
    unknown = set(d) - required - optional
    if missing:
        raise ValueError(f"{what}: missing {sorted(missing)}")
    if unknown:
        raise ValueError(f"{what}: unknown keys {sorted(unknown)} (allowed: {sorted(required | optional)})")


def validate_line(entry):
    """Check one line entry and return a normalized copy (numbers as int or float, levels in order).

    Raises
    ------
    ValueError
        Naming the line and the problem: missing or misspelt keys, J values not allowed
        by L and S, a repeated J, l not changing by 1, or a parent that cannot couple to
        l and L.
    """
    _check_keys(entry, _LINE_KEYS, _OPTIONAL_LINE_KEYS, "line")
    name = entry["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"line name must be a non-empty string, got {name!r}")
    mass = float(entry["mass_amu"])
    if not mass > 0:
        raise ValueError(f"{name}: mass must be positive [u], got {entry['mass_amu']!r}")
    S = _half_integer(entry["spin"], f"{name}: spin")
    Lp = int(entry["L_parent"])
    if Lp != entry["L_parent"] or Lp < 0:
        raise ValueError(f"{name}: L_parent must be a non-negative integer")
    out = {k: entry[k] for k in _OPTIONAL_LINE_KEYS if k in entry}
    if "wavelength_A" in out:
        out["wavelength_A"] = float(out["wavelength_A"])
    out.update(name=name, mass_amu=mass, spin=float(S), L_parent=Lp)
    for side in ("upper", "lower"):
        t = entry[side]
        _check_keys(t, _TERM_KEYS, set(), f"{name}: {side}")
        l, L = int(t["l"]), int(t["L"])
        if l != t["l"] or L != t["L"] or l < 0 or L < 0:
            raise ValueError(f"{name}: {side} l and L must be non-negative integers")
        if not abs(Lp - l) <= L <= Lp + l:
            raise ValueError(f"{name}: {side} L = {L} cannot be formed from L_parent = {Lp} and l = {l}")
        if not t["levels"]:
            raise ValueError(f"{name}: {side} has no levels")
        levels, seen = [], set()
        for lev in t["levels"]:
            _check_keys(lev, _LEVEL_KEYS, _OPTIONAL_LEVEL_KEYS, f"{name}: {side} level")
            J = _half_integer(lev["J"], f"{name}: {side} J")
            if not (abs(L - S) <= J <= L + S) or (J - L - S).denominator != 1:
                raise ValueError(f"{name}: {side} J = {J} not allowed for L = {L}, S = {S}")
            if J in seen:
                raise ValueError(f"{name}: {side} J = {J} given twice")
            seen.add(J)
            level = {"J": int(J) if J.denominator == 1 else float(J), "energy_cm": float(lev["energy_cm"])}
            if lev.get("g") is not None:
                level["g"] = float(lev["g"])
            levels.append(level)
        out[side] = {"l": l, "L": L, "levels": levels}
    if abs(out["upper"]["l"] - out["lower"]["l"]) != 1:
        raise ValueError(f"{name}: the radiating electron must change l by 1 "
                         f"(upper l = {out['upper']['l']}, lower l = {out['lower']['l']})")
    return out


def load_lines(path):
    """Validated line entries from a JSON line file (a list, or an object with a ``"lines"`` list)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("lines", None)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of lines, or an object with a 'lines' list")
    lines = [validate_line(d) for d in data]
    names = [d["name"] for d in lines]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"{path}: repeated line names {repeated}")
    return lines


def save_lines(lines, path):
    """Write line entries (validated) to a JSON line file, one level per text line."""
    order = ["name", "transition", "mass_amu", "wavelength_A", "spin", "L_parent", "upper", "lower", "source", "note"]
    blocks = []
    for entry in (validate_line(d) for d in lines):
        rows = []
        for key in order:
            if key not in entry:
                continue
            if key in ("upper", "lower"):
                t = entry[key]
                levels = ",\n       ".join(json.dumps(lev, ensure_ascii=False) for lev in t["levels"])
                rows.append(f'  "{key}": {{"l": {t["l"]}, "L": {t["L"]}, "levels": [\n       {levels}]}}')
            else:
                rows.append(f'  {json.dumps(key)}: {json.dumps(entry[key], ensure_ascii=False)}')
        blocks.append(" {\n" + ",\n".join(rows) + "}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(blocks) + "\n]\n")


def find_line(lines, name):
    """The entry called ``name`` (case and spacing ignored) in a list of entries or a line file."""
    if not isinstance(lines, list):
        lines = load_lines(lines)
    key = " ".join(name.split()).lower()
    for entry in lines:
        if " ".join(entry["name"].split()).lower() == key:
            return entry
    raise ValueError(f"no line {name!r}; available: {', '.join(e['name'] for e in lines)}")


def _emitter_charge(name):
    from starkzee.spectra import parse_spectrum
    parts = name.split()
    for k in (2, 1):
        try:
            return float(parse_spectrum(" ".join(parts[:k])).charge)
        except ValueError:
            continue
    return 0.0


def ls_line(entry, B, lines=None, radial_a0=1.0, use_tabulated_g=True, emitter_charge=None, **radiator_options):
    """LSTransition radiator for a line entry (the JSON / dict format shared with zeemanpb).

    Parameters
    ----------
    entry : dict or str
        A line entry, or the name of one in ``lines``.
    B : float
        Magnetic field [T].
    lines : list of dict or path-like, optional
        Entries, or a JSON line file, to look ``entry`` up by name.
    radial_a0 : float
        Signed radial integral of the radiating electron [a0]; 1 gives relative strengths.
    use_tabulated_g : bool
        Use the measured ``g`` of the entry in the diagonal Zeeman term where given.
    emitter_charge : float, optional
        Charge of the emitter; default read from the spectrum at the start of the name
        (``"C III 4647"`` -> 2), else 0.
    **radiator_options
        Further keywords of :class:`~starkzee.ls_radiator.LSTransition` (``zeeman``,
        ``electron_widths_eV``, ...).

    Returns
    -------
    LSTransition
        With ``line_energy_eV`` (difference of the (2J+1)-weighted term energies) and
        ``entry``. The term parities are (-1)^l (only their difference matters here).
    """
    from starkzee.ls_radiator import LSTerm, LSTransition, one_electron_reduced
    from starkzee.utils import wavenumber_cm_to_energy_eV

    if isinstance(entry, str):
        if lines is None:
            raise ValueError("give the line entry as a dict, or pass lines= to look it up by name")
        entry = find_line(lines, entry)
    d = validate_line(entry)
    S, Lp = d["spin"], d["L_parent"]
    terms = {}
    for side in ("upper", "lower"):
        t = d[side]
        energies = {float(lev["J"]): lev["energy_cm"] for lev in t["levels"]}
        g = {float(lev["J"]): lev["g"] for lev in t["levels"] if "g" in lev} if use_tabulated_g else {}
        label = f"{side} {int(2 * S + 1)}{_L_LETTERS[t['L']]}"
        terms[side] = LSTerm(label, t["L"], S, 1 if t["l"] % 2 == 0 else -1, energies, 0.0, g or None)
    up, lo = d["upper"], d["lower"]
    reduced = one_electron_reduced(up["l"], up["L"], lo["l"], lo["L"], Lp, radial_a0)
    if reduced == 0.0:
        raise ValueError(f"{d['name']}: the reduced dipole element vanishes for these l, L and L_parent")
    options = dict(mass_amu=d["mass_amu"],
                   emitter_charge=_emitter_charge(d["name"]) if emitter_charge is None else emitter_charge)
    options.update(radiator_options)
    radiator = LSTransition([terms["upper"]], [terms["lower"]], {(terms["upper"].label, terms["lower"].label): reduced},
                            B, **options)
    line_cm = terms["upper"].mean_energy_cm - terms["lower"].mean_energy_cm
    radiator.line_energy_eV = float(wavenumber_cm_to_energy_eV(line_cm))
    radiator.entry = d
    return radiator
