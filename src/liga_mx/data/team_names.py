"""team_names.py — normalización y nombres canónicos de equipos Liga MX.

Mapeo comprensivo (78 equipos) que cubre:
- Nombres actuales (2024-2026)
- Nombres históricos (Football-Data.co.uk, 2012-2023)
- Nombres API-Football / Sportmonks
- Equipos desaparecidos/descendidos (Veracruz, Chiapas, Lobos BUAP, Monarcas→Mazatlán)
- Equipos de Expansión/Ascenso (para datos históricos completos)
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

UNKNOWN: set[str] = set()

# Mapeo canónico comprensivo (78 variantes → 18 nombres actuales + históricos)
# Formato: "nombre_normalizado" -> "Nombre_Canónico"
ALIASES: dict[str, str] = {
    # América
    "america": "America",
    "club america": "America",
    "club america club america": "America",

    # Atlas
    "atlas": "Atlas",
    "csyd atlas de guadalajara": "Atlas",

    # Atletico San Luis
    "atletico san luis": "Atletico San Luis",
    "atletico de san luis": "Atletico San Luis",
    "atl san luis": "Atletico San Luis",

    # Chivas / Guadalajara
    "guadalajara": "Chivas",
    "cd guadalajara": "Chivas",
    "guadalajara chivas": "Chivas",

    # Cruz Azul
    "cruz azul": "Cruz Azul",
    "cruz azul fc": "Cruz Azul",
    "cf cruz azul": "Cruz Azul",

    # León
    "leon": "Leon",
    "club leon": "Leon",

    # Mazatlán FC (antes Monarcas Morelia)
    "mazatlan fc": "Mazatlan FC",
    "mazatlan": "Mazatlan FC",
    "monarcas": "Mazatlan FC",  # Histórico: Monarcas Morelia → Mazatlán (2020)
    "monarcas morelia": "Mazatlan FC",
    "club atletico morelia": "Mazatlan FC",
    "morelia": "Mazatlan FC",

    # Monterrey
    "monterrey": "Monterrey",
    "cf monterrey": "Monterrey",

    # Necaxa
    "necaxa": "Necaxa",
    "club necaxa": "Necaxa",

    # Pachuca
    "pachuca": "Pachuca",
    "cf pachuca": "Pachuca",

    # Puebla
    "puebla": "Puebla",
    "puebla fc": "Puebla",

    # Querétaro
    "queretaro": "Queretaro",
    "queretaro fc": "Queretaro",

    # San Luis (histórico, antes de 2017)
    "san luis": "San Luis",
    "real san luis": "San Luis",

    # Santos Laguna
    "santos laguna": "Santos Laguna",
    "santos": "Santos Laguna",
    "club santos laguna": "Santos Laguna",

    # Tigres UANL
    "tigres": "Tigres UANL",
    "tigres uanl": "Tigres UANL",
    "u a n l tigres": "Tigres UANL",
    "uanl": "Tigres UANL",

    # Tijuana
    "tijuana": "Tijuana",
    "club tijuana": "Tijuana",
    "club tijuana xoloitzcuintles de caliente": "Tijuana",
    "xolos": "Tijuana",

    # Toluca
    "toluca": "Toluca",
    "deportivo toluca fc": "Toluca",

    # Pumas UNAM
    "pumas": "Pumas UNAM",
    "pumas unam": "Pumas UNAM",
    "unam pumas": "Pumas UNAM",
    "u n a m pumas": "Pumas UNAM",
    "club universidad nacional": "Pumas UNAM",

    # FC Juárez
    "fc juarez": "FC Juarez",
    "juarez": "FC Juarez",

    # Equipos desaparecidos / descendidos (importante para histórico 2012-2019)
    "veracruz": "Veracruz",  # Desafiliado 2019
    "chivas veracruz": "Veracruz",
    "tiburones rojos": "Veracruz",

    "chiapas": "Chiapas",  # Desafiliado 2017
    "cafetaleros de chiapas": "Chiapas",
    "jaguares de chiapas": "Chiapas",

    "lobos buap": "Lobos BUAP",  # Descendido 2019
    "lobos": "Lobos BUAP",

    "atlante": "Atlante",  # No en 1ra desde 2014
    "atlante fc": "Atlante",
    "potros de hierro": "Atlante",

    # Equipos de Expansión / Ascenso (para datos históricos completos)
    "u de g": "Leones Negros",
    "leones negros": "Leones Negros",
    "leones negros udg": "Leones Negros",

    "correcaminos": "Correcaminos",
    "correcaminos uat": "Correcaminos",

    "dorados": "Dorados",
    "dorados de sinaloa": "Dorados",

    "celaya": "Celaya",

    "tampico madero": "Tampico Madero",
    "tampico": "Tampico Madero",

    "venados": "Venados",
    "venados fc": "Venados",

    "cancun fc": "Cancun FC",
    "cancun": "Cancun FC",

    "atletico morelia": "Atletico Morelia",
    "morelia fc": "Atletico Morelia",

    "cimarrones": "Cimarrones",
    "cimarrones de sonora": "Cimarrones",

    "tepatitlan": "Tepatitlan",
    "tepatitlan fc": "Tepatitlan",

    "zacatecas": "Mineros Zacatecas",
    "mineros zacatecas": "Mineros Zacatecas",
    "mineros": "Mineros Zacatecas",

    "tlaxcala": "Tlaxcala",
    "tlaxcala fc": "Tlaxcala",

    "raya2": "Raya2 Expansion",
    "raya2 expansion": "Raya2 Expansion",

    "pumas tabasco": "Pumas Tabasco",

    "tapatio": "Tapatio",
    "tapatio fc": "Tapatio",
}

# Nombres canónicos oficiales (para display/output)
CANONICAL_NAMES = [
    "America",
    "Atlas",
    "Atletico San Luis",
    "Chivas",
    "Cruz Azul",
    "FC Juarez",
    "Leon",
    "Mazatlan FC",
    "Monterrey",
    "Necaxa",
    "Pachuca",
    "Puebla",
    "Queretaro",
    "Santos Laguna",
    "Tigres UANL",
    "Tijuana",
    "Toluca",
    "Pumas UNAM",
    # Históricos
    "Veracruz",
    "Chiapas",
    "Lobos BUAP",
    "Monarcas",
    "Atlante",
    "Leones Negros",
    "Correcaminos",
    "Dorados",
    "Celaya",
    "Tampico Madero",
    "Venados",
    "Cancun FC",
    "Atletico Morelia",
    "Cimarrones",
    "Tepatitlan",
    "Mineros Zacatecas",
    "Tlaxcala",
    "Raya2 Expansion",
    "Pumas Tabasco",
    "Tapatio",
]


def norm(s: str | None) -> str | None:
    """Normalize string: lowercase, strip accents, collapse spaces, remove punctuation."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return None
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def canon(s: str | None) -> str | None:
    """Map normalized string to canonical team name."""
    n = norm(s)
    if n is None:
        return None
    if n in ALIASES:
        return ALIASES[n]
    UNKNOWN.add(n)
    # Try fuzzy match: check if any alias is contained in the normalized string
    for alias, canonical in ALIASES.items():
        if alias in n or n in alias:
            return canonical
    return n.title()  # Fallback: title case


def canon_series(ser: pd.Series) -> pd.Series:
    """Apply canon to a pandas Series."""
    return ser.map(canon)


def get_canonical_names() -> list[str]:
    """Return list of canonical team names."""
    return CANONICAL_NAMES.copy()


def get_aliases() -> dict[str, str]:
    """Return the full aliases mapping."""
    return ALIASES.copy()


def report_unknown() -> set[str]:
    """Return set of unknown team names encountered."""
    return UNKNOWN.copy()


def clear_unknown() -> None:
    """Clear the unknown set."""
    UNKNOWN.clear()


__all__ = [
    "norm",
    "canon",
    "canon_series",
    "get_canonical_names",
    "get_aliases",
    "report_unknown",
    "clear_unknown",
    "UNKNOWN",
    "ALIASES",
    "CANONICAL_NAMES",
]