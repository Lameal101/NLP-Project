# ocr/medical_parser.py
"""Clinical OCR post-processing, section splitting, and deterministic lab-row parser."""

from difflib import get_close_matches
import re
from typing import Dict, List, Optional, Tuple


UNIT_FIXES = [
    (r"\bmg/d[l1i]\b", "mg/dL"),
    (r"\bm[gq]/d[l1i]\b", "mg/dL"),
    (r"\bg/d[l1i]\b", "g/dL"),
    (r"\b(?:mm[o0]l/[l1i]|no1/1|snol/1)\b", "mmol/L"),
    (r"\bcells/c[ua]\b", "Cells/cu mm"),
    (r"\blakh[sa]/e[uü]\b", "Lakhs/cu mm"),
    (r"\blakhs/cu\b", "Lakhs/cu mm"),
    (r"\bmi/enm\b", "Million/cu mm"),
    (r"\b[uµ]l\b", "µL"),
    (r"\bIU/[l1i]\b", "IU/L"),
    (r"\bf[l1i]\b", "fL"),
]

# Known lab tests + their standard clinical units when OCR drops or garbles units
STANDARD_LAB_UNITS = {
    "HEMOGLOBIN": "g/dL",
    "TOTAL COUNT": "Cells/cu mm",
    "NEUTROPHILS": "%",
    "LYMPHOCYTES": "%",
    "EOSINOPHILS": "%",
    "MONOCYTES": "%",
    "BASOPHILES": "%",
    "BASOPHILS": "%",
    "RED BLOOD CELLS (RBC)": "Million/cu mm",
    "PACKED CELL VOLUME (PCV)": "%",
    "MCV": "fL",
    "MCH": "pg",
    "MCHC": "g/dL",
    "PLATELET COUNT": "Lakhs/cu mm",
    "SERUM SODIUM (NA+)": "mmol/L",
    "SERUM POTASSIUM (K+)": "mmol/L",
    "SERUM CHLORIDE (CL)": "mmol/L",
}

DITTO_MARKS = {'"', "''", "|", ",,", "do", "ditto", "-"}

SECTION_HEADERS = (
    "PATIENT", "CLINICAL HISTORY", "INDICATION", "FINDINGS",
    "IMPRESSION", "DIAGNOSIS", "MEDICATIONS", "DISCHARGE",
    "INVESTIGATIONS", "COMPLETE BLOOD COUNT", "DIFFERENTIAL COUNT",
    "SERUM ELECTROLYTES", "LIPID PROFILE", "LIVER FUNCTION",
    "KIDNEY FUNCTION", "ADVICE", "FOLLOW UP",
)

LAB_ROW_PATTERN = re.compile(
    r"^(?P<test>[A-Za-z0-9\s\(\)\-\/\+\.%]+?)\s{2,}"
    r"(?P<value>\d[\d,]*(?:[.\-]\d+)?)\s*"
    r"(?P<unit>(?:[A-Za-zµ%\/\^\d]+(?:\s+[A-Za-z]+)?|[|\"',]+))?\s{1,}"
    r"(?P<low>\d[\d,]*(?:\.\d+)?)\s*[-–to]+\s*(?P<high>\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def clean_medical_text(text: str) -> str:
    for pattern, replacement in UNIT_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def split_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, List[str]] = {"GENERAL": []}
    current = "GENERAL"

    for line in text.splitlines():
        compact = re.sub(r"\s+", " ", line.strip().upper().rstrip(":-"))
        nospace = compact.replace(" ", "")
        matched = next(
            (h for h in SECTION_HEADERS if compact.startswith(h) or nospace.startswith(h.replace(" ", ""))),
            None,
        )
        if matched and len(compact) < 55:
            current = matched
            sections.setdefault(current, [])
        else:
            sections[current].append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def _normalize_test_name(raw_name: str) -> str:
    upper = raw_name.strip().upper()
    if upper in STANDARD_LAB_UNITS:
        return upper
    match = get_close_matches(upper, STANDARD_LAB_UNITS.keys(), n=1, cutoff=0.60)
    return match[0] if match else raw_name.strip()


def _parse_numeric(token: str, high_hint: Optional[float] = None) -> float:
    clean = token.replace(",", "").replace("-", ".")
    # Handle thousands separator misread as dot (e.g., 7.500 or 4.000 when range >= 1000)
    if "." in clean:
        parts = clean.split(".")
        if len(parts) == 2 and len(parts[1]) == 3 and (high_hint is None or high_hint >= 1000):
            return float(parts[0] + parts[1])
    return float(clean)


def _repair_range(low: float, high: float) -> Tuple[float, float]:
    """Repair common OCR decimal/zero glitches when low > high (e.g., 10.0-1.0 -> 0-1, 37-5.6 -> 3.7-5.6)."""
    if low <= high:
        return low, high
    if low == 10.0 and high == 1.0:
        return 0.0, 1.0
    if low / 10.0 <= high:
        return round(low / 10.0, 2), high
    if low / 100.0 <= high:
        return round(low / 100.0, 2), high
    return low, high


def parse_lab_results(text: str) -> List[Dict]:
    labs = []
    prev_unit: Optional[str] = None

    for line in text.splitlines():
        m = LAB_ROW_PATTERN.search(line.strip())
        if not m:
            continue

        test_name = _normalize_test_name(m.group("test"))
        high = _parse_numeric(m.group("high"))
        low = _parse_numeric(m.group("low"), high_hint=high)
        low, high = _repair_range(low, high)
        val = _parse_numeric(m.group("value"), high_hint=high)

        raw_unit = (m.group("unit") or "").strip()
        canonical_unit = STANDARD_LAB_UNITS.get(test_name.upper(), "")

        if raw_unit.lower() in DITTO_MARKS and prev_unit:
            unit = prev_unit
        elif canonical_unit and (not raw_unit or len(raw_unit) <= 6 and "/" not in raw_unit and raw_unit != "%"):
            unit = canonical_unit
        elif canonical_unit and raw_unit.lower() in {"cells/ca", "lakha/eu", "mi/enm", "no1/1", "snol/1"}:
            unit = canonical_unit
        else:
            unit = raw_unit or canonical_unit

        if unit:
            prev_unit = unit

        if val < low:
            flag = "LOW"
        elif val > high:
            flag = "HIGH"
        else:
            flag = "NORMAL"

        labs.append({
            "test": test_name,
            "value": val,
            "unit": unit,
            "reference_range": f"{low} - {high}",
            "flag": flag,
        })
    return labs
