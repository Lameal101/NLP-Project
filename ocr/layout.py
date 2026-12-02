from dataclasses import dataclass
from typing import List


@dataclass
class OCRToken:
    text: str
    confidence: float
    x_min: float
    y_center: float
    height: float


def reconstruct_lines(tokens: List[OCRToken], y_tolerance_ratio: float = 0.6) -> List[dict]:
    if not tokens:
        return []

    # Sort top-to-bottom first
    tokens = sorted(tokens, key=lambda t: t.y_center)

    rows: List[List[OCRToken]] = []
    for tok in tokens:
        placed = False
        for row in rows:
            row_y = sum(t.y_center for t in row) / len(row)
            row_h = max(sum(t.height for t in row) / len(row), 10.0)
            if abs(tok.y_center - row_y) <= row_h * y_tolerance_ratio:
                row.append(tok)
                placed = True
                break
        if not placed:
            rows.append([tok])

    reconstructed = []
    for row in rows:
        row.sort(key=lambda t: t.x_min)
        line_text = "   ".join(t.text.strip() for t in row if t.text.strip())
        avg_conf = sum(t.confidence for t in row) / len(row)
        reconstructed.append({
            "text": line_text,
            "confidence": round(avg_conf, 3),
            "low_confidence": avg_conf < 0.75,
        })

    return reconstructed