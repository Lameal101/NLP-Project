# ocr/extractor.py
from pathlib import Path
from typing import Dict, List
import cv2
import fitz  # PyMuPDF
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from ocr.layout import OCRToken, reconstruct_lines
from ocr.preprocess import preprocess_for_ocr


class MedicalDocumentExtractor:
    def __init__(self):
        self.ocr = RapidOCR()

    def extract(self, file_path: str) -> Dict:
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext == ".pdf":
            return self._extract_pdf(path)
        elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}:
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"Could not read image: {file_path}")
            page_res = self._ocr_image(img, page_num=1)
            return {
                "file": path.name,
                "pages": [page_res],
                "full_text": page_res["text"],
            }
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _extract_pdf(self, path: Path) -> Dict:
        doc = fitz.open(str(path))
        pages = []

        for idx, page in enumerate(doc, start=1):
            native_text = page.get_text("text").strip()
            # If PDF has real selectable text (>40 chars), use native extraction
            if len(native_text) > 40:
                words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
                tokens = [
                    OCRToken(
                        text=w[4],
                        confidence=1.0,
                        x_min=w[0],
                        y_center=(w[1] + w[3]) / 2.0,
                        height=max(w[3] - w[1], 8.0),
                    )
                    for w in words
                ]
                lines = reconstruct_lines(tokens)
                pages.append({
                    "page": idx,
                    "method": "native_pdf",
                    "lines": lines,
                    "text": "\n".join(l["text"] for l in lines),
                })
            else:
                # Scanned PDF page -> render at 300 DPI -> preprocess -> OCR
                pix = page.get_pixmap(dpi=300)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                img_bgr = (
                    cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                    if pix.n == 4
                    else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                )
                pages.append(self._ocr_image(img_bgr, page_num=idx))

        doc.close()
        return {
            "file": path.name,
            "pages": pages,
            "full_text": "\n\n".join(p["text"] for p in pages),
        }

    def _ocr_image(self, img_bgr: np.ndarray, page_num: int) -> Dict:
        cleaned = preprocess_for_ocr(img_bgr)
        result, _ = self.ocr(cleaned, use_det=True, use_cls=False, use_rec=True)

        tokens: List[OCRToken] = []
        if result:
            for box, text, score in result:
                xs = [pt[0] for pt in box]
                ys = [pt[1] for pt in box]
                tokens.append(
                    OCRToken(
                        text=text,
                        confidence=float(score),
                        x_min=min(xs),
                        y_center=sum(ys) / 4.0,
                        height=max(ys) - min(ys),
                    )
                )

        lines = reconstruct_lines(tokens)
        return {
            "page": page_num,
            "method": "rapidocr_preprocessed",
            "lines": lines,
            "text": "\n".join(l["text"] for l in lines),
        }