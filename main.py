# main.py
"""CLI runner for testing the OCR + NLP + PostgreSQL pipeline."""

import json
import sys
from dotenv import load_dotenv

from nlp.pipeline import process_document_file

load_dotenv()


def run_pipeline(file_path: str, save_to_db: bool = True) -> None:
    result = process_document_file(file_path, save_to_db=save_to_db)
    preview = {
        "document_id": result["document_id"],
        "filename": result["filename"],
        "ocr_method": result["ocr_method"],
        "low_confidence_warnings": result["low_conf_count"],
        "phi_redactions": result["redaction_count"],
        "readability": result["quality"],
        "parsed_labs": result["labs"],
        "entities_count": len(result["entities"]),
        "sections": list(result["sections"].keys()),
        "summary": result["summary"],
    }
    print(json.dumps(preview, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <path-to-medical-pdf-image-or-txt>")
        sys.exit(1)
    run_pipeline(sys.argv[1])
