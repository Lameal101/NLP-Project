# MedExplain AI — Intelligent Healthcare Document Understanding System

An end-to-end Medical NLP & Document Understanding assistant that reads scanned/digital medical reports, extracts clinical entities and lab tables, masks personal health information (PHI), explains terminology in plain language, and provides grounded Q&A backed by PostgreSQL persistence.

## Features
- **Custom Medical OCR (`ocr/`)**: Hybrid PyMuPDF native PDF extractor + OpenCV preprocessing (upscaling, morphological shadow division, CLAHE contrast, deskewing) + RapidOCR + spatial row reconstruction + clinical unit normalization.
- **Privacy Shield (`nlp/privacy.py`)**: Local PHI de-identification masking patient names, doctor names, dates, phones, emails, and hospital/lab IDs before external LLM calls.
- **Medical NER & Negation (`nlp/ner_negation.py`)**: Extracts clinical terms (`LAB_TEST`, `CONDITION`, `MEDICATION`, `SYMPTOM`, `ABBREVIATION`) with NegEx-style assertion status (`PRESENT`, `NEGATED`, `UNCERTAIN`, `HISTORICAL`) and color-coded inline highlighting.
- **Plain-Language Summarization & Grounded Q&A (`nlp/gemini_service.py`)**: Uses Google Gemini (`google-genai`) with structured Pydantic outputs, verbatim report citations, "Questions to Ask Your Doctor", and clinical safety guardrails (with offline fallback when no API key is set).
- **Readability & Safety Verification (`nlp/readability.py`)**: Tracks Flesch-Kincaid reading grade reduction and verifies negation preservation.
- **PostgreSQL Storage (`db/database.py`)**: Stores uploaded documents, parsed lab results, extracted entities, and Q&A history in `medlens_db`.
- **Interactive Dashboard (`app.py`)**: Streamlit + Plotly UI with lab reference-range visualization, interactive glossary, and report history.

## Setup & Run (Windows)
1. Configure `.env` (copy `.env.example` to `.env` and add your `GEMINI_API_KEY` and PostgreSQL password).
2. Install dependencies into `.venv`:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Launch the interactive dashboard:
   ```powershell
   .\run_app.bat
   ```
   Or run the CLI pipeline directly on a report:
   ```powershell
   .\.venv\Scripts\python.exe main.py samples\report1.jpg
   ```
