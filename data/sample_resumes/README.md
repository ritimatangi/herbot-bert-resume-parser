# Sample Resumes Directory

Place your sample resume files here for testing.

## Supported Formats
- **PDF** (.pdf) – text-based or scanned
- **DOCX** (.docx) – Microsoft Word format
- **Image** (.jpg, .jpeg, .png) – scanned resumes or screenshots

## How to Test
1. Drop any resume file into this folder.
2. Run the Streamlit app: `streamlit run app.py`
3. Upload the file through the web UI.
4. The parser will extract text, run NER, and display structured output.

## Notes
- For best OCR results on images, use clear, high-resolution scans.
- Scanned PDFs with no text layer will automatically use OCR fallback.
