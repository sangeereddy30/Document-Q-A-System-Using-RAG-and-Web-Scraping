import pytest
from src.document_processing.pdf_loader import load_pdf

def test_rejects_non_pdf():
    with pytest.raises(ValueError, match="valid PDF"):
        load_pdf(b"not a pdf", "sample.pdf")
