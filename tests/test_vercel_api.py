from unittest.mock import patch

import pymupdf
from starlette.testclient import TestClient

from api.index import app

client = TestClient(app)


def test_vercel_homepage_and_health():
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "AI Text Summarizer" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"


def test_vercel_extract_txt_and_pdf():
    r_txt = client.post(
        "/api/extract",
        files={"file": ("notes.txt", b"Hello world from TXT file.", "text/plain")},
    )
    assert r_txt.status_code == 200
    assert r_txt.json()["text"] == "Hello world from TXT file."

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Selectable PDF content for Vercel test.")
    pdf_bytes = doc.tobytes()
    doc.close()

    r_pdf = client.post(
        "/api/extract",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_pdf.status_code == 200
    assert "Selectable PDF content" in r_pdf.json()["text"]


def test_vercel_summarize_extractive_and_rouge():
    article = (
        "Machine learning enables computers to learn patterns from large datasets. "
        "Supervised learning uses labeled examples to train predictive models accurately. "
        "Unsupervised learning discovers hidden structures in unlabeled data automatically. "
        "Deep neural networks have achieved strong results in vision and language tasks. "
        "Evaluating models on held-out test data prevents overfitting and measures generalization. "
        "Clear documentation and reproducible experiments are essential in data science."
    )
    r_sum = client.post(
        "/api/summarize",
        json={"text": article, "method": "Extractive", "ratio": 35},
    )
    assert r_sum.status_code == 200
    data = r_sum.json()
    assert data["summary"]
    assert data["method"] == "Extractive"

    r_rouge = client.post(
        "/api/rouge",
        json={"reference": article, "candidate": data["summary"]},
    )
    assert r_rouge.status_code == 200
    scores = r_rouge.json()["scores"]
    assert set(scores.keys()) == {"rouge1", "rouge2", "rougeL"}


def test_vercel_abstractive_requires_token_or_uses_hf_api():
    long_enough = " ".join(["word"] * 35) + "."
    with patch.dict("os.environ", {}, clear=True):
        r_missing = client.post(
            "/api/summarize",
            json={"text": long_enough, "method": "Abstractive"},
        )
        assert r_missing.status_code == 400
        assert "HF_API_TOKEN" in r_missing.json()["error"]

    with patch(
        "api.index.summarize_long_via_hf_api",
        return_value="Mocked abstractive summary.",
    ):
        r_ok = client.post(
            "/api/summarize",
            json={"text": long_enough, "method": "Abstractive"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["summary"] == "Mocked abstractive summary."
