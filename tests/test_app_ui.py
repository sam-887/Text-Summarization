from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_initial_load():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value == "AI text summarizer"


def test_app_extractive_summarization_and_rouge():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Load sample article
    at.button(key="load_sample_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pasted_text"].split()) > 100

    # Generate extractive summary
    at.button(key="generate_btn").click().run()
    assert not at.exception
    assert at.session_state["summary"]
    assert at.session_state["method_used"] == "Extractive"

    # Compute ROUGE scores
    at.text_area(key="reference_summary").set_value(
        "Automated text summarization uses extractive and abstractive methods to condense long documents."
    ).run()
    at.button(key="calc_rouge_btn").click().run()
    assert not at.exception
    assert at.session_state["rouge_result"] is not None
    assert "rouge1" in at.session_state["rouge_result"]


def test_app_short_text_warning():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.text_area(key="pasted_text").set_value("Too short.").run()
    at.button(key="generate_btn").click().run()
    assert not at.exception
    assert at.warning
    assert "at least 30 words" in at.warning[0].value


def test_app_switch_to_abstractive_settings():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.segmented_control(key="method_selector").set_value("Abstractive").run()
    assert not at.exception
    assert at.selectbox(key="abstractive_model").value == "sshleifer/distilbart-cnn-12-6"
