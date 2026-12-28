from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_opens_with_a_finished_demo():
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    assert any("Recommendation" in m.value for m in at.markdown)


def test_every_question_runs_and_ask_replies():
    at = AppTest.from_file(APP, default_timeout=90).run()
    for q in at.selectbox[0].options if at.selectbox[0].label == "Question" else []:
        at.selectbox[0].set_value(q)
        at.button[0].click().run()
        assert not at.exception
    at.chat_input[0].set_value("What if we raise cookies by 5%?").run()
    assert not at.exception
    assert any("Millet Cookies at +5.0%" in m.value for m in at.markdown)


def test_upload_mode_without_a_file_explains_itself():
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio[0].set_value("Upload my own").run()
    at.button[0].click().run()
    assert not at.exception and at.error
