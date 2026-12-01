from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("cv2")
pytest.importorskip("av")

from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def disable_local_demo(monkeypatch):
    monkeypatch.setenv("AI_USE_DEMO", "0")


def test_ui_no_model_and_invalid_checkpoint():
    script = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(script)).run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "AI Use Detection"
    assert "UNKNOWN" in app.sidebar.caption[0].value
    app.sidebar.text_input[0].set_value("missing-checkpoint.pt").run(timeout=20)
    assert not app.exception
    assert app.error


def test_ui_wav_upload_without_model():
    import io
    import wave

    content = io.BytesIO()
    with wave.open(content, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(bytes(64000))
    script = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(script)).run(timeout=20)
    app.file_uploader[0].upload("silence.wav", content.getvalue(), "audio/wav").run()
    app.button[0].click().run(timeout=20)
    assert not app.exception
    assert not app.error
    assert any("UNKNOWN" in item.value for item in app.markdown)
