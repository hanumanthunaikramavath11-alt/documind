"""UI integration test against a real running backend populated by scripts.smoke_api."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def main():
    app = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=300).run()
    assert not at.exception, at.exception
    assert len(at.metric) == 3 and len(at.chat_input) == 1
    at.chat_input[0].set_value("What is the Aurora A2 battery capacity?").run()
    assert not at.exception, at.exception
    assert any("4500 mAh" in item.value for item in at.markdown), "Expected sample answer not rendered"
    assert any("<mark>" in item.value and "4500" in item.value for item in at.markdown), "Evidence not highlighted"
    print("Streamlit chat and quote-highlighting integration test passed")


if __name__ == "__main__":
    main()
