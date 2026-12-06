"""Exercise the real Streamlit script with saved end-to-end outputs."""
from pathlib import Path
import pytest


@pytest.mark.skipif(not Path("outputs/demo/metrics.json").exists(), reason="Run python -m zenith demo first")
def test_dashboard_loads_forecast_and_recomputes_orders():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=30).run()
    assert not app.exception
    assert app.selectbox[0].value == "N001"
    assert len(app.get("plotly_chart")) == 1
    assert len(app.dataframe) >= 6
    baseline = float(app.metric[4].value.replace(",", ""))
    app.number_input[0].set_value(3.).run()
    assert not app.exception
    increased = float(app.metric[4].value.replace(",", ""))
    assert increased >= baseline
    app.checkbox[0].check().run()
    assert not app.exception
    app.selectbox[0].select("N150").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
