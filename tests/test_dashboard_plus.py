"""Load the hybrid dashboard on saved predict-plus outputs."""
from pathlib import Path
import pytest


@pytest.mark.skipif(not Path("outputs/rt04_plus/orders_plus.csv").exists(), reason="Run backtest-plus and predict-plus first")
def test_plus_dashboard_loads_and_switches_sku():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path("app_plus.py").resolve(), default_timeout=60).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    assert len(app.dataframe) >= 5
    app.selectbox[0].select(app.selectbox[0].options[-1]).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
