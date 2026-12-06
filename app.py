"""Streamlit hosts a locally bundled React buyer experience and the Python optimizer."""
import base64
import os
from pathlib import Path

import streamlit as st

from zenith.ui import TABLES, calculate_request, load_workspace, workspace_payload


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Zenith | Launch intelligence", page_icon="◭", layout="wide", initial_sidebar_state="collapsed")
output = Path(os.environ.get("ZENITH_OUTPUT_DIR", str(ROOT / "outputs" / "demo")))
bundle = ROOT / "frontend" / "dist" / "zenith.js"
font = ROOT / "frontend" / "dist" / "inter-latin.woff2"
if not bundle.exists() or not font.exists():
    st.error("The interface bundle is missing. In the frontend folder, run npm ci and npm run build, then reload.")
    st.stop()
if not (output / "metrics.json").exists():
    st.title("Welcome to Zenith")
    st.info("Prepare the demo first, then reload this page.")
    st.code("python -m zenith demo", language="shell")
    st.stop()


@st.cache_data
def read_outputs(directory, stamps):
    tables, metrics = load_workspace(directory)
    return tables, workspace_payload(tables, metrics, directory)


stamps = tuple((output / f"{name}.csv").stat().st_mtime_ns for name in TABLES) + ((output / "metrics.json").stat().st_mtime_ns,)
tables, payload = read_outputs(str(output), stamps)
font_data = base64.b64encode(font.read_bytes()).decode("ascii")
# Only the host layout is styled globally; React styles stay isolated in the component shadow root.
st.html(f"""<style>
@font-face {{ font-family:'Zenith Inter'; src:url(data:font/woff2;base64,{font_data}) format('woff2'); font-weight:100 900; font-style:normal; font-display:swap; }}
[data-testid="stHeader"] {{ display:none; }}
.stMainBlockContainer {{ padding:0!important; max-width:none!important; }}
[data-testid="stMain"] {{ overflow:hidden; }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{ gap:0; }}
</style>""")


def on_order_request():
    request = st.session_state["zenith_interface"].get("order_request")
    if request is None:
        return
    try:
        st.session_state["order_result"] = calculate_request(tables, request)
    except (ValueError, TypeError, KeyError) as error:
        st.session_state["order_result"] = {"request_id": request.get("request_id") if isinstance(request, dict) else None, "error": str(error)}


interface = st.components.v2.component(
    "zenith_react_workspace",
    html='<div class="react-root"></div>',
    css=(ROOT / "frontend" / "src" / "styles.css").read_text(encoding="utf-8"),
    js=bundle.read_text(encoding="utf-8"),
    isolate_styles=True,
)
interface(data={**payload, "result": st.session_state.get("order_result")}, key="zenith_interface", on_order_request_change=on_order_request)
