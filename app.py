"""Root entrypoint forwarding to `app/app.py` for hosts running `streamlit run app.py`."""

import runpy
from pathlib import Path

APP_PATH = Path(__file__).resolve().parent / "app" / "app.py"
runpy.run_path(str(APP_PATH), run_name="__main__")
