"""Convenience launcher: `python app.py` starts the dashboard."""
import os
import subprocess
import sys

from database.db_setup import init_db

if __name__ == "__main__":
    init_db()
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.join(here, "dashboard", "streamlit_app.py")])
