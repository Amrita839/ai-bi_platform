"""Optional usage analytics. Does nothing unless the IDs below are set.

GA_MEASUREMENT_ID  -> Google Analytics 4 page views
MIXPANEL_TOKEN     -> Mixpanel events (queries, forecasts, churn runs, reports)
"""
import os
import uuid

from dotenv import load_dotenv

load_dotenv()


def _setting(name: str) -> str:
    try:
        import streamlit as st
        val = st.secrets.get(name, "")
        if val:
            return str(val)
    except Exception:
        pass
    return os.getenv(name, "")


def inject_ga():
    ga_id = _setting("GA_MEASUREMENT_ID")
    if not ga_id:
        return
    import streamlit.components.v1 as components
    components.html(f"""
<script async src="https://www.googletagmanager.com/gtag/js?id={ga_id}"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){{dataLayer.push(arguments);}}
  gtag('js', new Date());
  gtag('config', '{ga_id}', {{ page_location: window.parent.location.href, page_title: 'AI BI Platform' }});
</script>""", height=0)


def track(event: str, props: dict | None = None):
    token = _setting("MIXPANEL_TOKEN")
    if not token:
        return
    try:
        import streamlit as st
        from mixpanel import Mixpanel
        uid = st.session_state.setdefault("_visitor_id", str(uuid.uuid4()))
        Mixpanel(token).track(uid, event, props or {})
    except Exception:
        pass  # analytics must never break the app
