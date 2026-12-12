import os
import time

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")

# 1 ropani = 16 aana, 1 aana = 342.25 square feet
UNITS = {"Aana": 1.0, "Ropani": 16.0, "Square feet": 1 / 342.25}

st.set_page_config(
    page_title="Kathmandu Valley House Price Estimator", page_icon="🏠")


def call_api(method, path, payload=None, timeout=15, tries=4):
    """Call the API, retrying only on connection problems and server errors.
    Returns the response, or None if the service stayed unreachable."""
    for attempt in range(tries):
        try:
            if method == "GET":
                r = httpx.get(f"{API_URL}{path}", timeout=timeout)
            else:
                r = httpx.post(f"{API_URL}{path}",
                               json=payload, timeout=timeout)
            if r.status_code < 500:
                return r              # success, or a user error that retrying cannot fix
        except httpx.TransportError:  # cannot connect, or timed out
            pass
        if attempt < tries - 1:
            time.sleep(2 ** attempt)  # wait 1, 2, 4 seconds
    return None


@st.cache_data(ttl=300, show_spinner=False)
def load_choices():
    r = call_api("GET", "/choices")
    return r.json() if r is not None and r.status_code == 200 else None


def friendly_error(r):
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, list):   # validation errors from Pydantic
        return "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in detail)
    return detail or f"Request failed ({r.status_code})."


st.title("🏠 Kathmandu Valley House Price Estimator")
st.caption(
    "A rough estimate from about 940 real listings (2020 asking prices). Not a valuation.")

with st.spinner("Connecting to the prediction service..."):
    choices = load_choices()
if choices is None:
    st.error(
        "The prediction service is not responding. Please try again in a few minutes.")
    st.stop()

neighborhoods = [n for n in choices["neighborhood"]
                 if n != "other"] + ["other"]

with st.form("house"):
    st.subheader("About the house")
    c1, c2 = st.columns([2, 1])
    size = c1.number_input("Land area", min_value=0.1, value=4.0, step=0.5)
    unit = c2.selectbox("Unit", list(UNITS))
    c3, c4 = st.columns(2)
    city = c3.selectbox(
        "City", choices["city"], index=choices["city"].index("Kathmandu"))
    neighborhood = c4.selectbox(
        "Neighborhood", neighborhoods,
        format_func=lambda n: "Other / not listed" if n == "other" else n.title(),
    )

    with st.expander("More details (optional, leave blank if unknown)"):
        d1, d2 = st.columns(2)
        road_width = d1.number_input("Road width (feet)", min_value=3.0, max_value=100.0,
                                     value=None, placeholder="e.g. 13")
        road_type = d2.selectbox("Road type", choices["road_type"],
                                 index=choices["road_type"].index("Unknown"))
        e1, e2, e3, e4 = st.columns(4)
        bedrooms = e1.number_input(
            "Bedrooms", min_value=1, max_value=15, step=1, value=None)
        bathrooms = e2.number_input(
            "Bathrooms", min_value=1, max_value=12, step=1, value=None)
        floors = e3.number_input(
            "Floors", min_value=1.0, max_value=6.0, step=0.5, value=None)
        parking = e4.number_input(
            "Parking", min_value=0, max_value=12, step=1, value=None)
        face = st.selectbox(
            "Facing direction", choices["face"], index=choices["face"].index("East"))

    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    optional = {
        "road_width_ft": road_width, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "floors": floors, "parking": parking,
    }
    payload = {
        "land_aana": round(size * UNITS[unit], 3),
        "city": city, "neighborhood": neighborhood,
        "road_type": road_type, "face": face,
        # blank fields are simply left out
        **{k: v for k, v in optional.items() if v is not None},
    }

    with st.spinner("Estimating..."):
        r = call_api("POST", "/predict", payload)
    if r is None:
        st.error(
            "The prediction service stopped responding. Please try again in a few minutes.")
        st.stop()
    if r.status_code != 200:
        st.error(friendly_error(r))
        st.stop()

    p = r.json()
    st.subheader("Estimate")
    m1, m2, m3 = st.columns(3)
    m1.metric("Low", f"Rs {p['low_npr'] / 1e7:.2f} cr")
    m2.metric("Estimate", f"Rs {p['estimate_npr'] / 1e7:.2f} cr")
    m3.metric("High", f"Rs {p['high_npr'] / 1e7:.2f} cr")
    st.caption(
        "The range should contain the real asking price about 8 times out of 10.")
    for note in p["notes"]:
        st.warning(note)

    st.subheader("Why this estimate?")
    with st.spinner("Writing the explanation (this can take up to a minute)..."):
        e = call_api("POST", "/explain", payload, timeout=150, tries=2)
    if e is not None and e.status_code == 200:
        body = e.json()
        st.markdown(body["explanation"])
        label = "written by a local language model" if body["source"].startswith(
            "ollama") else "generated from the model's numbers"
        st.caption(f"Explanation {label}.")
    else:
        st.info(
            "The explanation is not available right now, but the estimate above is still valid.")
