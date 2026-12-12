"""
Nairobi Road Risk Checker — Streamlit version.

Runs your actual trained CNN + Random Forest directly in Python (no porting
to JavaScript, no browser sandbox), so it can fetch live weather and search
places normally. Deploy for free on Streamlit Community Cloud for a public
link reachable from any device, including your phone.

Expected files next to this script:
  model_artifacts/stage1_grids.npz
  model_artifacts/stage1_cnn.npz
  model_artifacts/stage2_rf.joblib
  model_artifacts/typical_defaults.json
  nairobi_traffic_risk_dataset.xlsx   (notebook 02's export -- for the map's historical crash dots)
"""
import json
import datetime as dt

import numpy as np
import pandas as pd
import joblib
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "model_artifacts"


# ---------------------------------------------------------------- constants
NAIROBI_BOUNDS = {"lat_min": -1.444, "lat_max": -1.163, "lon_min": 36.650, "lon_max": 37.103}
CELL_SIZE_M = 100.0
METERS_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = METERS_PER_DEG_LAT * np.cos(
    np.radians((NAIROBI_BOUNDS["lat_min"] + NAIROBI_BOUNDS["lat_max"]) / 2)
)
TIER_COLORS = {1: "#2a6f97", 2: "#52b69a", 3: "#d9a441", 4: "#e63946"}
SEVERITY_LABELS = {1: "Lowest severity", 2: "Low-moderate", 3: "Moderate-high", 4: "Most severe"}
ROAD_CLASS_LABELS = {5: "motorway/trunk", 4: "primary", 3: "secondary", 2: "tertiary", 1: "residential", 0: "service/unclassified"}

NAIROBI_PLACES = {
    "CBD / City Centre": (-1.2833, 36.8167), "Westlands": (-1.2676, 36.8041),
    "Kilimani": (-1.2921, 36.7872), "Karen": (-1.3194, 36.7076),
    "Lavington": (-1.2793, 36.7686), "Kileleshwa": (-1.2833, 36.7833),
    "Upper Hill": (-1.2986, 36.8167), "South B": (-1.3089, 36.8347),
    "South C": (-1.3167, 36.8167), "Industrial Area": (-1.3081, 36.8422),
    "Eastleigh": (-1.2764, 36.8500), "Kasarani": (-1.2228, 36.8989),
    "Embakasi": (-1.3167, 36.8833), "Donholm": (-1.2931, 36.8803),
    "Buruburu": (-1.2833, 36.8667), "Langata": (-1.3621, 36.7500),
    "Dagoretti": (-1.2958, 36.7439), "Kawangware": (-1.2833, 36.7500),
    "Parklands": (-1.2614, 36.8156), "Muthaiga": (-1.2500, 36.8167),
    "Gigiri": (-1.2333, 36.8083), "Kahawa": (-1.1833, 36.9333),
    "Dandora": (-1.2500, 36.8944), "Kayole": (-1.2778, 36.9167),
    "Ruai": (-1.2833, 36.9833), "Uhuru Highway / Haile Selassie Rbt": (-1.2864, 36.8231),
    "JKIA": (-1.3192, 36.9278),
}

st.set_page_config(page_title="Nairobi Road Risk Checker", layout="wide")


@st.cache_resource
def load_artifacts():
    grids = np.load(ARTIFACTS_DIR / "stage1_grids.npz")
    cnn = np.load(ARTIFACTS_DIR / "stage1_cnn.npz")
    bundle = joblib.load(ARTIFACTS_DIR / "stage2_rf.joblib")
    with open(ARTIFACTS_DIR / "typical_defaults.json") as f:
        typical_defaults = json.load(f)
    historical = None
    try:
        hdf = pd.read_excel(BASE_DIR / "nairobi_traffic_risk_dataset.xlsx", sheet_name="grid_cell_data")
        hlat, hlon = grid_to_latlon(hdf["grid_row"].values, hdf["grid_col"].values)
        # Pre-build this as one GeoJSON FeatureCollection (not thousands of separate
        # Python marker objects) so re-rendering the map on every click/rerun is cheap --
        # this dict gets cached here and reused as-is, instead of being rebuilt each time.
        historical = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(lo), float(la)]},
                    "properties": {"tier": int(t)},
                }
                for la, lo, t in zip(hlat, hlon, hdf["risk_tier"].values)
            ],
        }
    except FileNotFoundError:
        pass
    return grids, cnn, bundle, typical_defaults, historical


def grid_to_latlon(row, col):
    lat = NAIROBI_BOUNDS["lat_min"] + (row + 0.5) * CELL_SIZE_M / METERS_PER_DEG_LAT
    lon = NAIROBI_BOUNDS["lon_min"] + (col + 0.5) * CELL_SIZE_M / M_PER_DEG_LON
    return lat, lon


def latlon_to_grid(lat, lon):
    row = int((lat - NAIROBI_BOUNDS["lat_min"]) * METERS_PER_DEG_LAT / CELL_SIZE_M)
    col = int((lon - NAIROBI_BOUNDS["lon_min"]) * M_PER_DEG_LON / CELL_SIZE_M)
    return row, col


def in_bounds(lat, lon):
    return (NAIROBI_BOUNDS["lat_min"] <= lat <= NAIROBI_BOUNDS["lat_max"]
            and NAIROBI_BOUNDS["lon_min"] <= lon <= NAIROBI_BOUNDS["lon_max"])


# ---------------------------------------------------------------- CNN forward pass (inference only)
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _conv2d_forward(x, W, b):
    N, H, Wd, C_in = x.shape
    kh, kw, _, C_out = W.shape
    H_out, W_out = H - kh + 1, Wd - kw + 1
    out = np.zeros((N, H_out, W_out, C_out), dtype=np.float32)
    for i in range(H_out):
        for j in range(W_out):
            out[:, i, j, :] = np.tensordot(x[:, i:i + kh, j:j + kw, :], W, axes=([1, 2, 3], [0, 1, 2])) + b
    return out


def _maxpool2d_forward(x, size=2, stride=2):
    N, H, W, C = x.shape
    H_out, W_out = (H - size) // stride + 1, (W - size) // stride + 1
    out = np.zeros((N, H_out, W_out, C), dtype=np.float32)
    for i in range(H_out):
        for j in range(W_out):
            out[:, i, j, :] = x[:, i * stride:i * stride + size, j * stride:j * stride + size, :].max(axis=(1, 2))
    return out


def nearest_osm_cell(has_osm_grid, row, col, max_r=4):
    n_rows, n_cols = has_osm_grid.shape
    if 0 <= row < n_rows and 0 <= col < n_cols and has_osm_grid[row, col]:
        return row, col
    for r in range(1, max_r + 1):
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                if max(abs(dr), abs(dc)) != r:
                    continue
                rr, cc = row + dr, col + dc
                if 0 <= rr < n_rows and 0 <= cc < n_cols and has_osm_grid[rr, cc]:
                    return rr, cc
    return None


def geocode_place(query):
    """Live place search via OpenStreetMap's Nominatim geocoder, restricted to a
    Nairobi bounding box. Unlike Open-Meteo's geocoder (which only knows towns/cities,
    not neighborhoods, streets or landmarks), Nominatim is built on OSM data and
    actually indexes estates, roads and points of interest. Returns a list of
    (label, lat, lon) tuples, or (None, error_message) wrapped as a single-item
    error marker if the request itself failed."""
    if not query or len(query.strip()) < 2:
        return []
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": query.strip(), "format": "jsonv2", "limit": 10,
                "viewbox": f"{NAIROBI_BOUNDS['lon_min']},{NAIROBI_BOUNDS['lat_max']},"
                           f"{NAIROBI_BOUNDS['lon_max']},{NAIROBI_BOUNDS['lat_min']}",
                "bounded": 1,
            },
            headers={"User-Agent": "NairobiRoadRiskDashboard/1.0 (student research project)"},
            timeout=6,
        )
        r.raise_for_status()
        results = r.json() or []
    except Exception as e:
        return [(f"__error__ {type(e).__name__}: {e}", None, None)]

    out = []
    for res in results:
        try:
            lat, lon = float(res["lat"]), float(res["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not in_bounds(lat, lon):
            continue
        label = res.get("display_name", f"{lat:.4f}, {lon:.4f}")
        out.append((label, lat, lon))
    return out


def fetch_weather(lat, lon, date_str, hour):
    """Live weather from Open-Meteo. Returns (temp_c, rain_bool, source) or (None, None, None) on failure."""
    today = dt.date.today()
    chosen = dt.date.fromisoformat(date_str)
    is_past = chosen < today
    # Open-Meteo's forecast endpoint only covers roughly the next 16 days -- anything
    # further out than that returns a 400, so catch it here with a clear message
    # instead of letting the raw API error through.
    if not is_past and (chosen - today).days > 15:
        return None, None, "that date is too far ahead for a live forecast (max ~16 days out)"
    base = "https://archive-api.open-meteo.com/v1/archive" if is_past else "https://api.open-meteo.com/v1/forecast"
    hourly_vars = "temperature_2m,precipitation" if is_past else "temperature_2m,precipitation_probability"
    url = (f"{base}?latitude={lat:.4f}&longitude={lon:.4f}&start_date={date_str}&end_date={date_str}"
           f"&hourly={hourly_vars}&timezone=Africa%2FNairobi")
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        data = r.json()
        times = data["hourly"]["time"]
        idx = min(range(len(times)), key=lambda i: abs(int(times[i][11:13]) - hour))
        temp = data["hourly"]["temperature_2m"][idx]
        if is_past:
            precip = data["hourly"]["precipitation"][idx]
            rain = precip is not None and precip > 0.1
        else:
            prob = data["hourly"]["precipitation_probability"][idx]
            rain = prob is not None and prob >= 50
        return temp, rain, ("historical reanalysis" if is_past else "forecast")
    except Exception as e:
        return None, None, f"error: {type(e).__name__}: {e}"


def predict(lat, lon, date_str, time_str, temp_c, rain, grids, cnn, bundle, typical_defaults):
    road_score_grid, lanes_grid = grids["road_score_grid"], grids["lanes_grid"]
    intersection_grid, maxspeed_grid = grids["intersection_grid"], grids["maxspeed_grid"]
    temp_grid, rain_grid = grids["temp_grid"], grids["rain_grid"]
    traffic_proxy_grid, has_osm_grid = grids["traffic_proxy_grid"], grids["has_osm_grid"]
    W1, b1, W2, b2, mu, sd = cnn["W1"], cnn["b1"], cnn["W2"], cnn["b2"], cnn["mu"], cnn["sd"]
    rf, scaler, feature_cols = bundle["model"], bundle["scaler"], bundle["feature_cols"]

    row, col = latlon_to_grid(lat, lon)
    cell = nearest_osm_cell(has_osm_grid, row, col)
    if cell is None:
        return {"error": "No road data within a few cells of this point — nothing to predict on here."}
    rr, cc = cell

    channels = np.stack([road_score_grid, lanes_grid, intersection_grid, maxspeed_grid, temp_grid, rain_grid], axis=0)
    PATCH, PAD = 7, 3
    padded = np.pad(channels, ((0, 0), (PAD, PAD), (PAD, PAD)), mode="constant")
    patch = np.transpose(padded[:, rr:rr + PATCH, cc:cc + PATCH], (1, 2, 0))[None, ...]
    patch_n = (patch - mu) / sd

    z1 = np.maximum(0, _conv2d_forward(patch_n, W1, b1))
    p1 = _maxpool2d_forward(z1)
    p_active = float(_sigmoid(p1.reshape(1, -1) @ W2 + b2).ravel()[0])

    result = {
        "row": rr, "col": cc, "p_active": p_active, "is_active": p_active >= 0.5,
        "road_class_score": float(road_score_grid[rr, cc]),
        "intersection_count": float(intersection_grid[rr, cc]),
        "mean_maxspeed": float(maxspeed_grid[rr, cc]),
    }
    if not result["is_active"]:
        return result

    d = dt.date.fromisoformat(date_str)
    t = dt.time(*map(int, time_str.split(":")))
    is_weekend = d.weekday() >= 5
    is_night = (t.hour < 6 or t.hour >= 19)

    feat = {
        "crash_count": 0, "n_reports_total": 0,
        "pct_night": 1 if is_night else 0, "pct_weekend": 1 if is_weekend else 0,
        "pct_rainy_crash": 1 if rain else 0, "mean_temp_at_crash": temp_c,
        "mean_lanes": float(lanes_grid[rr, cc]),
        "traffic_volume_proxy": float(traffic_proxy_grid[rr, cc]),
        "road_class_score": float(road_score_grid[rr, cc]),
        "intersection_count": float(intersection_grid[rr, cc]),
        "mean_maxspeed": float(maxspeed_grid[rr, cc]),
    }
    vec = np.array([[feat[c] for c in feature_cols]])
    vec_s = scaler.transform(vec)
    tier = int(rf.predict(vec_s)[0])
    probs = rf.predict_proba(vec_s)[0]

    result.update({
        "tier": tier, "classes": rf.classes_.tolist(), "probs": probs.tolist(),
        "is_night": is_night, "is_weekend": is_weekend, "temp_c": temp_c, "rain": rain,
        "feat": feat,
        "feature_importance": dict(zip(feature_cols, rf.feature_importances_.tolist())),
    })
    return result


def road_class_label(score):
    """road_class_score is the continuous ROAD_VOLUME_SCORE (0-1.5ish), not an ordinal
    0-5 bucket, so band it into a plain description instead of a lookup table."""
    if score >= 0.85:
        return "a major road (motorway/trunk/primary-class)"
    if score >= 0.5:
        return "a mid-sized road (secondary/tertiary)"
    if score > 0:
        return "a smaller local/residential road"
    return "no mapped road here"


FEATURE_LABELS = {
    "road_class_score": "Road size/class", "mean_lanes": "Number of lanes",
    "intersection_count": "Junctions nearby", "mean_maxspeed": "Speed limit",
    "traffic_volume_proxy": "Estimated traffic volume", "pct_night": "Time of day",
    "pct_weekend": "Day of week", "pct_rainy_crash": "Rain", "mean_temp_at_crash": "Temperature",
    "crash_count": "Recorded crash history here", "n_reports_total": "Recorded report history here",
}


def describe_feature_value(name, value):
    if name == "road_class_score":
        return road_class_label(value)
    if name == "mean_lanes":
        return f"{value:.1f} lanes on average"
    if name == "intersection_count":
        return f"{int(value)} junctions within this cell"
    if name == "mean_maxspeed":
        return f"posted limit of {value:.0f} km/h"
    if name == "traffic_volume_proxy":
        return f"traffic-volume score {value:.2f} (road class and lane count combined)"
    if name == "pct_night":
        return "night-time" if value else "daytime"
    if name == "pct_weekend":
        return "a weekend" if value else "a weekday"
    if name == "pct_rainy_crash":
        return "rain" if value else "dry conditions"
    if name == "mean_temp_at_crash":
        return f"{value:.1f}°C"
    if name in ("crash_count", "n_reports_total"):
        return "none on file for this exact spot (treated as a brand-new location)"
    return str(value)


# ---------------------------------------------------------------- UI
st.title("Check the risk before you go")
st.caption(
    "Click anywhere on the map, pick a place, or type coordinates — then choose a date, time and weather. "
    "This checks whether a spot has a history of accidents at all, and if so, estimates how severe accidents "
    "there tend to be, using real road, junction, speed-limit and weather data for that location."
)
with st.expander("What is this, and how accurate is it?"):
    st.write(
        "This tool estimates accident risk for a location in Nairobi using patterns learned from historical "
        "accident reports and OpenStreetMap road data. It gives a general sense of risk — useful for planning "
        "a route or understanding an area — not a guarantee of what will happen at any specific time. Always "
        "use your own judgement and follow the rules of the road."
    )

grids, cnn, bundle, typical_defaults, historical = load_artifacts()

if "lat" not in st.session_state:
    st.session_state.lat, st.session_state.lon = -1.2864, 36.8231  # Uhuru Hwy / Haile Selassie Rbt

col_map, col_controls = st.columns([1.5, 1])

with col_controls:
    st.subheader("Location")
    search_q = st.text_input("Search any place in Nairobi", placeholder="e.g. Kasarani, Jogoo Road, Two Rivers Mall...")
    search_hits = geocode_place(search_q) if search_q else []
    if search_hits and search_hits[0][0].startswith("__error__"):
        st.warning(f"Couldn't reach the place search ({search_hits[0][0].replace('__error__ ', '')}) — pick from the list below.")
    elif search_hits:
        options = ["(pick a result)"] + [h[0] for h in search_hits]
        picked = st.selectbox("Results", options)
        if picked != "(pick a result)":
            for label, lat_h, lon_h in search_hits:
                if label == picked:
                    st.session_state.lat, st.session_state.lon = lat_h, lon_h
                    break
    elif search_q:
        st.caption("No matches found inside Nairobi — try a different spelling, or pick from the list below.")

    place = st.selectbox("...or pick a well-known spot", ["(choose one)"] + sorted(NAIROBI_PLACES.keys()))
    if place != "(choose one)":
        st.session_state.lat, st.session_state.lon = NAIROBI_PLACES[place]

    c1, c2 = st.columns(2)
    lat_in = c1.number_input("Latitude", value=float(st.session_state.lat), format="%.5f")
    lon_in = c2.number_input("Longitude", value=float(st.session_state.lon), format="%.5f")
    st.session_state.lat, st.session_state.lon = lat_in, lon_in

    st.subheader("When")
    c3, c4 = st.columns(2)
    date_val = c3.date_input("Date", value=dt.date.today())
    time_val = c4.time_input("Time", value=dt.datetime.now().time().replace(second=0, microsecond=0))
    date_str, time_str = date_val.isoformat(), time_val.strftime("%H:%M")

    st.subheader("Weather")
    use_live = st.checkbox("Fetch live weather for this date/time", value=True)
    fetched_temp = fetched_rain = fetched_source = None
    if use_live:
        with st.spinner("Fetching weather..."):
            fetched_temp, fetched_rain, fetched_source = fetch_weather(
                st.session_state.lat, st.session_state.lon, date_str, time_val.hour
            )
        if fetched_temp is None:
            detail = f" ({fetched_source})" if fetched_source else ""
            st.warning(f"Couldn't reach the weather service{detail} — enter it manually below.")

    default_temp = fetched_temp if fetched_temp is not None else typical_defaults.get("mean_temp_at_crash", 19.5)
    c5, c6 = st.columns([2, 1])
    temp_c = c5.number_input("Temperature (°C)", value=round(float(default_temp), 1), step=0.5)
    rain = c6.checkbox("Rain", value=bool(fetched_rain) if fetched_rain is not None else False)
    if fetched_temp is not None and fetched_source:
        st.caption(f"Live {fetched_source}: {fetched_temp:.1f}°C, {'rain' if fetched_rain else 'dry'}")

    predict_clicked = st.button("Predict this location", type="primary", use_container_width=True)

with col_map:
    m = folium.Map(
        location=[st.session_state.lat, st.session_state.lon], zoom_start=12,
        tiles="OpenStreetMap", prefer_canvas=True,
    )

    # labeled place markers
    for name, (plat, plon) in NAIROBI_PLACES.items():
        folium.CircleMarker(
            location=[plat, plon], radius=3, color="#1d3557", fill=True, fill_opacity=0.8,
            tooltip=name,
        ).add_to(m)
        folium.map.Marker(
            [plat, plon],
            icon=folium.DivIcon(html=f'<div style="font-size:10px;color:#1d3557;transform:translate(6px,-4px);white-space:nowrap">{name}</div>'),
        ).add_to(m)

    # historical crash dots, colored by real risk tier -- one GeoJSON layer instead of
    # thousands of separate marker objects, which is what was making the map slow to
    # rebuild on every click.
    if historical:
        folium.GeoJson(
            historical,
            marker=folium.CircleMarker(radius=2, fill=True, fill_opacity=0.7, weight=0),
            style_function=lambda f: {
                "color": TIER_COLORS.get(f["properties"]["tier"], "#999"),
                "fillColor": TIER_COLORS.get(f["properties"]["tier"], "#999"),
            },
            tooltip=None,
            zoom_on_click=False,
        ).add_to(m)

    # current selection
    folium.Marker(
        location=[st.session_state.lat, st.session_state.lon],
        icon=folium.Icon(color="blue", icon="crosshairs", prefix="fa"),
        tooltip="Your selection",
    ).add_to(m)

    map_state = st_folium(m, width=None, height=560, returned_objects=["last_clicked"])
    if map_state and map_state.get("last_clicked"):
        clicked_lat = map_state["last_clicked"]["lat"]
        clicked_lon = map_state["last_clicked"]["lng"]
        if in_bounds(clicked_lat, clicked_lon):
            st.session_state.lat, st.session_state.lon = clicked_lat, clicked_lon
            st.rerun()

    legend_html = " &nbsp; ".join(
        f'<span style="color:{color}">&#9679;</span> {SEVERITY_LABELS[t]}' for t, color in TIER_COLORS.items()
    )
    st.markdown(f"<div style='font-size:12px;color:#5b6472'>{legend_html}</div>", unsafe_allow_html=True)

if predict_clicked:
    if not in_bounds(st.session_state.lat, st.session_state.lon):
        st.error("That location is outside the Nairobi area this model covers.")
    else:
        result = predict(
            st.session_state.lat, st.session_state.lon, date_str, time_str, temp_c, rain,
            grids, cnn, bundle, typical_defaults,
        )
        st.divider()
        if "error" in result:
            st.info(result["error"])
        else:
            st.metric("Chance this spot sees accidents", f"{result['p_active']*100:.1f}%")
            st.caption(
                f"This comes from a model that looked at the road layout, junction density, speed limit, "
                f"lane count and weather in roughly a 350m patch around this point ({road_class_label(result['road_class_score'])}, "
                f"{int(result['intersection_count'])} junctions nearby, {result['mean_maxspeed']:.0f} km/h limit) "
                f"and compared that pattern to areas with a known history of accidents elsewhere in Nairobi."
            )
            if not result["is_active"]:
                st.success("Generally low-incident area — not enough history here to estimate severity.")
            else:
                st.markdown(
                    f"<span style='background:{TIER_COLORS[result['tier']]};color:white;"
                    f"padding:4px 12px;border-radius:8px;font-weight:600'>"
                    f"{SEVERITY_LABELS[result['tier']]}</span>",
                    unsafe_allow_html=True,
                )
                st.write("")
                for cls, p in sorted(zip(result["classes"], result["probs"])):
                    st.write(f"{SEVERITY_LABELS[cls]}")
                    st.progress(p, text=f"{p*100:.0f}%")
                st.caption(
                    f"Weather: {result['temp_c']:.1f}°C, {'rain' if result['rain'] else 'dry'} · "
                    f"{'Night' if result['is_night'] else 'Day'}, "
                    f"{'Weekend' if result['is_weekend'] else 'Weekday'} · "
                    f"Road: {road_class_label(result['road_class_score'])}, "
                    f"{int(result['intersection_count'])} junctions nearby, "
                    f"{result['mean_maxspeed']:.0f} km/h limit"
                )
                st.caption(
                    "This estimate is based on the road, junctions, speed limit and weather at this spot — "
                    "not on an actual accident having happened here at this exact moment."
                )

                with st.expander("Why this result?"):
                    st.write(
                        "The severity model weighs these factors most heavily, overall, out of everything "
                        "it was trained on. Here's what each one looked like for this prediction:"
                    )
                    ranked = sorted(result["feature_importance"].items(), key=lambda kv: -kv[1])[:5]
                    for name, imp in ranked:
                        label = FEATURE_LABELS.get(name, name)
                        value_desc = describe_feature_value(name, result["feat"].get(name))
                        st.markdown(f"- **{label}** ({imp*100:.0f}% of the model's overall weight) — {value_desc}")
                    st.caption(
                        "These percentages are how much the model leans on each factor across every prediction "
                        "it makes, not a breakdown specific to this one spot — but they're the biggest levers "
                        "behind every result it gives, including this one."
                    )
