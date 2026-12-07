from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model (2).pkl"
SCALER_PATH = APP_DIR / "scaler (3).pkl"

CATEGORICAL_OPTIONS = {
    "brand": ["Acer", "Apple", "ASUS", "Dell", "Gigabyte", "HP", "Lenovo", "MSI", "Razer", "Samsung"],
    "os": ["ChromeOS", "Linux", "Windows", "macOS"],
    "form_factor": ["2-in-1", "Gaming", "Mainstream", "Ultrabook", "Workstation"],
    "cpu_brand": ["AMD", "Apple", "Intel"],
    "gpu_brand": ["AMD", "Apple", "Intel", "NVIDIA"],
    "storage_type": ["HDD", "Hybrid", "NVMe", "SSD"],
    "display_type": ["IPS", "LED", "Mini-LED", "OLED", "QLED", "VA"],
}

CPU_TIER_OPTIONS = {
    "Intel": [
        ("Core i3", 3),
        ("Core i5", 5),
        ("Core i7", 7),
        ("Core i9", 9),
        ("Core Ultra 5", 6),
        ("Core Ultra 7", 8),
        ("Core Ultra 9", 10),
    ],
    "AMD": [
        ("Ryzen 3", 3),
        ("Ryzen 5", 5),
        ("Ryzen 7", 7),
        ("Ryzen 9", 9),
        ("Ryzen AI 5", 6),
        ("Ryzen AI 7", 8),
        ("Ryzen AI 9", 10),
        ("Ryzen Threadripper", 11),
    ],
    "Apple": [
        ("M1", 3),
        ("M1 Pro", 5),
        ("M1 Max", 7),
        ("M1 Ultra", 9),
        ("M2", 4),
        ("M2 Pro", 6),
        ("M2 Max", 8),
        ("M2 Ultra", 10),
        ("M3", 5),
        ("M3 Pro", 7),
        ("M3 Max", 9),
        ("M4", 6),
        ("M4 Pro", 8),
        ("M4 Max", 10),
    ],
}

GPU_OPTIONS = {
    "NVIDIA": [
        ("GeForce MX550", 2),
        ("GeForce GTX 1650", 3),
        ("GeForce RTX 2050", 3),
        ("GeForce RTX 3050", 4),
        ("GeForce RTX 3050 Ti", 4),
        ("GeForce RTX 4050", 5),
        ("GeForce RTX 3060", 6),
        ("GeForce RTX 4060", 6),
        ("GeForce RTX 3070 Ti", 7),
        ("GeForce RTX 4070", 7),
        ("GeForce RTX 5060", 7),
        ("GeForce RTX 5070", 8),
        ("GeForce RTX 3080 Ti", 8),
        ("GeForce RTX 4080", 9),
        ("GeForce RTX 5080", 9),
        ("GeForce RTX 4090", 10),
        ("GeForce RTX 5090", 10),
    ],
    "AMD": [
        ("Radeon 680M integrated", 2),
        ("Radeon 780M integrated", 3),
        ("Radeon 890M integrated", 4),
        ("Radeon RX 6500M", 3),
        ("Radeon RX 6550M", 4),
        ("Radeon RX 6600M", 5),
        ("Radeon RX 7600S", 5),
        ("Radeon RX 7600M XT", 6),
        ("Radeon RX 6700M", 6),
        ("Radeon RX 7700S", 7),
        ("Radeon RX 6800M", 7),
        ("Radeon RX 7800M", 8),
        ("Radeon RX 7900M", 9),
        
    ],
    "Intel": [
        ("Intel UHD Graphics", 1),
        ("Intel Iris Xe Graphics", 2),
        ("Intel Arc Graphics (integrated)", 3),
        ("Intel Arc A350M", 3),
        ("Intel Arc A370M", 4),
        ("Intel Arc A530M", 4),
        ("Intel Arc A550M", 5),
        ("Intel Arc A730M", 6),
        ("Intel Arc A770M", 7),
        ("Intel Arc B570", 6),
        ("Intel Arc B580", 7),
       
    ],
    "Apple": [
        ("Apple M1 GPU", 4),
        ("Apple M1 Pro GPU", 6),
        ("Apple M1 Max GPU", 8),
        ("Apple M1 Ultra GPU", 9),
        ("Apple M2 GPU", 4),
        ("Apple M2 Pro GPU", 6),
        ("Apple M2 Max GPU", 8),
        ("Apple M2 Ultra GPU", 9),
        ("Apple M3 GPU", 5),
        ("Apple M3 Pro GPU", 7),
        ("Apple M3 Max GPU", 9),
        ("Apple M4 GPU", 6),
        ("Apple M4 Pro GPU", 8),
        ("Apple M4 Max GPU", 10),
        
    ],
}

NUMERIC_INPUTS = [
    ("release_year", "Release year", 2024, 1),
    ("cpu_cores", "CPU cores", 8, 1),
    ("cpu_base_ghz", "CPU base clock (GHz)", 3.2, 0.1),
    ("battery_wh", "Battery capacity (Wh)", 60.0, 0.1),
    ("weight_kg", "Weight (kg)", 1.8, 0.1),
    ("price", "Price", 1500, 1),
]
NUMERIC_FEATURES = [
    "release_year",
    "cpu_tier",
    "cpu_cores",
    "cpu_base_ghz",
    "gpu_tier",
    "ram_gb",
    "storage_gb",
    "refresh_hz",
    "battery_wh",
    "weight_kg",
    "price",
]
CATEGORICAL_FEATURES = list(CATEGORICAL_OPTIONS)
RAM_OPTIONS = [4, 8, 12, 16, 24, 32, 48, 64, 128]
STORAGE_OPTIONS_GB = {"512 GB": 512, "1 TB": 1024, "2 TB": 2048, "4 TB": 4096}
REFRESH_RATE_OPTIONS = [60, 75, 90, 120, 144, 165, 240]
MODEL_FEATURES = NUMERIC_FEATURES + [
    "brand_Acer",
    "brand_Apple",
    "brand_Dell",
    "brand_Gigabyte",
    "brand_HP",
    "brand_Lenovo",
    "brand_MSI",
    "brand_Razer",
    "brand_Samsung",
    "os_Linux",
    "os_Windows",
    "os_macOS",
    "form_factor_Gaming",
    "form_factor_Mainstream",
    "form_factor_Ultrabook",
    "form_factor_Workstation",
    "cpu_brand_Apple",
    "cpu_brand_Intel",
    "gpu_brand_Apple",
    "gpu_brand_Intel",
    "gpu_brand_NVIDIA",
    "storage_type_Hybrid",
    "storage_type_NVMe",
    "storage_type_SSD",
    "display_type_LED",
    "display_type_Mini-LED",
    "display_type_OLED",
    "display_type_QLED",
    "display_type_VA",
]


st.set_page_config(page_title="Smart Laptop Buying Assistant💻", page_icon="💻", layout="wide")
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 8% 0%, rgba(99, 102, 241, 0.10), transparent 34rem),
            radial-gradient(ellipse at 92% 8%, rgba(45, 212, 191, 0.08), transparent 30rem),
            #f7f9fc;
        color: #172033;
    }
    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.82);
        border-bottom: 1px solid #edf0f5;
        backdrop-filter: blur(12px);
    }
    [data-testid="stAppViewContainer"] {
        background: transparent;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.4rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(99, 102, 241, 0.16);
        border-radius: 24px;
        background: linear-gradient(120deg, #ffffff 0%, #f7f6ff 58%, #eefafa 100%);
        box-shadow: 0 16px 38px rgba(79, 70, 229, 0.10);
        color: #172033;
    }
    .hero-inner {
        position: relative;
        z-index: 1;
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(260px, 0.75fr);
        align-items: center;
        gap: 2rem;
    }
    .hero-title-left {
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .hero-details {
        padding: 1.25rem 1.35rem;
        border: 1px solid rgba(99, 102, 241, 0.14);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.62);
        text-align: left;
    }
    .hero::after {
        position: absolute;
        top: -90px;
        right: -40px;
        width: 270px;
        height: 270px;
        border: 1px solid rgba(99, 102, 241, 0.10);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(99, 102, 241, 0.035), 0 0 0 58px rgba(45, 212, 191, 0.025);
        content: "";
    }
    .hero-kicker {
        margin: 0 0 0.55rem;
        color: #6366f1;
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        color: #172033;
        font-size: clamp(2rem, 4vw, 3.25rem);
        font-weight: 800;
        letter-spacing: -0.045em;
        line-height: 1.08;
    }
    .hero-copy {
        max-width: 660px;
        margin: 0.8rem 0 1.2rem;
        color: #626b7e;
        font-size: 1.04rem;
        line-height: 1.6;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.38rem 0.72rem;
        border: 1px solid #e1e4f0;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.78);
        color: #4f5668;
        font-size: 0.8rem;
        font-weight: 650;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #e8ebf2;
        border-radius: 18px;
        background: #ffffff;
        box-shadow: 0 10px 30px rgba(40, 48, 73, 0.07);
    }
    h2, h3 {
        color: #172033;
        letter-spacing: -0.025em;
    }
    p, [data-testid="stCaptionContainer"] {
        color: #71798a;
    }
    [data-testid="stWidgetLabel"] p {
        color: #4b5364;
        font-weight: 600;
    }
    [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input {
        border-color: #dfe3ed;
        background-color: #ffffff;
        color: #252d3d;
    }
    [data-baseweb="popover"] [role="listbox"] {
        background: #ffffff;
    }
    [data-baseweb="popover"] [role="option"] {
        color: #252d3d;
    }
    [data-baseweb="popover"] [role="option"]:hover {
        background: #f1f3f9;
    }
    [data-testid="stMetricLabel"] p {
        color: #71798a;
    }
    [data-testid="stMetricValue"] {
        color: #3437a8;
    }
    [data-testid="stBaseButton-primary"] {
        min-height: 3.1rem;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(100deg, #2563eb, #38bdf8);
        box-shadow: 0 8px 18px rgba(37, 99, 235, 0.22);
        color: #ffffff;
        font-weight: 700;
    }
    [data-testid="stBaseButton-primary"]:hover {
        border: 0;
        background: linear-gradient(100deg, #1d4ed8, #0ea5e9);
        box-shadow: 0 10px 22px rgba(37, 99, 235, 0.30);
        color: #ffffff;
    }
    .result-label {
        margin: 0;
        color: #6366f1;
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .prediction-card {
        padding: 1.25rem 1.35rem;
        border: 1px solid #e8ebf3;
        border-radius: 16px;
        background: linear-gradient(135deg, #ffffff 0%, #f7f8ff 100%);
        box-shadow: 0 12px 28px rgba(79, 70, 229, 0.08);
    }
    .prediction-card.error-card {
        border-color: #f2c7c7;
        background: linear-gradient(135deg, #ffffff 0%, #fff7f7 100%);
        box-shadow: 0 12px 28px rgba(220, 38, 38, 0.08);
    }
    .prediction-card.error-card .result-label {
        color: #dc2626;
    }
    [data-testid="stProgress"] > div > div > div > div {
        background: linear-gradient(90deg, #6366f1, #14b8a6);
    }
    @media (max-width: 640px) {
        .block-container { padding: 1rem 1rem 3rem; }
        .hero { padding: 1.6rem 1.35rem; border-radius: 18px; }
        .hero-inner {
            grid-template-columns: 1fr;
            gap: 0.75rem;
        }
        .hero-details {
            padding-left: 0;
            border-left: 0;
        }
    }
    </style>
    <section class="hero">
        <div class="hero-inner">
            <div class="hero-title-left">
                <p class="hero-kicker">Your next laptop, made simple</p>
                <h1>LaptopIQ<br>Performance Prediction System <span aria-hidden="true">💻</span></h1>
            </div>
            <div class="hero-details">
                <p class="hero-copy" style="margin-top:0; margin-bottom:0.8rem;">
                    <strong style="color:#172033;">Choose your laptop components</strong><br>
                    Build a profile and get an instant performance estimate.
                </p>
                <span class="hero-pill">⚡ AI-powered estimate</span>
                <span class="hero-pill">🎯 Personalized to your specs</span>
            </div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.caption("Choose the components below. The estimate is generated by the saved model; the bundled CSV is not used.")

if not MODEL_PATH.is_file():
    st.error(f"Model file not found: {MODEL_PATH.name}")
    st.stop()
if not SCALER_PATH.is_file():
    st.error(f"Scaler file not found: {SCALER_PATH.name}")
    st.stop()


@st.cache_resource
def load_artifact(model_path: str):
    return joblib.load(model_path)


model = load_artifact(str(MODEL_PATH))
scaler = load_artifact(str(SCALER_PATH))
if len(MODEL_FEATURES) != 40:
    st.error("The app's configured input features do not match the saved model.")
    st.stop()
if (
    getattr(model, "n_features_in_", None) != len(MODEL_FEATURES)
    or getattr(scaler, "n_features_in_", None) != len(MODEL_FEATURES)
):
    st.error(
        "The saved model and scaler must both accept "
        f"{len(MODEL_FEATURES)} input features."
    )
    st.stop()

with st.container(border=True):
    st.subheader("🎨 Choose your laptop")
    st.caption("Start with the brand, operating system, and hardware types.")
    category_columns = st.columns(2)
    categorical_values = {}
    for index, (feature, options) in enumerate(CATEGORICAL_OPTIONS.items()):
        with category_columns[index % len(category_columns)]:
            categorical_values[feature] = st.selectbox(
                feature.replace("_", " ").title(),
                options,
                key=feature,
            )

with st.container(border=True):
    st.subheader("⚙️ Tune the specifications")
    st.caption("CPU and graphics card choices map to approximate tiers used by the trained model.")
    cpu_options = CPU_TIER_OPTIONS[categorical_values["cpu_brand"]]
    default_cpu_index = next(
        (index for index, (_, tier) in enumerate(cpu_options) if tier == 7),
        0,
    )
    gpu_options = GPU_OPTIONS[categorical_values["gpu_brand"]]
    default_gpu_index = next(
        (index for index, (_, tier) in enumerate(gpu_options) if tier == 6),
        0,
    )
    specification_columns = st.columns(4)
    with specification_columns[0]:
        cpu_choice = st.selectbox(
            "CPU model / tier",
            [label for label, _ in cpu_options],
            index=default_cpu_index,
            key=f"cpu_tier_choice_{categorical_values['cpu_brand'].lower()}",
        )
        refresh_hz = st.selectbox(
            "Refresh rate",
            REFRESH_RATE_OPTIONS,
            index=3,
            format_func=lambda value: f"{value} Hz",
        )
    with specification_columns[1]:
        gpu_choice = st.selectbox(
            "Graphics card",
            [label for label, _ in gpu_options],
            index=default_gpu_index,
            key=f"gpu_tier_choice_{categorical_values['gpu_brand'].lower()}",
            help="The selected graphics card is mapped to an approximate GPU tier for the model.",
        )
    with specification_columns[2]:
        ram_gb = st.selectbox("RAM", RAM_OPTIONS, index=3, format_func=lambda value: f"{value} GB")
    with specification_columns[3]:
        storage_label = st.selectbox("Storage", list(STORAGE_OPTIONS_GB))

    numeric_values = {
        "cpu_tier": dict(cpu_options)[cpu_choice],
        "gpu_tier": dict(gpu_options)[gpu_choice],
        "ram_gb": ram_gb,
        "storage_gb": STORAGE_OPTIONS_GB[storage_label],
        "refresh_hz": refresh_hz,
    }
    numeric_columns = st.columns(3)
    for index, (feature, label, default, step) in enumerate(NUMERIC_INPUTS):
        with numeric_columns[index % len(numeric_columns)]:
            numeric_values[feature] = st.number_input(
                label,
                value=default,
                step=step,
                key=feature,
            )

submitted = st.button("✨  Predict my laptop performance", type="primary", use_container_width=True)


if submitted:
    raw_input = pd.DataFrame([{**numeric_values, **categorical_values}])

    # Encode categorical columns
    encoded_categories = pd.get_dummies(
        raw_input[CATEGORICAL_FEATURES],
        dtype=int
    )

    model_input = pd.concat(
        [raw_input[NUMERIC_FEATURES], encoded_categories],
        axis=1
    )

    # Match the exact training feature order
    model_input = model_input.reindex(
        columns=MODEL_FEATURES,
        fill_value=0
    )

    # Scale input
    scaled_input = scaler.transform(model_input.to_numpy())

    # Get raw model prediction
    prediction = float(model.predict(scaled_input)[0])

    if not isfinite(prediction):
        st.error("Invalid prediction. Please check your model.")
    else:

        # IMPORTANT:
        # Use True ONLY if your training target was between 0 and 1.
        TARGET_IS_DECIMAL = False

        if TARGET_IS_DECIMAL:
            prediction = prediction * 100

        # Check prediction range
        if prediction < 0 or prediction > 100:
            st.warning(
                "The model predicted a value outside the "
                "0–100 range. Check your training target scale."
            )

        # Display prediction without silently forcing it to 0
        if prediction < 0:
            st.markdown(
                f"""
                <div class="prediction-card error-card">
                    <p class="result-label">MODEL CHECK REQUIRED</p>
                    <h2 style="margin: 0.45rem 0 0.35rem; color:#b91c1c;">
                        ⚠️ Invalid prediction
                    </h2>
                    <p style="margin:0; color:#6b7280;">
                        Predicted value is <strong>{prediction:.2f}%</strong>.
                        Please review the model or training target scale.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:
            bounded_prediction = min(100.0, prediction)

            # Performance classification
            if bounded_prediction < 40:
                performance_class = "Low Performance"
            elif bounded_prediction <= 60:
                performance_class = "Medium Performance"
            elif bounded_prediction <= 80:
                performance_class = "High Performance"
            else:
                performance_class = "Ultra High Performance"

            # Display a polished performance snapshot
            st.markdown(
                f"""
                <div class="prediction-card">
                    <p class="result-label">YOUR PERFORMANCE SNAPSHOT</p>
                    <div style="display:flex; align-items:flex-end;
                                justify-content:space-between; gap:1rem;
                                margin-top:0.55rem;">
                        <div>
                            <p style="margin:0 0 0.25rem; color:#626b7e;
                                      font-size:0.9rem;">{performance_class}</p>
                            <h2 style="margin:0; color:#3437a8;">
                                🚀 {bounded_prediction:.2f}% 
                            </h2>
                        </div>
                        <span style="padding:0.42rem 0.72rem;
                                     border:1px solid #dddffc;
                                     border-radius:999px;
                                     background:#f1f2ff;
                                     color:#5759b4;
                                     font-size:0.78rem; font-weight:700;">
                            AI Estimate
                        </span>
                    </div>
                    <div style="height:10px; margin:1.15rem 0 0.8rem;
                                overflow:hidden; border-radius:999px;
                                background:#e9ecf5;">
                        <div style="width:{bounded_prediction:.1f}%; height:100%;
                                    border-radius:999px;
                                    background:linear-gradient(90deg,#6366f1,#14b8a6);
                                    box-shadow:0 4px 12px rgba(99,102,241,0.18);">
                        </div>
                    </div>
                    <p style="margin:0; color:#71798a; font-size:0.82rem;">
                        Estimated from the selected laptop specifications.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
