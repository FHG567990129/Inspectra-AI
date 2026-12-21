import base64

import requests
import streamlit as st


st.set_page_config(
    page_title="VisionGuard AI",
    page_icon="🔍",
    layout="wide"
)


API_URL = "http://127.0.0.1:8000"


st.markdown(
    """
    <style>
    .block-container { max-width: 1100px; padding-top: 3.5rem; }

    .hero {
        padding: 32px 36px;
        border-radius: 18px;
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        margin-bottom: 8px;
    }
    .hero-title { font-size: 38px; font-weight: 800; color: #ffffff; }
    .hero-subtitle { font-size: 17px; color: #cbd5e1; }

    .verdict {
        padding: 18px 22px;
        border-radius: 14px;
        border: 1px solid;
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 14px;
    }
    .verdict span { display: block; font-size: 14px; font-weight: 400; opacity: 0.85; }
    .verdict.ok { color: #16a34a; background: rgba(22,163,74,0.12); border-color: rgba(22,163,74,0.45); }
    .verdict.bad { color: #dc2626; background: rgba(220,38,38,0.12); border-color: rgba(220,38,38,0.45); }

    [data-testid="stBaseButton-primary"] {
        background: #2563eb;
        border-color: #2563eb;
        border-radius: 12px;
        padding: 0.7rem;
    }
    [data-testid="stBaseButton-primary"]:hover {
        background: #1d4ed8;
        border-color: #1d4ed8;
    }

    [data-testid="stMetric"] {
        padding: 14px 18px;
        border-radius: 14px;
        border: 1px solid rgba(148,163,184,0.3);
        background: rgba(148,163,184,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.markdown(
    '<div class="hero">'
    '<div class="hero-title">🔍 VisionGuard AI</div>'
    '<div class="hero-subtitle">AI-Powered Industrial Defect Detection</div>'
    '</div>',
    unsafe_allow_html=True
)


st.sidebar.title("⚙️ System Information")

with st.sidebar.container(border=True):
    st.markdown("**Model**  \nResNet18-based anomaly detection")
    st.markdown("**Dataset**  \nMVTec AD (Bottle)")
    st.markdown("**Stack**  \nFastAPI + Streamlit")

st.sidebar.caption("VisionGuard AI - Industrial Quality Inspection")


try:
    health_response = requests.get(f"{API_URL}/health", timeout=5)

    if health_response.status_code == 200:
        st.sidebar.success("Backend connected", icon="🟢")
    else:
        st.sidebar.warning("Backend health check failed", icon="🟡")

except requests.exceptions.RequestException:
    st.sidebar.error("Backend offline", icon="🔴")
    st.error(
        "FastAPI backend is not running. "
        "Start the backend before making predictions."
    )


st.subheader("Upload Product Image")

uploaded_file = st.file_uploader(
    "Choose a bottle image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG or PNG image (maximum 10 MB)."
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    if len(image_bytes) > 10 * 1024 * 1024:
        st.error("Image size must not exceed 10 MB.")

    else:

        with st.container(border=True):
            col1, col2 = st.columns([1, 1.4], vertical_alignment="center")

            with col1:
                st.image(image_bytes, width="stretch")

            with col2:
                st.markdown(f"#### {uploaded_file.name}")
                st.caption(
                    f"{len(image_bytes) / 1024:.2f} KB · {uploaded_file.type}"
                )
                st.write("Ready for inspection.")

        
        if st.button(
            "🔬 Analyze Image",
            type="primary",
            width="stretch"
        ):

            with st.spinner("Analyzing image..."):

                try:
                    files = {
                        "file": (
                            uploaded_file.name,
                            image_bytes,
                            uploaded_file.type
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/predict",
                        files=files,
                        timeout=120
                    )

                    if response.status_code == 200:

                        result = response.json()

                        st.subheader("Inspection Result")

                        prediction = result["prediction"]
                        anomaly_score = result["anomaly_score"]
                        threshold = result["threshold"]

                        if result["is_anomaly"]:
                            style, title, detail = (
                                "bad",
                                "❌ Defect detected",
                                "This image is classified as anomalous."
                            )
                        else:
                            style, title, detail = (
                                "ok",
                                "✅ No defect detected",
                                "This image is classified as normal."
                            )

                        st.markdown(
                            f'<div class="verdict {style}">{title}'
                            f'<span>{detail}</span></div>',
                            unsafe_allow_html=True
                        )

                        result_col1, result_col2, result_col3 = st.columns(3)

                        result_col1.metric("Prediction", prediction)
                        result_col2.metric("Anomaly Score", f"{anomaly_score:.4f}")
                        result_col3.metric("Threshold", f"{threshold:.4f}")

                        st.subheader("Anomaly Heatmap")

                        heatmap_bytes = base64.b64decode(
                            result["heatmap_base64"]
                        )

                        original_col, heatmap_col = st.columns(2)

                        original_col.image(
                            image_bytes,
                            caption="Original image",
                            width="stretch"
                        )
                        heatmap_col.image(
                            heatmap_bytes,
                            caption="Model-generated anomaly heatmap",
                            width="stretch"
                        )

                        st.caption(
                            "Highlighted regions indicate areas with "
                            "higher anomaly scores. This is an approximate "
                            "localization map, not a precise defect boundary."
                        )

                    else:

                        try:
                            error_detail = response.json().get(
                                "detail",
                                response.text
                            )
                        except ValueError:
                            error_detail = response.text

                        st.error(f"Prediction failed: {error_detail}")

                except requests.exceptions.Timeout:
                    st.error("The prediction request timed out. Try again.")

                except requests.exceptions.RequestException as error:
                    st.error(f"Could not connect to FastAPI: {error}")

                except (KeyError, TypeError, ValueError) as error:
                    st.error(f"Unexpected API response: {error}")


st.divider()

st.caption("VisionGuard AI | PyTorch + FastAPI + Streamlit")