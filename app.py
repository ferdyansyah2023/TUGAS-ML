import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Churn Telco", page_icon="📡", layout="wide")

LAYANAN = {"OnlineSecurity": "Keamanan online", "OnlineBackup": "Backup online",
           "DeviceProtection": "Proteksi perangkat", "TechSupport": "Dukungan teknis",
           "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming film"}
YA = {"Yes": "Ya", "No": "Tidak"}


@st.cache_resource
def muat():
    with open("model_meta.json") as f:
        meta = json.load(f)
    return joblib.load("model_churn.pkl"), meta


def tambah_fitur(d):  # harus sama dengan notebook
    d = d.copy()
    d["AvgCharges"] = d["TotalCharges"] / d["tenure"].clip(lower=1)
    d["JumlahLayanan"] = (d[list(LAYANAN)] == "Yes").sum(axis=1)
    return d


model, meta = muat()
st.title("📡 Prediksi Churn Pelanggan Telco")
st.caption(f"Model: {meta['model']} | F1 data uji: {meta['metrik']['f1']} | Recall: {meta['metrik']['recall']}")

a, b, c = st.columns(3)
with a:
    st.subheader("Profil")
    gender = st.selectbox("Jenis kelamin", ["Female", "Male"])
    senior = st.selectbox("Lansia", ["Tidak", "Ya"])
    partner = st.selectbox("Punya pasangan", list(YA), format_func=YA.get)
    dependents = st.selectbox("Punya tanggungan", list(YA), format_func=YA.get)
    tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 12)
with b:
    st.subheader("Layanan")
    phone = st.selectbox("Layanan telepon", list(YA), format_func=YA.get)
    multiple = st.selectbox("Banyak saluran", ["No", "Yes"]) if phone == "Yes" else "No phone service"
    internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"])
    tambahan = {}
    for kolom, label in LAYANAN.items():
        if internet == "No":
            tambahan[kolom] = "No internet service"
        else:
            tambahan[kolom] = "Yes" if st.checkbox(label) else "No"
with c:
    st.subheader("Kontrak & tagihan")
    contract = st.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Tagihan tanpa kertas", list(YA), format_func=YA.get)
    payment = st.selectbox("Metode pembayaran", ["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Tagihan bulanan (USD)", 18.0, 120.0, 70.0)
    otomatis = st.checkbox("Hitung total tagihan otomatis", value=True)
    total = monthly * tenure if otomatis else st.number_input("Total tagihan (USD)", 0.0, 10000.0, 840.0)

if st.button("Prediksi", type="primary", use_container_width=True):
    data = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": int(senior == "Ya"), "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
        "InternetService": internet, **tambahan, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total}])
    skor = float(model.predict_proba(tambah_fitur(data))[0, 1])
    st.metric("Skor risiko churn", f"{skor:.1%}")
    st.progress(skor)
    if skor >= 0.5:
        st.error("Berisiko CHURN. Saran: tawarkan kontrak tahunan, diskon, atau dukungan teknis.")
    else:
        st.success("Cenderung BERTAHAN.")
    st.caption("Model dilatih dengan SMOTE, jadi skor ini bukan probabilitas yang terkalibrasi.")
