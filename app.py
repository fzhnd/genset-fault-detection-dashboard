"""Dashboard: python -m streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from features import FREQ, FS, N_SAMPLES, load_data, spectrum
from train import evaluate

st.set_page_config(page_title="Deteksi Kerusakan Genset", layout="wide")


@st.cache_resource(show_spinner="Membaca data dan melatih model, sekitar 1 menit...")
def build():
    X, y = load_data()
    return X, y, evaluate(X, y)


X, y, r = build()
classes = r["classes"]
st.title("Deteksi kerusakan genset dari getaran")
detect, data_tab, model_tab = st.tabs(["Deteksi", "Analisis data", "Performa model"])

with detect:
    source = st.radio("Sumber sinyal", ["Data uji", "Unggah file .csv"], horizontal=True)
    signal, actual = None, None
    if source == "Data uji":
        cond = st.selectbox("Label rekaman", classes)
        idx = st.selectbox("Rekaman", sorted(i for i in r["test_idx"] if y[i] == cond),
                           format_func=lambda i: f"Baris {i + 1}")
        signal, actual = X[idx], cond
    else:
        file = st.file_uploader(f"Satu rekaman: {N_SAMPLES} angka (800 Hz, 5 detik)", type="csv")
        if file:
            try:
                signal = np.loadtxt(file, delimiter=",").ravel()
                if len(signal) != N_SAMPLES or not np.isfinite(signal).all():
                    raise ValueError
            except ValueError:
                signal = None
                st.error(f"File harus berisi tepat {N_SAMPLES} angka.")
    if signal is not None:
        mag = spectrum(signal)
        label = r["model"].predict(mag[None])[0]
        hasil = ("genset **normal**" if label == "NORMAL"
                 else f"ada indikasi masalah **{label}**")
        text = f"Kesimpulan: menurut model, {hasil}."
        if actual is None:
            text += " File unggahan tidak punya label, jadi perlu dicek langsung."
        elif actual == label:
            text += f" Prediksi **sesuai** dengan label data ({actual})."
        else:
            text += f" Prediksi **tidak sesuai** dengan label data ({actual}), artinya model keliru."
        ok = label == "NORMAL" and actual in (None, "NORMAL")
        (st.success if ok else st.warning)(text)
        st.plotly_chart(px.line(x=np.arange(N_SAMPLES) / FS, y=signal, title="Sinyal getaran",
                                labels={"x": "Waktu (s)", "y": "Amplitudo"}))
        st.plotly_chart(px.line(x=FREQ[1:], y=mag[1:], title="Spektrum FFT (tanpa komponen DC)",
                                labels={"x": "Frekuensi (Hz)", "y": "Magnitudo"}))

with data_tab:
    count = pd.Series(y).value_counts().sort_index()
    st.plotly_chart(px.bar(x=count.index, y=count.values, title="Jumlah rekaman per kondisi",
                           labels={"x": "Kondisi", "y": "Jumlah"}))
    rms = np.sqrt(((X - X.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
    st.plotly_chart(px.box(x=y, y=rms, color=y, title="Kekuatan getaran (RMS)",
                           labels={"x": "Kondisi", "y": "RMS", "color": "Kondisi"}))
    pick = st.multiselect("Bandingkan spektrum rata-rata", classes, ["NORMAL", "CARBURATOR"])
    if pick:
        wide = pd.DataFrame({c: spectrum(X[y == c]).mean(axis=0) for c in pick},
                            index=pd.Index(FREQ, name="Frekuensi (Hz)")).iloc[1:]
        st.plotly_chart(px.line(wide, labels={"value": "Magnitudo", "variable": "Kondisi"}))

with model_tab:
    a, b = st.columns(2)
    a.metric("Metode awal: PCA 50 dan SVM", f"{r['baseline_accuracy']:.2%}")
    b.metric("Model dipakai: SVM spektrum penuh", f"{r['accuracy']:.2%}")
    cm = r["confusion"]
    st.info(f"Kesimpulan: model menebak benar {np.trace(cm)} dari {cm.sum()} rekaman uji. "
            "Hasil deteksi tetap perlu dikonfirmasi lebih lanjut.")
    st.warning(f"Jika 25% rekaman terakhir tiap kelas dipisah sebagai data uji, akurasi hanya "
               f"{r['block_accuracy']:.1%}. Model belum andal untuk rekaman di luar pola data latih.")
    for title, m in (("Metode awal", r["baseline_confusion"]), ("Model dipakai", cm)):
        st.plotly_chart(px.imshow(m, x=classes, y=classes, text_auto=True, title=title,
                                  color_continuous_scale="Blues",
                                  labels={"x": "Prediksi", "y": "Aktual"}))
