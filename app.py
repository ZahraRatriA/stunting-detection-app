import streamlit as st
import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier

# 1. ME-LOAD MODEL DAN SCALER YANG SUDAH DIEKSPOR
try:
    with open('best_xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    st.error("⚠️ File 'best_xgb_model.pkl' atau 'scaler.pkl' tidak ditemukan di folder yang sama!")

# 2. TAMPILAN INTERFACE UTAMA APLIKASI
st.title("👶 Aplikasi Deteksi Dini Stunting Balita")
st.write("Masukkan data antropometri balita untuk memprediksi status gizi secara cepat.")

st.markdown("---")

# 3. FORM INPUT DATA BALITA
umur = st.number_input("Umur Balita (Bulan)", min_value=0, max_value=60, value=12, step=1)
jenis_kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
tinggi = st.number_input("Tinggi Badan (cm)", min_value=30.0, max_value=120.0, value=75.0, step=0.1)

# 4. MAPPING INPUT KATEGORIKAL KE ENCODER (Sesuai training)
# Laki-laki -> 1, Perempuan -> 0
jk_enc = 1 if jenis_kelamin == "Laki-laki" else 0

st.markdown("---")

# 5. TOMBOL PROSES PREDIKSI
if st.button("Prediksi Status Gizi", type="primary"):
    try:
        # Menyusun data input menjadi DataFrame dengan nama kolom yang persis seperti saat training
        input_data = pd.DataFrame([[umur, jk_enc, tinggi]], 
                                  columns=['Umur (bulan)', 'Jenis Kelamin Enc', 'Tinggi Badan (cm)'])
        
        # Normalisasi data input menggunakan scaler yang di-load
        input_scaled = scaler.transform(input_data)
        
        # Melakukan prediksi menggunakan model XGBoost
        prediksi_id = model.predict(input_scaled)[0]
        
        # Mapping target angka kembali ke label teks (sesuai urutan LabelEncoder Anda)
        status_mapping = {0: 'Normal', 1: 'Severely Stunted', 2: 'Stunted', 3: 'Tinggi'}
        hasil = status_mapping.get(prediksi_id, "Tidak Diketahui")
        
        # 6. MENAMPILKAN HASIL DIAGNOSIS DENGAN WARNA ALERT
        st.subheader("Hasil Analisis Sistem:")
        if "stunted" in hasil.lower():
            st.error(f"Hasil Diagnosis: **{hasil.upper()}**\n\n*Rekomendasi: Balita terindikasi mengalami masalah pertumbuhan kronis. Segera konsultasikan ke fasilitas kesehatan atau Posyandu untuk penanganan gizi lebih lanjut.*")
        elif hasil.lower() == "normal":
            st.success(f"Hasil Diagnosis: **{hasil.upper()}**\n\n*Rekomendasi: Pertumbuhan fisik anak terpantau baik dan sesuai dengan usianya. Pertahankan pola makan bergizi dan pola asuh sehat.*")
        else:
            st.info(f"Hasil Diagnosis: **{hasil.upper()}**")
            
    except NameError:
        st.error("Proses gagal karena file model/scaler belum siap atau rusak.")