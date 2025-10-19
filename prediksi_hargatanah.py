# app_tanah.py

# 1. Impor semua pustaka yang dibutuhkan
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import numpy as np
import os

# 2. Fungsi untuk mendapatkan atau melatih model
# Fungsi ini akan mengecek apakah file model sudah ada ('model_tanah.pkl').
# Jika belum, ia akan melatih model baru dan menyimpannya.
# Jika sudah ada, ia akan langsung memuatnya.
@st.cache_resource # Simpan model di cache agar tidak di-load ulang terus
def get_or_train_model():
    model_filename = 'model_tanah.pkl'

    # Cek jika file model sudah ada
    if os.path.exists(model_filename):
        print("Memuat model harga tanah yang sudah ada...")
        model = joblib.load(model_filename)
    # Jika tidak ada, latih model baru
    else:
        print("Model tidak ditemukan. Melakukan training model baru...")
        
        # Menyiapkan Data Sampel Harga Tanah
        # Data ini menghubungkan luas (m²) dengan harga (Juta Rp)
        data_tanah = {
            'LuasTanah': [100, 120, 150, 180, 200, 250, 300, 320, 350, 400],
            'HargaTanah': [350, 400, 510, 600, 680, 800, 950, 1000, 1150, 1300] # Harga dalam Juta Rupiah
        }
        df = pd.DataFrame(data_tanah)

        # Memisahkan Fitur (X) dan Target (y)
        X = df[['LuasTanah']]
        y = df['HargaTanah']

        # Membuat dan Melatih Model Regresi Linier
        model = LinearRegression()
        model.fit(X, y)

        # Menyimpan Model yang Sudah Dilatih
        joblib.dump(model, model_filename)
        print(f"Model baru berhasil dilatih dan disimpan sebagai {model_filename}")

    return model

# 3. Bagian Utama Aplikasi Streamlit
def main():
    """Aplikasi Web Prediksi Harga Tanah"""

    st.set_page_config(page_title="Prediksi Harga Tanah")
    st.title("Prediksi Harga Tanah")

    html_templ = """
    <div style="background-color:#2E8B57; padding:10px; border-radius:10px">
    <h3 style="color:white">Prediksi Harga Jual Tanah Berdasarkan Luas</h3>
    </div>
    """
    st.markdown(html_templ, unsafe_allow_html=True)
    
    st.write("")
    st.write("Gunakan aplikasi ini untuk mendapatkan estimasi harga jual tanah berdasarkan luasnya di suatu area.")

    # Memanggil model (fungsi akan otomatis melatih jika perlu)
    regressor = get_or_train_model()

    # Widget input dari pengguna
    luas_tanah = st.number_input("Masukkan Luas Tanah (dalam meter persegi, m²):", min_value=50, value=150)

    if st.button("Prediksi Harga"):
        # Mengubah input menjadi format yang bisa dibaca model
        luas_tanah_reshaped = np.array(luas_tanah).reshape(-1, 1)
        
        # Melakukan prediksi
        predicted_price = regressor.predict(luas_tanah_reshaped)
        
        # Menampilkan hasil dengan format yang lebih baik
        # : ,.0f digunakan untuk memformat angka dengan pemisah ribuan tanpa desimal
        st.success(f"Untuk tanah seluas **{luas_tanah} m²**, estimasi harganya adalah:")
        st.header(f"**Rp {predicted_price[0]:,.0f} Juta**")

# Menjalankan fungsi utama
if __name__ == '__main__':
    main()