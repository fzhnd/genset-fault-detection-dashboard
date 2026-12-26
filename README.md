# Deteksi Kerusakan Genset dari Getaran

## Masalah
Gangguan pada genset yang terlambat diketahui dapat membuat listrik cadangan gagal saat dibutuhkan.

## Tujuan
Mengenali 6 kondisi dari sinyal getaran: NORMAL, AIR_FILTER, CARBURATOR, IGN_COIL, OIL, SPARK_PLUG.

## Data
4.320 rekaman (720 per kondisi), 800 Hz, 5 detik (4.000 titik).

## Cara
1. FFT mengubah sinyal menjadi 2.001 nilai magnitudo frekuensi.
2. Data dibagi 75% latih dan 25% uji (1.080), stratified, `random_state=42`.
3. StandardScaler dan SVM (RBF, C=10), hanya belajar dari data latih.

## Hasil
| Evaluasi | Metode awal (PCA 50 + SVM) | Model baru (SVM) |
|---|---|---|
| Split acak, 1.080 data uji | 92,59% | 92,87% |
| Uji 25% rekaman terakhir tiap kelas | 46,39% | 45,56% |

## Analisis
### Per kondisi (benar dari 180 data uji)
| Kondisi | Metode awal | Model baru |
|---|---|---|
| OIL | 174 | 174 |
| AIR_FILTER | 168 | 172 |
| IGN_COIL | 173 | 171 |
| NORMAL | 172 | 169 |
| SPARK_PLUG | 159 | 159 |
| CARBURATOR | 154 | 158 |

- CARBURATOR sering tertukar dengan NORMAL (12) dan IGN_COIL (8).
- SPARK_PLUG sering tertukar dengan OIL (12) dan AIR_FILTER (8).
- Model baru: 16 gangguan terbaca NORMAL (metode awal 19) dan 11 rekaman NORMAL terbaca
  bermasalah (metode awal 8).

### Alasan memilih model
Validasi silang 5-fold pada data latih:

| Model | Akurasi |
|---|---|
| SVM, spektrum penuh (C=10) | 93,3% |
| SVM, spektrum dinormalisasi | 93,3% |
| SVM, akar spektrum | 92,5% |
| PCA 50 + SVM (metode awal) | 92,5% |
| Logistic Regression | 88,9% |
| PCA 100 + XGBoost | 86,3% |
| Random Forest | 75,0% |

SVM pada spektrum penuh dipilih karena termasuk yang tertinggi dan paling ringkas langkahnya.

### Catatan
Data dibagi menjadi 4 blok berurutan per kelas, lalu tiap blok bergantian menjadi data uji:

| Blok diuji | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Model baru | 44,8% | 96,3% | 96,7% | 45,6% |

Bagian awal dan akhir data terlihat berbeda dari bagian tengah. Penyebabnya belum diketahui
(mungkin perbedaan sesi, putaran mesin, atau beban). Akurasi 93% hanya berlaku jika rekaman
yang mirip sudah ada di data latih. **Model belum layak dipakai di lapangan.**

Langkah selanjutnya: menanyakan kondisi pengambilan data tiap blok, mengumpulkan rekaman dari berbagai
kondisi, lalu menguji per sesi.

## Menjalankan
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Data dibaca langsung dari `data.zip`. Untuk evaluasi di terminal: `python train.py`.
