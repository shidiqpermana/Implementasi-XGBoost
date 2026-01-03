import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import xgboost as xgb

# Konfigurasi halaman
st.set_page_config(
    page_title="XGBoost: Telco Customer Churn",
    page_icon="📊",
    layout="wide"
)

# ============================================
# 1. SIDEBAR & SETUP
# ============================================
st.sidebar.title("Implementasi XGBoost: Telco Customer Churn")

# Load dataset dengan caching untuk performa lebih baik
@st.cache_data
def load_data():
    """
    Memuat dataset Telco Customer Churn dengan caching.
    Membersihkan kolom TotalCharges dan menghapus customerID.
    """
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    
    # Bersihkan kolom TotalCharges: ubah empty strings menjadi NaN, lalu konversi ke numerik
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Hapus baris dengan TotalCharges yang masih NaN (jika ada)
    df = df.dropna(subset=['TotalCharges'])
    
    # Hapus kolom customerID karena tidak diperlukan untuk modeling
    df = df.drop('customerID', axis=1)
    
    return df

# Muat data
df = load_data()

# Tampilkan informasi dataset di sidebar
st.sidebar.markdown("### Dataset Info")
st.sidebar.write(f"Jumlah baris: {len(df)}")
st.sidebar.write(f"Jumlah kolom: {len(df.columns)}")

# ============================================
# 2. EDA (EXPLORATORY DATA ANALYSIS)
# ============================================
st.title("📊 Dashboard Analisis Telco Customer Churn")
st.markdown("---")

# 2.1. Visualisasi Proporsi Target Churn
st.header("2.1. Distribusi Target (Churn)")

col1, col2 = st.columns(2)

with col1:
    # Hitung proporsi Churn
    churn_counts = df['Churn'].value_counts()
    churn_proportion = df['Churn'].value_counts(normalize=True)
    
    # Buat pie chart
    fig_pie, ax_pie = plt.subplots(figsize=(8, 6))
    ax_pie.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.2f%%', 
               colors=['#ff9999', '#66b3ff'], startangle=90)
    ax_pie.set_title('Proporsi Churn', fontsize=14, fontweight='bold')
    st.pyplot(fig_pie)

with col2:
    # Buat bar chart
    fig_bar, ax_bar = plt.subplots(figsize=(8, 6))
    bars = ax_bar.bar(churn_counts.index, churn_counts.values, color=['#66b3ff', '#ff9999'])
    ax_bar.set_title('Jumlah Churn', fontsize=14, fontweight='bold')
    ax_bar.set_xlabel('Churn')
    ax_bar.set_ylabel('Jumlah')
    
    # Tambahkan nilai di atas bar
    for bar in bars:
        height = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom')
    
    st.pyplot(fig_bar)

# Tampilkan statistik
st.write(f"**Jumlah 'No' (Tidak Churn):** {churn_counts['No']} ({churn_proportion['No']*100:.2f}%)")
st.write(f"**Jumlah 'Yes' (Churn):** {churn_counts['Yes']} ({churn_proportion['Yes']*100:.2f}%)")

# 2.2. Analisis Imbalance Data
st.markdown("---")
st.header("2.2. Analisis Imbalance Data")

# Hitung rasio imbalance
ratio = churn_counts['No'] / churn_counts['Yes']
st.write(f"**Rasio Imbalance (No:Yes):** {ratio:.2f}:1")

# Analisis singkat
st.markdown("""
**Analisis:**
- Dataset menunjukkan ketidakseimbangan (imbalance) antara kelas 'No' (tidak churn) dan 'Yes' (churn).
- Proporsi churn sekitar **{:.1f}%** dari total data, sedangkan tidak churn sekitar **{:.1f}%**.
- Rasio imbalance sebesar **{:.2f}:1** menunjukkan bahwa kelas mayoritas (No) lebih dominan.
- Untuk mengatasi masalah ini, kita akan menggunakan parameter `scale_pos_weight` pada XGBoost yang akan secara otomatis menyesuaikan bobot kelas minoritas.
""".format(churn_proportion['Yes']*100, churn_proportion['No']*100, ratio))

# 2.3. Visualisasi Korelasi Fitur Numerik
st.markdown("---")
st.header("2.3. Korelasi Fitur Numerik")

# Pilih hanya kolom numerik
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df_numeric = df[numeric_cols]

# Buat heatmap korelasi
fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
correlation_matrix = df_numeric.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax_corr)
ax_corr.set_title('Heatmap Korelasi Fitur Numerik', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
st.pyplot(fig_corr)

# ============================================
# 3. PREPROCESSING (Logic di balik layar)
# ============================================
st.markdown("---")
st.header("3. Preprocessing Data")

# 3.1. Label Encoding untuk Target
le = LabelEncoder()
df['Churn_encoded'] = le.fit_transform(df['Churn'])  # No=0, Yes=1

# 3.2. One-Hot Encoding untuk Fitur Kategorikal
# Pisahkan fitur kategorikal (kecuali Churn yang sudah di-encode)
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols.remove('Churn')  # Hapus Churn karena sudah di-encode

# Gunakan pd.get_dummies untuk encoding
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Pisahkan features dan target
X = df_encoded.drop(['Churn', 'Churn_encoded'], axis=1)
y = df_encoded['Churn_encoded']

# 3.3. Split Data: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

st.success(f"✅ Preprocessing selesai!")
st.write(f"- Jumlah fitur setelah encoding: **{X.shape[1]}**")
st.write(f"- Ukuran data training: **{X_train.shape[0]}** (80%)")
st.write(f"- Ukuran data testing: **{X_test.shape[0]}** (20%)")

# ============================================
# 4. MODELING & HANDLING IMBALANCE
# ============================================
st.markdown("---")
st.header("4. Modeling dengan XGBoost")

# 4.1. Hitung scale_pos_weight secara otomatis
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()
scale_pos_weight = negative_count / positive_count

st.write(f"**Scale Pos Weight (otomatis):** {scale_pos_weight:.2f}")
st.write(f"- Jumlah kelas negatif (No): {negative_count}")
st.write(f"- Jumlah kelas positif (Yes): {positive_count}")

# 4.2. Slider untuk Hyperparameter Tuning
st.sidebar.markdown("---")
st.sidebar.markdown("### Hyperparameter Tuning")

max_depth = st.sidebar.slider(
    "Max Depth",
    min_value=3,
    max_value=10,
    value=6,
    step=1,
    help="Kedalaman maksimum pohon dalam XGBoost"
)

learning_rate = st.sidebar.slider(
    "Learning Rate",
    min_value=0.01,
    max_value=0.3,
    value=0.1,
    step=0.01,
    help="Tingkat pembelajaran model"
)

# 4.3. Training XGBoost dengan parameter yang dipilih
st.markdown("### 4.3. Training Model")

with st.spinner("Melatih model XGBoost..."):
    # Inisialisasi model dengan scale_pos_weight dan hyperparameter dari slider
    model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=42,
        eval_metric='logloss'
    )
    
    # Latih model
    model.fit(X_train, y_train)
    
    # Prediksi
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

st.success("✅ Model berhasil dilatih!")

# ============================================
# 5. EVALUASI & INTERPRETASI
# ============================================
st.markdown("---")
st.header("5. Evaluasi Model")

# 5.1. Confusion Matrix
st.subheader("5.1. Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
ax_cm.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax_cm.set_ylabel('True Label')
ax_cm.set_xlabel('Predicted Label')
st.pyplot(fig_cm)

# Hitung metrik dari confusion matrix
tn, fp, fn, tp = cm.ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Accuracy", f"{accuracy:.4f}")
with col2:
    st.metric("Precision", f"{precision:.4f}")
with col3:
    st.metric("Recall", f"{recall:.4f}")
with col4:
    st.metric("F1-Score", f"{f1:.4f}")

# 5.2. Classification Report
st.subheader("5.2. Classification Report")

report = classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'], output_dict=True)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df, use_container_width=True)

# 5.3. AUC-ROC Score
st.subheader("5.3. AUC-ROC Curve")

auc_score = roc_auc_score(y_test, y_pred_proba)
st.metric("AUC-ROC Score", f"{auc_score:.4f}")

# Plot ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
ax_roc.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
ax_roc.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
ax_roc.set_xlim([0.0, 1.0])
ax_roc.set_ylim([0.0, 1.05])
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
ax_roc.legend(loc="lower right")
ax_roc.grid(True, alpha=0.3)
st.pyplot(fig_roc)

# 5.4. Feature Importance (WAJIB)
st.markdown("---")
st.subheader("5.4. Feature Importance")

# Plot feature importance menggunakan xgboost.plot_importance
fig_importance, ax_importance = plt.subplots(figsize=(12, 10))
xgb.plot_importance(model, ax=ax_importance, max_num_features=20, importance_type='weight')
ax_importance.set_title('Feature Importance (Top 20)', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
st.pyplot(fig_importance)

# Tampilkan feature importance dalam bentuk tabel
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

st.write("**Top 15 Fitur Paling Penting:**")
st.dataframe(feature_importance_df, use_container_width=True)

# 5.5. Analisis Logika Bisnis
st.markdown("---")
st.subheader("5.5. Analisis Logika Bisnis")

st.markdown("""
### Fitur-Fitur yang Paling Berpengaruh terhadap Churn:

Berdasarkan hasil Feature Importance dari model XGBoost, berikut adalah analisis fitur-fitur yang paling berpengaruh terhadap keputusan customer untuk churn:

1. **Contract (Kontrak)**
   - Kontrak jangka panjang (seperti 2 tahun) cenderung mengurangi churn karena memberikan komitmen dan insentif.
   - Kontrak bulanan (Month-to-month) memiliki risiko churn lebih tinggi karena fleksibilitas untuk berhenti kapan saja.

2. **Tenure (Lama Berlangganan)**
   - Customer dengan tenure tinggi (lama berlangganan) cenderung lebih loyal dan memiliki kemungkinan churn lebih rendah.
   - Customer baru (tenure rendah) lebih rentan untuk churn karena belum terbentuk loyalitas.

3. **TotalCharges & MonthlyCharges**
   - Total biaya yang sudah dibayar customer dapat mempengaruhi keputusan churn.
   - Monthly charges yang tinggi tanpa value yang sesuai dapat meningkatkan churn.

4. **PaymentMethod (Metode Pembayaran)**
   - Metode pembayaran tertentu (seperti Electronic check) mungkin terkait dengan tingkat churn yang lebih tinggi.
   - Pembayaran otomatis cenderung mengurangi churn karena kemudahan.

5. **InternetService & Layanan Tambahan**
   - Kualitas dan jenis layanan internet mempengaruhi kepuasan customer.
   - Layanan tambahan seperti OnlineSecurity, TechSupport dapat meningkatkan retensi.

### Rekomendasi Bisnis:

- **Fokus pada retensi customer baru**: Berikan insentif khusus untuk customer dengan tenure rendah.
- **Promosikan kontrak jangka panjang**: Tawarkan diskon atau benefit untuk customer yang memilih kontrak 1-2 tahun.
- **Tingkatkan kualitas layanan**: Pastikan customer mendapatkan value yang sesuai dengan biaya yang dibayarkan.
- **Perbaiki proses pembayaran**: Permudah proses pembayaran dan promosikan metode pembayaran otomatis.
""")

# Footer
st.markdown("---")
st.markdown("**Aplikasi dibuat untuk implementasi XGBoost pada dataset Telco Customer Churn**")

