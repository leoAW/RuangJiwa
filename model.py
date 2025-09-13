import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
import joblib
from prepocessing import preprocess_pipeline

def assign_sentiment_label(text):
    """
    Fungsi sederhana untuk melabeli sentimen berdasarkan kata kunci.
    
    CATATAN: Ini adalah contoh pelabelan otomatis. Untuk hasil yang akurat,
    sangat disarankan untuk melabeli dataset secara manual.
    """
    negative_keywords = ['pelecehan', 'kekerasan', 'korban', 'trauma', 'depresi', 'stres', 'takut', 'sedih', 'buruk', 'merusak']
    positive_keywords = ['dukungan', 'pemulihan', 'semangat', 'kuat', 'tangani', 'bantuan', 'aman', 'solusi']
    
    # Menghitung kemunculan kata kunci
    text_lower = text.lower()
    neg_count = sum(text_lower.count(word) for word in negative_keywords)
    pos_count = sum(text_lower.count(word) for word in positive_keywords)
    
    if neg_count > pos_count:
        return 'negatif'
    elif pos_count > neg_count:
        return 'positif'
    else:
        return 'netral'

def train_and_save_model(csv_file_path):
    """
    Melatih model SVM untuk klasifikasi sentimen
    dan menyimpannya ke dalam file.
    """
    try:
        df = pd.read_csv(csv_file_path)
    except Exception as e:
        print(f"Error: Tidak dapat membaca file: {e}")
        return

    # Validasi kolom
    if 'full_text' not in df.columns:
        raise ValueError("Dataset harus memiliki kolom 'full_text'.")

    # Hapus baris dengan full_text kosong/NaN
    df = df.dropna(subset=['full_text'])
    df = df[df['full_text'].astype(str).str.strip() != '']
    if df.empty:
        raise ValueError("Tidak ada data valid pada kolom 'full_text'.")

    # Pastikan semua full_text bertipe string
    df['full_text'] = df['full_text'].astype(str)

    # Label otomatis
    df['label'] = df['full_text'].apply(assign_sentiment_label)

    # Pra-pemrosesan teks
    df['full_text_preprocessed'] = df['full_text'].apply(preprocess_pipeline)

    # Cek label unik
    unique_labels = df['label'].unique()
    if len(unique_labels) < 2:
        raise ValueError(f"Dataset hanya memiliki satu label: {unique_labels}. Tambahkan data dengan variasi label untuk pelatihan yang benar.")

    # Split data
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            df['full_text_preprocessed'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
        )
    except ValueError as e:
        print(f"Error saat split data: {e}")
        return

    # Pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('svm', SVC(kernel='linear', probability=True))
    ])

    # Train
    try:
        pipeline.fit(X_train, y_train)
    except Exception as e:
        print(f"Error saat training model: {e}")
        return

    # Save
    try:
        joblib.dump(pipeline, 'svm_sentiment_model.pkl')
        print("Model SVM berhasil dilatih dan disimpan sebagai 'svm_sentiment_model.pkl'.")
    except Exception as e:
        print(f"Error saat menyimpan model: {e}")
        return

if __name__ == '__main__':
    # Ganti dengan nama file CSV Anda
    train_and_save_model('C:/Users/LENOVO/Downloads/combined_pelecehan_seksual_semester_awal_2025.csv')
