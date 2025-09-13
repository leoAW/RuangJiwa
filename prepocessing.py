import re
import string
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    sastrawi_available = True
except ImportError:
    sastrawi_available = False
try:
    from nltk.tokenize import TweetTokenizer
    nltk_available = True
except ImportError:
    nltk_available = False

def clean_text(text):
    """Menghilangkan karakter, tautan, dan angka yang tidak relevan."""
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)  # Menghilangkan @mentions
    text = re.sub(r'#(\w+)', '', text)        # Menghilangkan #hashtags
    text = re.sub(r'http\S+', '', text)        # Menghilangkan hyperlinks
    text = re.sub(r'www.\S+', '', text)        # Menghilangkan www.
    text = text.strip()                        # Menghilangkan spasi berlebih
    text = re.sub(r'pic.twitter.com/\S+', '', text) # Menghilangkan link gambar Twitter
    return text

def case_folding(text):
    """Mengubah semua teks menjadi huruf kecil."""
    return text.lower()

def remove_punctuation(text):
    """Menghilangkan tanda baca dari teks."""
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_whitespace(text):
    """Menghilangkan spasi berlebih."""
    return text.strip()

def tokenize_text(text):
    """Membagi teks menjadi token (kata-kata)."""
    if nltk_available:
        tokenizer = TweetTokenizer(strip_handles=True, reduce_len=True)
        return tokenizer.tokenize(text)
    else:
        # Fallback: split by whitespace
        return text.split()

def remove_stopwords(tokens):
    """Menghilangkan kata-kata umum (stopwords)."""
    # Menggunakan daftar stopword sederhana (bisa diganti dengan daftar lebih lengkap)
    stop_words = set([
        'yang', 'dan', 'di', 'ke', 'dari', 'ini', 'untuk', 'dengan', 'pada', 'adalah',
        'itu', 'atau', 'juga', 'dalam', 'tidak', 'karena', 'sebagai', 'oleh', 'sudah',
        'seperti', 'agar', 'tetapi', 'bagi', 'akan', 'bisa', 'dapat', 'harus', 'jika',
        'kita', 'mereka', 'saya', 'anda', 'kamu', 'dia', 'kami', 'aku', 'pun', 'lah', 'punya'
    ])
    return [word for word in tokens if word not in stop_words]

def stemming_text(tokens):
    """Mereduksi kata menjadi bentuk dasarnya."""
    if sastrawi_available:
        factory = StemmerFactory()
        stemmer = factory.create_stemmer()
        return [stemmer.stem(word) for word in tokens]
    else:
        # Fallback: return tokens as-is
        return tokens

def preprocess_pipeline(text):
    """Menggabungkan semua tahapan pra-pemrosesan."""
    if not isinstance(text, str):
        text = str(text)
    text = clean_text(text)
    text = case_folding(text)
    text = remove_punctuation(text)
    text = remove_whitespace(text)
    tokens = tokenize_text(text)
    tokens = remove_stopwords(tokens)
    tokens = stemming_text(tokens)
    return " ".join(tokens)
