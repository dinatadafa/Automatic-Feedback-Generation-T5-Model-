import streamlit as st
import pandas as pd
import torch
import nltk
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer, util
from torch.utils.data import Dataset, DataLoader
import os
from sklearn.metrics import accuracy_score
import string, re
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.stem import SnowballStemmer
import io

# Inisialisasi
st.set_page_config(layout="wide")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
nltk.download(['wordnet', 'stopwords', 'omw-1.4'])

# Komponen NLP
tokenizer = T5Tokenizer.from_pretrained("t5-base")
model = T5ForConditionalGeneration.from_pretrained("t5-base").to(device)
sent_transformer = SentenceTransformer('paraphrase-MiniLM-L6-v2', device=device)
factory = StemmerFactory()
id_stemmer = factory.create_stemmer()
en_stemmer = SnowballStemmer("english")
stop_words_id = set(stopwords.words('indonesian'))

# Preprocessing
@st.cache_data
def preprocess_text(text, language='id'):
    text = text.lower()
    text = text.replace('\n', ' ').replace('\t', ' ')
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    stop_words = stop_words_id
    words = [word for word in text.split() if word not in stop_words]
    return ' '.join(words)

def calculate_bleu(answer, reference):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.util import ngrams
    from collections import Counter
    smoothie = SmoothingFunction().method4
    answer_tokens = answer.split()
    reference_tokens = reference.split()
    if not answer_tokens or not reference_tokens:
        return 0.0
    return sentence_bleu([reference_tokens], answer_tokens, weights=(0.4, 0.3, 0.2, 0.1), smoothing_function=smoothie)

def calculate_fuzzy_similarity(answer, reference):
    from fuzzywuzzy import fuzz
    return fuzz.ratio(answer, reference) / 100.0

def calculate_bert_similarity(answer, reference):
    emb_answer = sent_transformer.encode(answer, convert_to_tensor=True)
    emb_reference = sent_transformer.encode(reference, convert_to_tensor=True)
    return util.cos_sim(emb_answer, emb_reference).item()

def calculate_similarity(answer, references):
    bleu = max([calculate_bleu(answer, ref) for ref in references])
    fuzzy = max([calculate_fuzzy_similarity(answer, ref) for ref in references])
    bert = max([calculate_bert_similarity(answer, ref) for ref in references])
    total = bleu + fuzzy + bert
    if total == 0:
        return 0.0
    weights = [torch.log1p(torch.tensor(s)) / torch.log1p(torch.tensor(total)) for s in [bleu, fuzzy, bert]]
    final = bleu * weights[0] + fuzzy * weights[1] + bert * weights[2]
    return final.item()

def classify_answer(answer, references, t1, t2, t3):
    score = calculate_similarity(answer, references)
    if score >= t1:
        return "correct"
    elif score >= t2:
        return "partial 2"
    elif score >= t3:
        return "partial 1"
    return "incorrect"

def generate_feedback(answer, references, feedbacks, t1=0.75, t2=0.6, t3=0.5):
    cleaned_answer = preprocess_text(answer)
    cleaned_refs = [preprocess_text(ref) for ref in references]
    label = classify_answer(cleaned_answer, cleaned_refs, t1, t2, t3)
    feedback_text = feedbacks.get(label, "Tidak ditemukan")
    input_text = f"Berikan umpan balik untuk jawaban berikut:\n{cleaned_answer}\nLabel: {label}\nReferensi Jawaban: {' '.join(cleaned_refs)}."
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    with torch.no_grad():
        output = model.generate(input_ids, max_length=128)
    generated_feedback = tokenizer.decode(output[0], skip_special_tokens=True)
    return label, feedback_text, generated_feedback

# Streamlit UI
st.markdown("""
<h1 style='text-align: center;'>📝 Sistem Umpan Balik Otomatis dengan T5</h1>
<p style='text-align: center; font-size: 16px; color: gray;'>
Skripsi Dafa Kurnia Dinata &nbsp;|&nbsp; S1 – Informatika &nbsp;|&nbsp; 24060121120003
</p>
""", unsafe_allow_html=True)

st.markdown("---")

st.markdown("Unggah file Excel berisi jawaban mahasiswa dan masukkan referensi jawaban serta template umpan balik untuk setiap kategori.")

uploaded_file = st.file_uploader("📂 Upload File Excel (harus ada kolom 'Jawaban')", type=["xlsx"])

st.markdown("### 📚 Masukkan Referensi Jawaban")
ref1 = st.text_area("Referensi Jawaban 1", placeholder="--Masukkan referensi jawaban--")
ref2 = st.text_area("Referensi Jawaban 2 (opsional)", placeholder="--Opsional--")
ref3 = st.text_area("Referensi Jawaban 3 (opsional)", placeholder="--Opsional--")
ref4 = st.text_area("Referensi Jawaban 4 (opsional)", placeholder="--Opsional--")
ref5 = st.text_area("Referensi Jawaban 5 (opsional)", placeholder="--Opsional--")

st.markdown("### ✏️ Masukkan Template Umpan Balik untuk Setiap Kategori")
fb_correct = st.text_area("✅ Umpan Balik untuk 'Correct'", placeholder="Sangat baik. Anda sudah menjelaskan dengan jelas...")
fb_partial2 = st.text_area("🟡 Umpan Balik untuk 'Partial 2'", placeholder="Hampir benar. Anda sudah memahami sebagian besar...")
fb_partial1 = st.text_area("🟠 Umpan Balik untuk 'Partial 1'", placeholder="Masih perlu diperbaiki. Cobalah untuk memperjelas...")
fb_incorrect = st.text_area("❌ Umpan Balik untuk 'Incorrect'", placeholder="Kurang sesuai. Pelajari kembali konsep...")

custom_feedbacks = {
    "correct": fb_correct,
    "partial 2": fb_partial2,
    "partial 1": fb_partial1,
    "incorrect": fb_incorrect
}

references = [r for r in [ref1, ref2, ref3, ref4, ref5] if r.strip() != ""]

generate_button = st.button("🚀 Mulai Proses Sistem Umpan Balik")

if generate_button:
    if uploaded_file and references:
        with st.spinner("⏳ Sistem sedang memproses, tolong tunggu sebentar..."):
            df = pd.read_excel(uploaded_file)
            if "Jawaban" not in df.columns:
                st.error("❗ File harus memiliki kolom 'Jawaban'.")
            else:
                st.markdown("---")
                st.markdown("### 🔍 Hasil Umpan Balik")
                results = []
                for idx, row in df.iterrows():
                    jawaban = row["Jawaban"]
                    label, label_text, generated = generate_feedback(jawaban, references, custom_feedbacks)
                    results.append({
                        "Jawaban Mahasiswa": jawaban,
                        "Label": label,
                        "Umpan Balik Template": label_text
                    })
                result_df = pd.DataFrame(results)
                st.dataframe(result_df)

                # Download hasil
                st.markdown("### 💾 Download Hasil")
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    result_df.to_excel(writer, index=False)
                output.seek(0)

                st.download_button(
                    label="📥 Download sebagai Excel",
                    data=output,
                    file_name="hasil_feedback.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
    else:
        st.info("📌 Silakan upload file dan isi minimal satu referensi jawaban.")