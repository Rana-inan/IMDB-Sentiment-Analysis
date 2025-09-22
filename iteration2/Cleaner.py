import json
import re
import pandas as pd

# JSON verisini yükleme
with open('testj.json', 'r', encoding='utf-8') as file:  # UTF-8 kodlaması belirtiliyor
    data = json.load(file)

# Veriyi bir DataFrame'e dönüştürme
df = pd.DataFrame(data)

# Data Cleaning İşlemleri

# 1. Büyük/küçük harf dönüşümü (yorumları küçük harfe çevir)
df['comment'] = df['comment'].str.lower()

# 2. Gereksiz sembolleri ve özel karakterleri kaldırma (noktalama işaretleri hariç)
df['comment'] = df['comment'].apply(lambda x: re.sub(r'[^a-zA-Z0-9\s.,!?]', '', x))

# 3. Ekstra boşlukları temizleme
df['comment'] = df['comment'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())

# 4. Tekrarlayan (duplicate) verileri kaldırma
df = df.drop_duplicates(subset='comment').reset_index(drop=True)

# 5. Boş yorumları kaldırma
df = df[df['comment'].notnull() & (df['comment'].str.strip() != '')]

# 6. Sentiment sütunundaki geçersiz verileri kontrol etme ("positive" veya "negative" olmalı)
valid_sentiments = ['positive', 'negative']
df = df[df['sentiment'].isin(valid_sentiments)]

# Temizlenmiş veriyi JSON dosyasına kaydetme (dizi formatında)
with open('cleaned_data.json', 'w', encoding='utf-8') as file:  # UTF-8 kodlaması belirtiliyor
    json.dump(df.to_dict(orient='records'), file, indent=4, ensure_ascii=False)  # ensure_ascii=False, Türkçe karakter desteği sağlar

print("Veri temizleme işlemi tamamlandı! Temizlenmiş veri JSON dosyasına kaydedildi.")
