# TEKNOFEST AI Search Engine

E-Ticaret "Ürün-Terim İlişkilendirme" Hackathon'u için geliştirilmiş, NLP tabanlı yerel arama eşleştirme motoru.

## Özellikler
- **Sentetik Veri Üretimi:** E-ticaret senaryolarına uygun (tam eşleşme, kısmi eşleşme, alakasız) veriler.
- **NLP ve Makine Öğrenmesi:** Scikit-learn (TfidfVectorizer & RandomForestClassifier) kullanılarak yüksek performanslı tahmin.
- **Explainable AI (Açıklanabilirlik):** Modelin hangi kelimelerden etkilendiğini anlık olarak TF-IDF ve özellik önemi çarpımıyla gösteren grafik.
- **Modern Arayüz:** FastAPI arka planı ve HTML/JS/CSS (Cam efekti, neon renkler) ile şık ön yüz.

## Kurulum ve Çalıştırma

Proje doğrudan **Python** üzerinden çalışmaktadır (Önerilen: Python 3.10+).

1. Gerekli kütüphaneleri yükleyin:
```bash
pip install -r requirements.txt
```

2. Sunucuyu başlatın:
```bash
py app.py
```
*(Sunucu başladığında tarayıcınızdan http://127.0.0.1:8000 adresine giderek uygulamayı kullanabilirsiniz.)*
