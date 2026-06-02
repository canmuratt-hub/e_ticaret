import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import joblib

def generate_synthetic_data():
    """
    Creates a synthetic dataset of at least 25 rows tailored for Turkish e-commerce.
    Covers Exact match, Partial/Trick match, and Irrelevant match.
    """
    data = [
        # Tam Alakalı (Uyum: 1)
        ["kırmızı spor ayakkabı", "Nike Kırmızı Koşu Ayakkabısı", "Spor Ayakkabı", "Nefes alabilen file yüzey, yastıklamalı taban, kırmızı renk", 1],
        ["oyuncu bilgisayarı", "Asus ROG Gaming Laptop RTX 4060", "Bilgisayar", "16GB RAM, 1TB SSD, 144Hz Ekran", 1],
        ["ahşap yemek masası", "Ceviz Ağacı Ahşap Yemek Masası", "Mobilya", "6 kişilik, saf ceviz ağacı, vernikli", 1],
        ["siyah erkek tişört", "Mavi Siyah Basic Erkek Tişört", "Giyim", "Yüzde yüz pamuk, slim fit", 1],
        ["kablosuz kulaklık", "Apple AirPods Pro 2. Nesil", "Elektronik", "Aktif gürültü engelleme, bluetooth, beyaz", 1],
        ["akıllı saat", "Samsung Galaxy Watch 6", "Giyilebilir Teknoloji", "Adım sayar, nabız ölçer, siyah", 1],
        ["kahve makinesi", "Philips Tam Otomatik Espresso Makinesi", "Mutfak Aletleri", "Süt köpürtücü, seramik öğütücü", 1],
        ["kedi maması", "Royal Canin Kısırlaştırılmış Kedi Maması 10 kg", "Evcil Hayvan", "Tavuklu, yüksek protein", 1],
        ["çocuk bisikleti", "Salcano 16 Jant Çocuk Bisikleti", "Spor & Outdoor", "Yardımcı tekerlekli, kırmızı-siyah", 1],
        ["matkap seti", "Bosch Profesyonel Şarjlı Matkap", "Yapı Market", "18V, çift akülü, vidalama seti hediye", 1],

        # Kısmen Alakalı / Ters Köşe (Uyum: 0 veya 0'a yakın - biz netlik için 0 yapıyoruz)
        ["oyuncu bilgisayarı", "Işıklı Oyuncu Klavyesi Mekanik", "Çevre Birimleri", "RGB ışıklı, mekanik switch", 0],
        ["kırmızı spor ayakkabı", "Kırmızı Spor Çanta", "Aksesuar", "Su geçirmez, spor salonu tipi", 0],
        ["ahşap yemek masası", "Ahşap Kesme Tahtası", "Mutfak Gereçleri", "Bambu ağacı, 30x40 cm", 0],
        ["siyah erkek tişört", "Siyah Kumaş Pantolon Erkek", "Giyim", "Klasik kesim, ütü gerektirmez", 0],
        ["kablosuz kulaklık", "Kulaklık Çantası", "Aksesuar", "Sert kapaklı, fermuarlı koruma", 0],
        ["akıllı saat", "Deri Saat Kordonu", "Aksesuar", "22mm hakiki deri kordon", 0],
        ["kahve makinesi", "Filtre Kahve Kağıdı", "Mutfak Gereçleri", "Ağartılmamış, 4 numara, 100'lü", 0],
        ["kedi maması", "Kedi Taşıma Çantası", "Evcil Hayvan", "Fileli, hava alan tasarım", 0],

        # Tamamen Alakasız (Uyum: 0)
        ["ahşap yemek masası", "Plastik Bahçe Sandalyesi", "Bahçe", "Beyaz renk, istiflenebilir, sert plastik", 0],
        ["oyuncu bilgisayarı", "Döküm Tava", "Mutfak Aletleri", "28 cm, yapışmaz yüzey", 0],
        ["siyah erkek tişört", "Bebek Şampuanı", "Kozmetik", "Göz yakmayan formül, 500ml", 0],
        ["kablosuz kulaklık", "Zeytinyağı 5 Litre", "Gıda", "Sızma zeytinyağı, soğuk sıkım", 0],
        ["kırmızı spor ayakkabı", "Matematik Soru Bankası", "Kitap", "YKS hazırlık, çözümlü", 0],
        ["matkap seti", "Bulaşık Deterjanı 4 kg", "Süpermarket", "Limon kokulu, yağ sökücü", 0],
        ["kahve makinesi", "Araç İçi Telefon Tutucu", "Oto Aksesuar", "Vantuzlu, 360 derece dönebilir", 0],
        ["çocuk bisikleti", "Erkek Parfüm 100ml", "Kozmetik", "Odunsu kokular, kalıcı etki", 0],
        ["akıllı saat", "Bahçe Hortumu 20 Metre", "Yapı Market", "Kırılmaz, basınca dayanıklı", 0],
        ["kedi maması", "Klasik Gitar", "Müzik Aletleri", "Ladin kapak, naylon tel", 0]
    ]

    columns = ["arama_terimi", "urun_ismi", "urun_kategorisi", "urun_ozellikleri", "uyum_durumu"]
    return pd.DataFrame(data, columns=columns)

class ModelPipeline:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(lowercase=True)
        # Using RandomForest for Explainability and good performance
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def combine_features(self, row):
        return f"{row['arama_terimi']} {row['urun_ismi']} {row['urun_kategorisi']} {row['urun_ozellikleri']}"

    def train(self, df):
        # 1. Feature Engineering
        X_text = df.apply(self.combine_features, axis=1)
        y = df['uyum_durumu']

        # 2. Vectorization
        X_vec = self.vectorizer.fit_transform(X_text)

        # 3. Train-Test Split (20% test data)
        X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

        # 4. Model Training
        self.model.fit(X_train, y_train)

        # 5. Evaluate and Log
        y_pred = self.model.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='macro')
        print(f"Model Training Completed. Macro-F1 Score on Test Data: {f1:.4f}")

        return f1

    def predict(self, arama_terimi, urun_ismi, urun_kategorisi, urun_ozellikleri):
        # Format the input as a single row DataFrame
        row = pd.Series({
            'arama_terimi': arama_terimi,
            'urun_ismi': urun_ismi,
            'urun_kategorisi': urun_kategorisi,
            'urun_ozellikleri': urun_ozellikleri
        })
        text = self.combine_features(row)
        vec = self.vectorizer.transform([text])
        pred = self.model.predict(vec)[0]
        prob = self.model.predict_proba(vec)[0]
        confidence = prob[pred]
        return pred, confidence, text, vec

    def explain(self, vec):
        """
        Calculates how each word contributed to the prediction.
        Combines TF-IDF values of the input with RandomForest feature importances.
        """
        # Feature importances from the model
        importances = self.model.feature_importances_
        # Non-zero TF-IDF features in the current input
        indices = vec.nonzero()[1]
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        explanation = []
        for idx in indices:
            word = feature_names[idx]
            tfidf_val = vec[0, idx]
            importance_val = importances[idx]
            # Contribution is roughly proportional to its importance * tfidf presence
            score = tfidf_val * importance_val
            explanation.append({"word": word, "score": score})
            
        # Sort by score descending
        explanation = sorted(explanation, key=lambda x: x['score'], reverse=True)
        return explanation

# Global instance for app to use
pipeline = ModelPipeline()

def initialize_system():
    print("Generating Synthetic Data...")
    df = generate_synthetic_data()
    print("Training Model Pipeline...")
    f1 = pipeline.train(df)
    return df, pipeline, f1

if __name__ == "__main__":
    initialize_system()
