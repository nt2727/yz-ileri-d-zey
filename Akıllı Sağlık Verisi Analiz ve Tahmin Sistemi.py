import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# --- ADIM 1: Kendi Veri Setimi Oluşturuyorum ---
# Henüz gerçek bir cihazdan veri çekemediğim için, mantıklı sınırlarda rastgele veriler ürettim.
print(">>> Hüseyin'in Sağlık Analiz Sistemi başlatılıyor...")

kayit_sayisi = 600 # 600 günlük veri varmış gibi düşündüm
adim_verisi = np.random.randint(1000, 16000, kayit_sayisi) # Günlük adım
uyku_verisi = np.random.uniform(4, 10, kayit_sayisi)       # Günlük uyku saati
nabiz_verisi = np.random.randint(60, 115, kayit_sayisi)    # Dinlenme nabzı

# Kendi risk kuralım: Eğer çok az uyumuşsa ve kalbi hızlı atıyorsa 'Riskli (1)' diyorum.
# Bu kısım modelin öğrenmesi gereken temel mantık olacak.
risk_etiketleri = []
for i in range(kayit_sayisi):
    if uyku_verisi[i] < 5.5 and nabiz_verisi[i] > 95:
        risk_etiketleri.append(1) # Yüksek risk
    else:
        risk_etiketleri.append(0) # Normal durum

# Verileri daha rahat görmek ve işlemek için Pandas tablosuna çeviriyorum
saglik_tablom = pd.DataFrame({
    'Adim': adim_verisi,
    'Uyku': uyku_verisi,
    'Nabiz': nabiz_verisi,
    'Risk': risk_etiketleri
})

print("\nVerilerime bir göz atayım (ilk 5 satır):")
print(saglik_tablom.head())

# --- ADIM 2: Veriyi Yapay Zekaya Hazırlamam Lazım ---
# Bilgisayara adım, uyku ve nabız verip 'Risk' sonucunu tahmin etmesini isteyeceğim.
X = saglik_tablom[['Adim', 'Uyku', 'Nabiz']].values
y = saglik_tablom['Risk'].values

# Sayılar birbirine çok uzak (15000 adım vs 5 saat uyku). 
# Hepsini 0-1 arasına sıkıştırıyorum ki yapay zeka hata yapmasın.
scaler = MinMaxScaler()
X_normalize = scaler.fit_transform(X)

# Verinin %80'ini öğretmek için ayırıyorum, kalan %20 ile modeli sınav yapacağım.
X_train, X_test, y_train, y_test = train_test_split(X_normalize, y, test_size=0.2, random_state=42)

# --- ADIM 3: Yapay Sinir Ağını Tasarlıyorum ---
# Keras kullanarak basit bir ağ kurdum. 
model = tf.keras.Sequential([
    tf.keras.layers.Dense(12, activation='relu', input_shape=(3,)), # Giriş: 3 bilgimiz var
    tf.keras.layers.Dense(6, activation='relu'),                    # Gizli katman: Bilgi burada işleniyor
    tf.keras.layers.Dense(1, activation='sigmoid')                  # Çıkış: 0 veya 1 olasılığı
])

# Modeli derlerken hata payını ölçmek için 'binary_crossentropy' seçtim.
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- ADIM 4: Eğitim Aşaması ---
# Modeli 40 tur boyunca eğitiyorum, çok fazla yapıp aşırı ezberletmek (overfitting) istemedim.
print("\nEğitim süreci başladı, model verileri inceliyor...")
gecmis = model.fit(X_train, y_train, epochs=40, verbose=0) 
print("Eğitim bitti, model artık hazır!")

# --- ADIM 5: Sonuçları Görselleştiriyorum ---
# Bakalım model her turda kendini ne kadar geliştirmiş?
plt.figure(figsize=(8, 5))
plt.plot(gecmis.history['accuracy'], color='green', label='Öğrenme Başarısı')
plt.title('Hüseyin - Model Eğitim Grafiği')
plt.xlabel('Eğitim Turu (Epoch)')
plt.ylabel('Başarı Oranı')
plt.legend()
plt.grid(True)
plt.show()

# --- ADIM 6: Uç Durum (Edge-Case) Testi Yapalım ---
# Bakalım hiç görmediği kötü bir sağlık durumunda ne diyecek?
# Örnek: Çok az adım (1000), çok az uyku (3 saat), çok yüksek nabız (125).
test_verisi = np.array([[1000, 3.0, 125]])
test_verisi_olcekli = scaler.transform(test_verisi)

tahmin_sonucu = model.predict(test_verisi_olcekli)
print(f"\n[TEST] Kötü sağlık senaryosu için risk tahmini: %{tahmin_sonucu[0][0]*100:.2f}")

if tahmin_sonucu[0][0] > 0.5:
    print(">>> SONUÇ: Yapay zeka KRİTİK RİSK tespit etti!")
else:
    print(">>> SONUÇ: Yapay zeka durumu normal buldu.")