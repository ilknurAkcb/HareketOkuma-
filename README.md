# El Hareketi ile Yazı Yazma Uygulaması

Kamera önünde el hareketleriyle havaya yazı yazmanızı sağlayan gerçek zamanlı bir bilgisayarla görü uygulaması. MediaPipe el takip modeli ile parmak pozisyonlarını algılar ve farklı el hareketlerine göre çizim, imleç ve temizleme modları arasında geçiş yapar.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)

## Özellikler

- **Gerçek zamanlı el takibi** — MediaPipe Hand Landmarker ile 21 noktalı el iskeleti tespiti
- **Parmak hareket tanıma** — Açık/kapalı parmak sayısına göre mod geçişi
- **Çizim modu** — İşaret parmağı ile havada yazı yazma
- **İmleç modu** — İşaret + orta parmak ile çizimi durdurup konum gösterme
- **Avuç ile temizleme** — Avucu açarak ekranı temizleme
- **Renk paleti** — 6 farklı renk seçeneği (Beyaz, Kırmızı, Yeşil, Mavi, Sarı, Mor)
- **Ayarlanabilir kalem kalınlığı** — 1px ile 30px arası
- **Geri alma (Undo)** — Son 50 adıma kadar geri alma desteği
- **Çizim kaydetme** — Anlık PNG olarak dışa aktarma
- **Google OAuth girişi** — Opsiyonel kullanıcı kimlik doğrulama

## El Hareketleri

| Hareket | Mod | Açıklama |
|---------|-----|----------|
| Sadece işaret parmağı | Çizim | Parmak ucuyla ekrana çizim yapar |
| İşaret + orta parmak | İmleç | Çizimi duraklatır, konum gösterir |
| Avuç açık (4+ parmak) | Temizle | Ekranı temizler |
| Yumruk / diğer | Bekleme | Hiçbir işlem yapılmaz |

## Kurulum

### Gereksinimler

- Python 3.8+
- Web kamerası

### Adımlar

```bash
# Repoyu klonlayın
git clone https://github.com/ilknurakcaba/HareketOkuma.git
cd HareketOkuma

# Bağımlılıkları yükleyin
pip install -r requirements.txt

# Uygulamayı çalıştırın
python el_yazisi_uygulamasi.py
```

> **Not:** İlk çalıştırmada MediaPipe el takip modeli (~10 MB) otomatik olarak indirilir.

## Klavye Kısayolları

| Tuş | İşlev |
|-----|-------|
| `1-6` | Renk seçimi |
| `+` / `-` | Kalem kalınlığını ayarla |
| `S` | Çizimi PNG olarak kaydet |
| `U` | Geri al |
| `C` | Ekranı temizle |
| `Q` / `ESC` | Çıkış |

## Google OAuth (Opsiyonel)

Kullanıcı girişi için Google Cloud Console'dan OAuth 2.0 kimlik bilgisi oluşturun:

1. [Google Cloud Console](https://console.cloud.google.com/) adresine gidin
2. **APIs & Services > Credentials** bölümünden OAuth 2.0 Client ID oluşturun
3. `credentials.json` dosyasını proje dizinine kaydedin
4. Uygulamayı çalıştırın — tarayıcıda giriş ekranı açılacaktır

## Teknolojiler

- **[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)** — El landmark tespiti
- **[OpenCV](https://opencv.org/)** — Görüntü işleme ve kamera yönetimi
- **[NumPy](https://numpy.org/)** — Sayısal hesaplamalar

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
