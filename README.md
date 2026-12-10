# 🦷 Dental Röntgende Çürük Tespiti (YOLOv8)

Panoramik diş röntgenlerinde **çürük (Caries)** ve **derin çürük (Deep Caries)** tespiti için YOLOv8 tabanlı bir nesne tespit modeli ve tespit edilen dişlerde çürük bölgesini renklendiren klasik bir görüntü işleme hattı.

> Görüntü İşleme dersi projesi · Kasım 2026

## Veri seti
- **DENTEX** (MICCAI 2023 Challenge): `quadrant-enumeration-disease` alt kümesi, 705 panoramik röntgen ve 3.529 kutu
- Sadece **Caries** ve **Deep Caries** sınıflarıyla eğitildi.
- Bölme (seed 42): **493 eğitim / 105 doğrulama / 107 test**
- Veri seti lisans gereği bu repoda paylaşılmıyor: [DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX)

## Yöntem
**1. Ön işleme:** CLAHE ile kontrast iyileştirme, COCO → YOLO formatına dönüşüm

**2. Tespit:** YOLOv8s (Ultralytics), 1024 px giriş, batch 8, early stopping (en iyi epoch: 26)

**3. Çürük bölgesinin renklendirilmesi** (tespit kutusu içinde, klasik görüntü işleme):
- Oklüzal çizgi tespiti ile kron bölgesinin ayrılması
- Otsu eşikleme ve morfolojik işlemler (erozyon, dilatasyon, açma, kapama)
- Konveks zarf içinde koyu bölge analizi (ortalama − k·std)
- Mesafe dönüşümü ile yüzeye temas eden bileşenin seçilmesi

**4. Demo:** Gradio arayüzü. Röntgen yükle, tespit edilen dişleri ve renklendirilmiş çürük bölgelerini gör.

## Sonuçlar
| Küme | mAP50 | Precision | Recall |
|---|---|---|---|
| Doğrulama | 0.518 | 0.487 | 0.586 |
| **Test** | **0.478** | 0.508 | 0.439 |

Sınıf bazında (test): Caries **0.469**, Deep Caries **0.486**

## Sınırlamalar
- DENTEX kutuları çürüğü değil **dişin tamamını** çerçeveliyor. Bu yüzden piksel seviyesinde çürük etiketi yok ve renklendirme adımı sayısal olarak doğrulanamıyor.
- Dolgu kenarları ve oklüzal fissürler yanlışlıkla renklendirilebiliyor.
- Veri az ve sınıflar dengesiz. Bunu TÜBİTAK 2209-B projesinde veri temizliği ve çapraz doğrulama ile iyileştirmeyi planlıyoruz.

## Çalıştırma
1. `curuk_tespiti.ipynb` dosyasını Google Colab'da açın (GPU: T4).
2. Hücreleri sırayla çalıştırın: kurulum → veri indirme → eğitim → değerlendirme → Gradio demo.

## Teknolojiler
`Python` `YOLOv8 (Ultralytics)` `OpenCV` `NumPy` `Gradio` `Google Colab`

## İlgili proje
Bu model, diş klinikleri için geliştirdiğim [ClinicCRM](https://github.com/zeynep-tuna/clinic-crm) sistemine yapay zeka destekli çürük tespit modülü olarak entegre ediliyor (TÜBİTAK 2209-B başvurusu).
