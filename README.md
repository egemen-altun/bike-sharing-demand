# Bike Sharing Demand (Kaggle)

Kaggle'daki "Bike Sharing Demand" yarışması için basit bir çözüm. Saatlik hava durumu ve takvim bilgisinden o saatte kiralanan bisiklet sayısını tahmin ediyor.

## Yöntem
- Tarih sütunundan saat, ay, yıl ve haftanın günü özelliklerini çıkardım.
- Yarışma RMSLE ile ölçüldüğü için hedefi `log1p(count)` yaptım.
- Random Forest (200 ağaç) kullandım.

## Sonuç
- Kendi doğrulamam (verinin son %20'si): RMSLE ~0.37
- Kaggle skoru: 0.43549 (RMSLE, düşük olan iyi)

Bu yarışma bitmiş durumda, geç gönderim olarak yaptım.

## Çalıştırma
Veriyi [yarışma sayfasından](https://www.kaggle.com/competitions/bike-sharing-demand/data) indirip `data/` klasörüne koy, sonra:

```
pip install pandas scikit-learn numpy
python train.py
```
