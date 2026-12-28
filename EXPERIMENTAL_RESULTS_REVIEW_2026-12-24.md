# Düzeltilmiş deney sonuçları ve proje durum incelemesi

**Tarih:** 24 Aralık 2026  
**Kod temeli:** `QoS_Multipath_Optimization_Corrected(1).zip`  
**Sonuç ayrımı:** Yalnızca `results/corrected/` altındaki düzeltilmiş deneyler kullanılmıştır. Kök `results/` klasöründeki eski çıktılar bu analizle birleştirilmemiştir.

## 1. Doğrulama özeti

Güncel arşivdeki sonuçlar ve özetler bağımsız olarak kontrol edildi.

| Kontrol | Sonuç |
|---|---:|
| Load sensitivity ham kayıt | 8.000 / 8.000 |
| Multi-seed ham optimizasyon | 20.000 / 20.000 |
| Load sensitivity kombinasyon kapsamı | 2 trafik × 5 yük × 4 yöntem × 200 matris |
| Multi-seed kapsamı | 2 trafik × 5 yük × 2 algoritma × 200 matris × 5 seed |
| Load sensitivity yinelenen anahtar | 0 |
| Multi-seed yinelenen anahtar | 0 |
| Ham veriden yeniden hesaplanan load summary uyuşmazlığı | 0 |
| Multi-seed genel/seed/matris summary uyuşmazlığı | 0 |
| Pytest | 40 test geçti |
| Compileall | Başarılı |
| Multi-seed istatistik karşılaştırması | 50 karşılaştırma üretildi |

Ayrıca bütün koşullarda:
- Fizibil çözümlerin gecikmeleri sonlu.
- Fizibil olmayan çözümlerin gecikmeleri sonsuz (`inf`).
- `goodput_defined` değeri fizibilite ile tutarlı.
- Fizibil çözümlerde maksimum link utilization 1'in altında.
- Konfigüre edilmiş bütün bağlantı kayıp olasılıkları sıfır olduğundan packet loss bütün kayıtlar için sıfır.

ZIP'te bulunan 1.900 satırlık `load_sensitivity_progress.csv`, 8.000 satırlık tamamlanmış veri setinden kalmış eski bir checkpoint olarak değerlendirildi ve güncel teslim paketinden çıkarıldı.

## 2. Düzeltilmiş load-sensitivity sonuçları

Her hücre 200 trafik matrisi üzerinden hesaplanmıştır.

| Yük (Gbps) | Trafik | Equal Split | Dijkstra | GA | GWO |
|---:|---|---:|---:|---:|---:|
| 10 | uniform | equal_split 200/200 (100.0%) | dijkstra 200/200 (100.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 10 | gravity | equal_split 200/200 (100.0%) | dijkstra 200/200 (100.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 25 | uniform | equal_split 200/200 (100.0%) | dijkstra 200/200 (100.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 25 | gravity | equal_split 200/200 (100.0%) | dijkstra 200/200 (100.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 50 | uniform | equal_split 200/200 (100.0%) | dijkstra 200/200 (100.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 50 | gravity | equal_split 200/200 (100.0%) | dijkstra 200/200 (100.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 75 | uniform | equal_split 50/200 (25.0%) | dijkstra 188/200 (94.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 75 | gravity | equal_split 87/200 (43.5%) | dijkstra 188/200 (94.0%) | ga 200/200 (100.0%) | gwo 200/200 (100.0%) |
| 100 | uniform | equal_split 0/200 (0.0%) | dijkstra 0/200 (0.0%) | ga 121/200 (60.5%) | gwo 200/200 (100.0%) |
| 100 | gravity | equal_split 0/200 (0.0%) | dijkstra 28/200 (14.0%) | ga 191/200 (95.5%) | gwo 200/200 (100.0%) |

### Gecikme ve maksimum bağlantı kullanımı

Aşağıdaki gecikme ve maksimum kullanım ortalamaları **yalnızca ilgili algoritmanın fizibil olduğu matrisler** üzerinden hesaplanmıştır. Fizibilite oranları algoritmalar arasında farklı olduğunda bu ortalamalar tek başına eşleştirilmiş karşılaştırma değildir.

| Yük | Trafik | GA: fizibilite; gecikme (ms); max. kullanım | GWO: fizibilite; gecikme (ms); max. kullanım |
|---:|---|---|---|
| 75 | uniform | GA: 200/200; 13.970517; 0.934349 | GWO: 200/200; 13.938494; 0.932994 |
| 75 | gravity | GA: 200/200; 9.260875; 0.844074 | GWO: 200/200; 9.237969; 0.838963 |
| 100 | uniform | GA: 121/200; 16.144030; 0.984750 | GWO: 200/200; 16.086272; 0.972161 |
| 100 | gravity | GA: 191/200; 10.308367; 0.975433 | GWO: 200/200; 10.537052; 0.965269 |

### Load-sensitivity bulguları

1. 10–50 Gbps aralığında GA ve GWO, Dijkstra'nın başlangıç çözümünü koruyor. Ortalama gecikme ve maksimum bağlantı kullanımı sonuçları Dijkstra ile aynıdır; bu aralıkta meta-sezgisel optimizasyonun ölçülebilir bir gecikme kazancı yoktur.
2. 75 Gbps seviyesinde Equal Split ve Dijkstra'nın fizibilitesi düşüyor. GA ve GWO her iki trafik modelinde de 200/200 fizibil çözüm üretiyor.
3. 100 Gbps Uniform koşulunda GWO 200/200, GA 121/200 fizibil çözüm üretiyor. Dijkstra ve Equal Split bu koşulda fizibil çözüm üretemiyor.
4. 100 Gbps Gravity koşulunda GWO 200/200, GA 191/200, Dijkstra 28/200 fizibil çözüm üretiyor; Equal Split 0/200.
5. GWO, GA'ya göre bu deney ayarlarında yaklaşık iki kat daha kısa optimizer süresi kullanıyor. Bu süreler belirli çalışma ortamına bağlıdır ve başka donanımlara doğrudan genellenmemelidir.

### GA–GWO eşleştirilmiş karşılaştırması

Load sensitivity istatistik betiği, gecikme ve utilization karşılaştırmalarını iki algoritmanın da fizibil olduğu ortak matrislerde yapıyor. 75 Gbps'te GWO'nun gecikme ve maksimum kullanım farkları istatistiksel olarak GA lehine değil, GWO lehine küçük düzeyde görünür; ancak birçok matriste sonuçlar aynıdır. 100 Gbps'te ise trafik modeline göre ödünleşim ortaya çıkar:
- Uniform: GA'nın fizibilitesi çok daha düşük; ortak fizibil matrislerde GWO gecikme ve maksimum kullanım bakımından daha iyi görünür.
- Gravity: GA'nın ortak fizibil matrislerde gecikmesi daha düşük olabilir; buna karşılık GWO daha yüksek fizibilite ve daha düşük maksimum link kullanımı sağlar.

## 3. Beş-seed robustness sonuçları

Çoklu-seed deneyinde her sabit trafik matrisi için beş optimizer seed kullanılmıştır. Toplam 20.000 GA/GWO optimizer koşusu vardır.

### Feasibility

| Yük (Gbps) | Uniform GA | Uniform GWO | Gravity GA | Gravity GWO |
|---:|---:|---:|---:|---:|
| 10 | 100% | 100% | 100% | 100% |
| 25 | 100% | 100% | 100% | 100% |
| 50 | 100% | 100% | 100% | 100% |
| 75 | 100% | 100% | 100% | 100% |
| 100 | 65.6% | 100% | 96.4% | 100% |

100 Gbps Uniform için GA'nın 200 matrisinden yalnızca 58'inde beş seed'in tamamı fizibildir; 13 matriste beş seed'in hiçbiri fizibil değildir. GWO ise 200 matrisin tamamında beş seed'in tamamında fizibil kalmıştır.

100 Gbps Gravity için GA'nın 187 matrisinde beş seed'in tamamı fizibil, iki matriste ise beş seed'in hiçbiri fizibil değildir. GWO yine 200/200 matrisin tamamında beş seed boyunca fizibildir.

### Feasible-only açıklayıcı ortalamalar

| Yük | Trafik | GA: fizibilite; ort. gecikme; max. kullanım; runtime | GWO: fizibilite; ort. gecikme; max. kullanım; runtime |
|---:|---|---|---|
| 75 | uniform | GA: 100.0%; 13.948788; 0.934453; 0.1158s | GWO: 100.0%; 13.942428; 0.932032; 0.0525s |
| 75 | gravity | GA: 100.0%; 9.257802; 0.844122; 0.1204s | GWO: 100.0%; 9.244510; 0.837942; 0.0546s |
| 100 | uniform | GA: 65.6%; 16.129734; 0.984817; 0.1141s | GWO: 100.0%; 16.091444; 0.972491; 0.0520s |
| 100 | gravity | GA: 96.4%; 10.330043; 0.976174; 0.1149s | GWO: 100.0%; 10.539892; 0.965162; 0.0526s |

Bu tablo algoritma başına fizibil koşular üzerinden hesaplanan açıklayıcı ortalamaları gösterir. Özellikle 100 Gbps'te GA ve GWO'nun farklı sayıda fizibil koşusu olduğu için, karşılaştırma kararında aşağıdaki eşleştirilmiş analiz esas alınmalıdır.

## 4. Multi-seed için matris-kümeli istatistik analizi

Önceki özet dosyalarında beş seed'in 1.000 bağımsız örnek gibi ele alınması riskini önlemek için yeni `scripts/analyze_multi_seed_robustness.py` betiği eklendi.

Analiz tasarımı:
- İstatistiksel birim 200 trafik matrisidir. Beş optimizer seed aynı matris üzerinde tekrarlı ölçüm kabul edilir.
- GA ve GWO aynı `matrix_id` ve `seed_index` üzerinde eşleştirilir.
- Gecikme ve utilization yalnızca iki algoritmanın da fizibil olduğu seed eşlerinde karşılaştırılır.
- Önce eşleştirilmiş seed farkları her matris içinde ortalanır; sonra 200 matris üzerinden Wilcoxon signed-rank testi uygulanır.
- Ortalama fark için matris düzeyinde 5.000 tekrar bootstrap %95 güven aralığı hesaplanır.
- p-değerleri her metrik için 10 trafik/yük koşulu üzerinde Benjamini–Hochberg ile düzeltilir.
- Paket kaybı ve goodput mevcut modelde ayırt edici olmadığı için çoklu-seed performans testi olarak kullanılmaz.

Fark tanımı `GA − GWO` şeklindedir:
- Gecikme ve utilization için pozitif fark GWO'nun daha düşük değerini,
- Feasibility için pozitif fark GA'nın daha yüksek başarı oranını,
- Runtime için pozitif fark GWO'nun daha kısa süresini ifade eder.

| Trafik | Yük | Metrik | Matris | GWO daha düşük / eşit / GA daha düşük | GA−GWO ortalama farkı | %95 bootstrap GA−GWO CI | Wilcoxon p (BH) |
|---|---:|---|---:|---:|---:|---:|---:|
| uniform | 75 | average_delay_ms | 200 | 34 / 159 / 7 | +0.006360 | [-0.005802, +0.021702] | 0.0315 |
| uniform | 75 | maximum_utilization | 200 | 39 / 159 / 2 | +0.002421 | [+0.001521, +0.003440] | 1.57e-07 |
| gravity | 75 | average_delay_ms | 200 | 52 / 144 / 4 | +0.013292 | [-0.006415, +0.035183] | 4.93e-06 |
| gravity | 75 | maximum_utilization | 200 | 52 / 144 / 4 | +0.006180 | [+0.003879, +0.008723] | 1.62e-09 |
| uniform | 100 | average_delay_ms | 187 | 107 / 0 / 80 | +0.068649 | [+0.025463, +0.111756] | 0.0214 |
| uniform | 100 | maximum_utilization | 187 | 176 / 0 / 11 | +0.012388 | [+0.011120, +0.013632] | 4.82e-29 |
| gravity | 100 | average_delay_ms | 198 | 65 / 6 / 127 | -0.187951 | [-0.231323, -0.145212] | 1.54e-12 |
| gravity | 100 | maximum_utilization | 198 | 163 / 6 / 29 | +0.011654 | [+0.009837, +0.013500] | 1.33e-23 |

**75 Gbps yorumlama uyarısı:** 75 Gbps'te matrislerin çoğunda GA ve GWO aynı sonucu vermektedir. Uniform gecikmede 159/200, Gravity gecikmede 144/200 matris eşit sonuç vermiştir. Wilcoxon testi eşit olmayan farkların sıralarını değerlendirirken bootstrap aralığı ortalama farkı değerlendirir. Bu nedenle p-değerinin anlamlı, ortalama farkın bootstrap aralığının sıfırı içerdiği durumlar görülebilir. Bu durum büyük ve her matriste tekrarlanan bir GWO üstünlüğü iddiasını desteklemez; farkın sınırlı sayıda matriste yoğunlaştığını gösterir.

**100 Gbps yorumlama:**
- Uniform'da GWO hem daha yüksek fizibilite hem de ortak fizibil örneklerde daha düşük gecikme ve maksimum utilization sağlar.
- Gravity'de GA'nın ortak fizibil örneklerde gecikme avantajı bulunurken, GWO daha yüksek fizibilite ve daha düşük maksimum link utilization sağlar. Bu sonuç bir hız–yük dağılımı ödünleşimidir; tek bir performans metriğiyle kazanan ilan edilmemelidir.

## 5. QoS metrikleri nasıl yorumlanmalı?

Mevcut `nsfnet_links.csv` dosyasında bütün `loss_probability` değerleri sıfırdır. Modelde finite-buffer overflow/drop davranışı da bulunmamaktadır. Bu nedenle:
- Packet loss bütün çözümlerde sıfırdır ve algoritmaları ayırt etmez.
- Fizibil çözümlerde goodput sunulan toplam trafiğe eşittir.
- Kararsız M/M/1 ağlarında goodput tanımsızdır (`NaN`); yapay bir kayıp oranı türetilmez.
- Jitter uygulanmamıştır ve sonuç olarak raporlanmamalıdır.

Bu metrikleri “GA/GWO paket kaybını azalttı” gibi bir iddiaya dayanak yapmak doğru değildir. Paket kaybı ve goodput, bu ağ ve trafik ayarları altında sonuç değişkeni değildir.

## 6. Kod ve dokümantasyon güncellemeleri

- Çoklu-seed istatistik betiği ve dört yeni test eklendi.
- Toplam test sayısı 36'dan 40'a çıktı.
- `PACKET_SIZE_BYTES` için yinelenen konfigürasyon ataması kaldırıldı.
- GA/GWO clip-and-normalize işleminin matematiksel olarak Öklid projeksiyonu olmadığı açıklığa kavuşturuldu; dokümantasyonda “simplex repair/normalization” ifadesi kullanıldı.
- GA/GWO parametreleri deney betiklerinde ve metadata dosyalarında açıkça kaydedildi.
- Multi-seed runtime ölçüm kapsamı metadata'da belirtildi.
- Eski checkpoint dosyası tamamlanmış veri setinden ayrıldı.
- Sanal ortam, Git geçmişi ve Python önbellekleri teslim ZIP'inden çıkarıldı.

## 7. Projede bundan sonra yapılacaklar

### Tamamlanan ana işler
- NSFNET türevi topoloji ve aday yol üretimi.
- Uniform ve Gravity trafik matrisi üretimi.
- Equal Split ve Dijkstra referansları.
- GA ve GWO uygulamaları.
- 10–100 Gbps load-sensitivity: 8.000/8.000 kayıt.
- 75 Gbps yakınsama: 200 Uniform + 200 Gravity matrisi/algoritma.
- Multi-seed robustness: 20.000/20.000 koşu.
- Load-sensitivity paired statistics.
- Multi-seed matris-kümeli paired statistics.
- 40 test ve compileall doğrulaması.

### Akademik rapordan önce önerilen işler
1. Literatür taramasını güncel ve birincil kaynaklarla tamamlamak; NSFNET topolojisi ve K=3 tercihinin referanslarını doğrudan doğrulamak.
2. GA/GWO parametrelerinin seçilme gerekçesini yazmak; mümkünse sınırlı bir hyperparameter sensitivity/ablation deneyi eklemek.
3. 10 Gbps uniform kapasite, 1500-byte paket boyutu, M/M/1 ve K=3 varsayımlarının sınırlılıklarını tartışmak.
4. Sonuç, tartışma ve sınırlılıklar bölümlerini tablolar ve grafiklerle hazırlamak.
5. İstenirse Mininet/iperf3 gibi paket düzeyi doğrulama ayrı bir gelecek çalışma olarak ele alınabilir; mevcut sonuçlar böyle bir simülasyon sonucu değildir.

## 8. Son karar

**Ana kodlama ve deney üretim aşaması tamamlanmıştır.** Bundan sonraki temel iş, yeni bir algoritma eklemek değil; mevcut deney sonuçlarını doğru istatistiksel çerçevede tartışmak, literatüre yerleştirmek ve savunulabilir bir akademik rapora dönüştürmektir.
