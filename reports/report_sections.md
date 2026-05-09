# PM2.5 Project Report Sections

## Classification Experiment

Regresyon görevine ek olarak, PM2.5 değerleri hava kalitesi sağlık kategorilerine dönüştürülerek çok sınıflı bir sınıflandırma görevi oluşturulmuştur. Sınıflar `Good`, `Moderate`, `Unhealthy for Sensitive Groups`, `Unhealthy`, `Very Unhealthy` ve `Hazardous` olarak tanımlanmış; bunlar sırasıyla 0-5 aralığında etiketlenmiştir. Hedef değişken olan `air_quality_label`, doğrudan PM2.5 değerinden üretildiği için sınıflandırma deneylerinde `PM2.5`, `air_quality_class` ve `air_quality_label` feature setinden çıkarılmıştır. Böylece modelin hedef etiketin üretildiği sayısal değeri doğrudan görmesi engellenmiş ve data leakage riski azaltılmıştır.

Veri zaman serisi yapısında olduğu için random split yerine chronological 80/20 train-test split kullanılmıştır. Model eğitiminde 329623 satır train ve 82406 satır test verisi kullanılmıştır. Full veri üzerinde en yüksek macro F1-score değerini `HistGradientBoostingClassifier` elde etmiştir. Bu model accuracy = 0.7795, macro precision = 0.7643, macro recall = 0.7760, macro F1 = 0.7667 ve macro OvR ROC-AUC = 0.9661 sonucuna ulaşmıştır. `RandomForestClassifier` benzer accuracy değerine sahip olsa da macro F1 değeri 0.7583 ile biraz daha düşüktür. `GradientBoostingClassifier` ise 0.7499 macro F1 ile daha düşük kalmış ve eğitim süresi 357.63 saniye olduğu için pratik açıdan daha maliyetli bulunmuştur.

## Full Classification Results

| Model                          | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC | Training Time (sec) |
| ------------------------------ | -------: | --------------: | -----------: | -------: | ------: | ------------------: |
| HistGradientBoostingClassifier |   0.7795 |          0.7643 |       0.7760 |   0.7667 |  0.9661 |               21.70 |
| RandomForestClassifier         |   0.7773 |          0.7773 |       0.7544 |   0.7583 |  0.9649 |               46.35 |
| GradientBoostingClassifier     |   0.7646 |          0.7505 |       0.7586 |   0.7499 |  0.9625 |              357.63 |
| LogisticRegression             |   0.7049 |          0.7014 |       0.6570 |   0.6573 |  0.9410 |               10.69 |
| ExtraTreesClassifier           |   0.6941 |          0.7304 |       0.6270 |   0.6223 |  0.9441 |               32.15 |

Accuracy tek başına yeterli değildir çünkü sınıf dağılımı dengeli değildir. Özellikle `Hazardous` sınıfı test verisinin yaklaşık %4.49'unu oluşturduğu için macro precision, macro recall ve macro F1-score değerlendirmeye dahil edilmiştir. Macro metrikler her sınıfa eşit ağırlık verdiği için azınlık sınıflarındaki performansı daha görünür hale getirir.

## Which Output Is Used Where

Bu projede `src/classification_experiments.py` ve `src/explainability_experiments.py` çıktıları farklı amaçlarla kullanılmıştır. `src/classification_experiments.py` ana deney dosyasıdır; model karşılaştırması, en iyi model seçimi, accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix ve sınıf dağılımı bu çıktıdan alınır. Bu nedenle raporun Results bölümünde ana performans sonucu olarak `HistGradientBoostingClassifier | macro_f1 = 0.7667 | accuracy = 0.7795` değeri kullanılmalıdır.

`src/explainability_experiments.py --enable-shap` komutu ise yeni bir model karşılaştırması yapmak için değil, seçilen modelin kararlarını açıklamak için kullanılmıştır. Bu dosya `HistGradientBoostingClassifier` modelini açıklanabilirlik amacıyla yeniden eğitir ve permutation importance, LIME-style local explanations ve SHAP çıktıları üretir. Buradaki test macro F1 = 0.7621 değeri explainability için eğitilen açıklama modelinin performans kontrolüdür; ana classification sonucu yerine yazılmamalıdır.

Kısaca raporda kullanım şu şekilde olmalıdır:

```text
Results / Classification Results:
classification_experiments.py çıktısı kullanılmalı.
Ana skor: macro_f1 = 0.7667, accuracy = 0.7795

Discussion / Explainability:
explainability_experiments.py --enable-shap çıktısı kullanılmalı.
Ana yorum: PM10, CO, DEWP, SO2, month, year, TEMP, NO2, O3 ve hour model kararlarında etkili değişkenlerdir.
```

Bu ayrım önemlidir çünkü performans değerlendirmesi ve model açıklaması aynı şey değildir. Classification çıktısı "hangi model daha iyi tahmin yaptı?" sorusuna cevap verirken, SHAP çıktısı "seçilen model neden bu tahminleri yaptı?" sorusuna cevap verir. Bu nedenle iki çıktı birbirinin alternatifi değil, raporun farklı bölümlerini tamamlayan iki ayrı kanıttır.

## Confusion Matrix Interpretation

En iyi model olan `HistGradientBoostingClassifier` için confusion matrix incelendiğinde modelin çoğunlukla komşu hava kalitesi sınıflarını karıştırdığı görülmektedir. `Good` sınıfındaki 13084 gözlemin 9859'u doğru tahmin edilmiş, 3111 gözlem ise `Moderate` olarak sınıflandırılmıştır. `Unhealthy for Sensitive Groups` sınıfında 10961 gözlemin 5612'si doğru tahmin edilmiş; 1989 gözlem `Moderate`, 3341 gözlem ise `Unhealthy` olarak tahmin edilmiştir. Bu durum, söz konusu sınıfın iki komşu risk seviyesi arasında geçiş niteliği taşımasıyla açıklanabilir.

`Hazardous` sınıfında recall yüksek çıkmıştır: 3701 gözlemin 3488'i doğru tahmin edilmiştir. Buna karşılık `Very Unhealthy` sınıfındaki bazı örnekler `Hazardous` olarak sınıflandırılmıştır. Bu hata yapısı, PM2.5 eşik değerlerine dayalı kategorilerde sınır bölgelerine yakın gözlemlerin komşu sınıflara kaymasını beklenen bir durum haline getirmektedir.

## Feature Importance

Sınıflandırma tarafında `RandomForestClassifier` üzerinden çıkarılan feature importance sonuçlarına göre en etkili değişkenler `PM10`, `CO`, `DEWP`, `NO2`, `SO2`, `TEMP`, `PRES`, `O3`, `day`, `WSPM`, `hour`, `month` ve `year` olmuştur. Burada `PM2.5` feature olarak bulunmamaktadır; çünkü hedef sınıf doğrudan PM2.5 üzerinden üretildiği için bu değişken sınıflandırma feature setinden çıkarılmıştır.

Regresyon tarafında permutation importance sonuçları, t+1 ufkunda en etkili değişkenin mevcut `PM2.5` değeri olduğunu göstermektedir. Bu beklenen bir bulgudur çünkü kısa vadeli PM2.5 tahmininde mevcut kirlilik seviyesi güçlü bir otokorelasyon bilgisi taşır. Daha uzun ufuklarda `day`, `DEWP`, `PRES`, `month`, `TEMP` ve `WSPM` gibi meteorolojik ve zamansal değişkenlerin etkisi artmaktadır.

## Regression Summary

Regresyon deneylerinde 1, 8 ve 24 saatlik tahmin ufukları için Linear Regression, Decision Tree Regressor, Random Forest Regressor, SVR ve Gradient Boosting Regressor modelleri denenmiştir. Full veri sonuçlarına göre her üç ufukta da en iyi model `Random Forest Regressor` olmuştur. Baseline sonuçlarda t+1 için RMSE = 20.10 ve R2 = 0.9441, t+8 için RMSE = 44.67 ve R2 = 0.7237, t+24 için RMSE = 47.82 ve R2 = 0.6834 elde edilmiştir.

Feature selection sonrası en iyi model yine `Random Forest Regressor` olarak kalmıştır; ancak RMSE değerleri t+1, t+8 ve t+24 için sırasıyla 0.195, 3.073 ve 2.859 artmıştır. Bu nedenle mevcut seçilen 12 feature ile model daha sade hale gelse de performans açısından baseline feature set daha başarılıdır. Raporda bu durum "feature selection yorumunda" performans-yorumlanabilirlik dengesi olarak açıklanabilir.

## Cross-Validation, LOSO, and Overfitting Checks

`validation_experiments.py` dosyası cross validation, Leave-One-Station-Out ve underfitting/overfitting analizleri için eklenmiştir. Full veri üzerinde 5-fold TimeSeriesSplit çalıştırılmıştır. Sınıflandırma tarafında `HistGradientBoostingClassifier` kullanılmış ve fold bazında macro F1 değerleri 0.6308, 0.6999, 0.6789, 0.7142 ve 0.7703 olarak bulunmuştur. Son fold'da performansın artması, train verisinin daha geniş zaman aralığını kapsamasıyla açıklanabilir.

Sınıflandırma overfitting kontrolünde train macro F1 = 0.7894, test macro F1 = 0.7653 bulunmuştur. Train-test farkı düşük olduğu için modelin belirgin şekilde overfit olduğu söylenemez. Test ROC-AUC = 0.9650 olduğundan sınıflar arası ayrım gücü yüksektir.

Regresyon tarafında full TimeSeriesSplit sonuçlarında RMSE değerleri 29.37, 18.83, 15.08, 22.70 ve 20.06 olarak bulunmuştur. Overfitting kontrolünde train RMSE = 15.23, test RMSE = 18.95 ve test R2 = 0.9484 elde edilmiştir. Train performansının test performansından daha iyi olması beklenen bir durumdur; fark çok aşırı olmadığı için modelin tamamen ezberlediği söylenemez, fakat Random Forest modelinin kapasitesi nedeniyle overfitting riski raporda belirtilmelidir.

LOSO sonuçları istasyon bazlı genellenebilirliği göstermektedir. Sınıflandırmada held-out istasyonlara göre macro F1 değerleri yaklaşık 0.7342 ile 0.7885 arasında değişmiştir. Regresyonda held-out istasyonlara göre RMSE değerleri yaklaşık 17.54 ile 20.81 arasında kalmıştır. Bu sonuçlar modelin yalnızca belirli bir istasyona ezberlenmediğini, farklı istasyonlarda da makul performans verdiğini göstermektedir.

Full validasyon koşusu için kullanılan komut:

```powershell
python src/validation_experiments.py --output-dir results/validation --cv-splits 5 --loso-max-train-rows 120000
```

Tam LOSO deneyinde eğitim süresini sınırlamamak için şu komut kullanılabilir; ancak bu belirgin şekilde daha uzun sürebilir:

```powershell
python src/validation_experiments.py --output-dir results/validation_full --cv-splits 5 --loso-max-train-rows 0
```

## Data Leakage Explanation

Data leakage, modelin eğitim aşamasında normalde tahmin sırasında sahip olamayacağı bilgiyi görmesi durumudur. Bu projede sınıflandırma etiketleri PM2.5 değerinin eşiklere göre kategorilere ayrılmasıyla üretildiği için `PM2.5` değişkeni sınıflandırma modeline feature olarak verilirse model hedefin cevap anahtarını doğrudan görmüş olur. Bu nedenle `PM2.5`, `air_quality_class` ve `air_quality_label` sütunları feature setinden çıkarılmıştır.

Regresyon tarafında ise hedef değişken gelecek zaman adımındaki PM2.5 değeridir. Mevcut andaki PM2.5 değeri geçmiş/mevcut gözlem olarak kullanılabildiği için t+1, t+8 ve t+24 tahminlerinde anlamlı bir feature olarak kalabilir. Burada leakage riskini azaltan temel karar, random split yerine chronological split kullanılmasıdır; böylece gelecek gözlemler train setine karışmamıştır.

## Explainability

Bu çalışmada açıklanabilirlik için feature importance, permutation importance, SHAP ve LIME-style local surrogate açıklamaları kullanılmıştır. Tree-based modellerde feature importance değişkenlerin bölünme kararlarındaki katkısını gösterirken, permutation importance bir feature karıştırıldığında model performansının ne kadar bozulduğunu ölçer. SHAP, Shapley value yaklaşımına dayalı olarak her değişkenin model çıktısını hangi yönde ve ne kadar etkilediğini hesaplar; bu nedenle hem global feature importance hem de tekil tahmin açıklamaları için kullanılabilir. LIME-style local surrogate yaklaşımı ise tekil bir gözlem etrafında sentetik komşu örnekler üretir, ana modelin bu komşular için verdiği olasılıkları alır ve bu yerel bölgede daha basit/doğrusal bir surrogate model eğiterek feature katkılarını açıklar.

Classification explainability çıktıları `results/explainability` klasörüne kaydedilmiştir. Açıklanan model `HistGradientBoostingClassifier` olup 120000 train örneğiyle eğitilmiş ve test macro F1 = 0.7621 elde etmiştir. Global permutation importance sonuçlarına göre en etkili değişkenler `PM10`, `CO`, `DEWP`, `TEMP`, `month`, `O3`, `SO2`, `NO2`, `hour` ve `WSPM` olmuştur. SHAP global importance sonuçlarına göre en etkili değişkenler `PM10`, `CO`, `DEWP`, `SO2`, `month`, `year`, `TEMP`, `NO2`, `O3` ve `hour` olmuştur. Bu bulgu, PM2.5 sınıf tahmininde diğer partikül/kirletici ölçümlerinin ve meteorolojik değişkenlerin güçlü açıklayıcı rol oynadığını göstermektedir.

Rapor için kullanılabilecek explainability dosyaları:

```text
results/explainability/classification_permutation_importance.csv
results/explainability/classification_permutation_importance.png
results/explainability/shap_global_importance.csv
results/explainability/shap_global_importance.png
results/explainability/shap_class_importance.csv
results/explainability/shap_local_explanations.csv
results/explainability/shap_local_explanation_1.png
results/explainability/lime_style_local_explanations.csv
results/explainability/local_explanation_1.png
results/explainability/local_explanation_2.png
results/explainability/local_explanation_3.png
results/explainability/local_explanation_4.png
results/explainability/local_explanation_5.png
results/explainability/local_explanation_6.png
```

SHAP çıktıları `--enable-shap` seçeneğiyle üretilmiştir. Koşuda 100 background satırı ve 200 test satırı açıklanmış, global SHAP importance, sınıf bazlı SHAP importance ve tekil örnek açıklama grafikleri oluşturulmuştur. SHAP grafikleri raporda permutation importance sonuçlarını desteklemek için kullanılabilir; LIME-style açıklamalar ise tekil gözlemler üzerinde model davranışını ikinci bir yerel açıklama yaklaşımıyla doğrulamak için sunulabilir.

## Literature Review

PM2.5 ve hava kalitesi tahmini literatüründe klasik regresyon modellerinden ensemble öğrenme yöntemlerine ve derin öğrenme yaklaşımlarına uzanan geniş bir yöntem ailesi kullanılmaktadır. Bu çalışmalarda meteorolojik değişkenler, zaman değişkenleri, istasyon bilgisi ve önceki kirletici seviyeleri sık kullanılan feature gruplarıdır. Aşağıdaki çalışmalar raporun literature review bölümünde kullanılabilir:

1. Zhang et al. tarafından yayımlanan Beijing Multi-Site Air Quality veri seti, Pekin'deki 12 istasyondan saatlik hava kirletici ve meteorolojik gözlemler içerdiği için bu projenin veri kaynağıyla doğrudan ilişkilidir. Kaynak: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
2. Hu et al. (2017), AOD, meteorolojik alanlar ve arazi kullanımı değişkenleriyle Random Forest kullanarak günlük PM2.5 tahmini yapmış ve cross-validation R2 = 0.80 raporlamıştır. Kaynak: https://pubmed.ncbi.nlm.nih.gov/28534414/
3. Huang et al. (2018), North China Plain bölgesi için yüksek çözünürlüklü PM2.5 konsantrasyonlarını Random Forest ile tahmin etmiş ve uzaktan algılama ile meteorolojik değişkenlerin önemini göstermiştir. Kaynak: https://pubmed.ncbi.nlm.nih.gov/30025341/
4. Karimian et al. (2019), PM2.5 kütle konsantrasyonu tahmini için farklı machine learning yaklaşımlarını karşılaştırmış; temporal dependency bilgisinin hava kirliliği tahmininde kritik olduğunu vurgulamıştır. Kaynak: https://doi.org/10.4209/aaqr.2018.12.0450
5. Zhao et al. (2020), Beijing-Tianjin-Hebei bölgesinde yüksek mekansal çözünürlükte günlük PM2.5 tahmini için Random Forest modeli kullanmıştır. Kaynak: https://pubmed.ncbi.nlm.nih.gov/31785527/
6. Kim et al. (2023), weighted Bi-LSTM ve Random Forest feature importance tabanlı feature selection ile PM2.5 tahmini yapmış; geçmiş 24 saatlik bilginin kısa vadeli tahminlerde etkili olduğunu göstermiştir. Kaynak: https://www.mdpi.com/2073-4433/14/6/968
7. Korea PM2.5 forecast çalışması (2023), LSTM modelini iki günlük PM2.5 forecast görevi için değerlendirmiş ve deep learning modellerinin operasyonel hava kalitesi tahmin sistemlerinde kullanılabileceğini göstermiştir. Kaynak: https://link.springer.com/article/10.1007/s13143-022-00293-2
8. Chen et al. (2023), CNN-RF ensemble framework önererek CNN ile feature extraction ve Random Forest ile regresyon yeteneğini birleştirmiştir. Kaynak: https://www.mdpi.com/2158912
9. Bai et al. (2024), CNN-LSTM tabanlı bir modelle PM2.5 konsantrasyon tahmini yapmış ve hybrid deep learning mimarilerinin zamansal örüntüleri yakalamadaki potansiyelini göstermiştir. Kaynak: https://pubmed.ncbi.nlm.nih.gov/39131620/
10. AQI kategorileri, continuous pollutant concentration tahminini sağlık riski açısından yorumlanabilir sınıflara dönüştürmek için kullanılır. Bu nedenle projede regresyon çıktısına ek olarak sınıflandırma görevi oluşturulması karar destek açısından anlamlıdır. Kaynak: https://www.airnow.gov/aqi/aqi-basics/

Bu literatür doğrultusunda projenin iki yönlü tasarımı uygundur: regresyon modeli PM2.5 değerini doğrudan tahmin ederken, sınıflandırma modeli bu tahmini sağlık etkisi kategorilerine bağlayan daha yorumlanabilir bir problem tanımı sunmaktadır.
