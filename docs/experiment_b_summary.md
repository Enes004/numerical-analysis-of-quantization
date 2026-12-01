# Experiment B — Scale Optimization

18 YOLO26n koşulunun tamamında Grid Search, üç başlangıçlı GD ve üç başlangıçlı Adam, arama sırasında MaxAbs'tan daha düşük MSE gördü. Son adımı esas aldığımızda seçilen GD koşusu üç koşulda MaxAbs'ın gerisinde kaldı. Adam'ın 8-bit ve 0.25 başlangıçlı dokuz koşusunun tamamı çok yüksek kayıpla bitti.

## Deney kapsamı

Üç yerel YOLO26n 640 px FP32 ONNX dosyasının boyutu ve SHA-256 değeri ortak extractor ile doğrulandı. Her training seed (0, 1, 2) için ilk, orta ve son Conv tensörleri config'deki adı, shape'i ve graf sırası ile eşleştirildi. Tensör boyutları sırasıyla 432, 512 ve 240. Her tensör ortak FP64 quantizer ile 4 ve 8 bitte değerlendirildi. B'nin 18 MaxAbs ölçeği ve MSE değeri A2 CSV'siyle birebir eşleşti.

## Kayıp, gradyan ve sınırlar

- $Q=2^{b-1}-1$, $q_i(s)=\mathrm{clip}(\mathrm{rint}(w_i/s),-Q,Q)$ ve $\hat w_i=sq_i(s)$. `rint` tam yarıda çift tam sayıyı seçer.
- $s_0=\max_i |w_i|/Q$. Bütün ağırlıklar sıfırsa ortak quantizer pozitif fallback ölçeği $1$ verir. $s=s_0e^t$ ölçeği pozitif tutar. Güncellemeden sonra $t$ değerini $[\log 0.05,\log 1.50]$ aralığına çektik.
- $J(s)=\frac1n\sum_i(sq_i-w_i)^2$. Kodların sabit kaldığı bir aralıkta $dJ/ds=\frac2n\sum_i(sq_i-w_i)q_i$. Zincir kuralında $ds/dt=s$ olduğu için $dJ/dt=\frac2n\sum_i(sq_i-w_i)sq_i$.
- $J(s_0)>0$ iken $L(t)=J(s_0e^t)/J(s_0)$ ve $dL/dt=(dJ/dt)/J(s_0)$. Pozitif sabitle bölmek optimumun yerini korur. $J(s_0)=0$ ise kare hatanın alt sınırına zaten ulaşıldı. MaxAbs döndürülür ve güncelleme yapılmaz. CSV gösteriminde tam rekonstrüksiyon için normalize kayıp $0$, yüzdelik iyileşme `NaN` kabul edilir. Sıfır paydayla pozitif bir kayıp değerlendirilirse oran da `NaN` olur.
- $w_i/s$ yarım tam sayıdan geçtiğinde seçilen kod değişebilir. İzin verilen iki komşu kodun rekonstrüksiyonları eşikte aynı kare hatayı verir, bu yüzden $J$ süreklidir. İki taraftaki türevler genelde farklıdır. Kod bir clipping eşiğinin her iki tarafında aynı kalırsa o elemanın loss türevi de aynı dalda kalır. Analitik hesap tam eşikte `rint` tarafından seçilen dalı kullanır. Her güncellemeden önce kodlar yeniden hesaplanır.

GD adımı $t_{k+1}=\mathrm{clip}(t_k-\eta g_k)$, burada $g_k=dL/dt$. Adam için $m_k=\beta_1m_{k-1}+(1-\beta_1)g_k$ ve $v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2$. $m_0=v_0=0$ ve $k=1$ ile başlıyoruz. Başlangıç yanlılığını $\hat m_k=m_k/(1-\beta_1^k)$ ve $\hat v_k=v_k/(1-\beta_2^k)$ ile düzeltiyoruz. $t_{k+1}=\mathrm{clip}(t_k-\eta\hat m_k/(\sqrt{\hat v_k}+\epsilon))$. Config'deki $\beta_1=0.9$, $\beta_2=0.999$ ve $\epsilon=10^{-8}$ kullanıldı.

Grid Search, $[0.05s_0,1.50s_0]$ aralığında lineer ve iki ucu dahil 201 ölçek dener. Ölçekler arasındaki açıklık $0.00725s_0$. Sonuç, taranan adaylar arasındaki en küçük MSE'dir. Sürekli aralıktaki global minimum için garanti vermez. GD ve Adam'da da eşik geçişleri, yerel minimumlar ve sınırlara projeksiyon nedeniyle monoton azalma veya global optimum garantisi yoktur.

## Sentetik pilot ve learning rate

Önce pilot çalıştırıldı ve LR değerleri diske yazıldı. Gerçek koşular bu dosyayı okuyarak çalıştı. Pilot 3 dağılım × 3 sentetik RNG seed × 3 büyüklük çarpanı ile bit başına 27 tensör kullandı. Uniform, Laplace ve dört uç değer eklenmiş Gaussian dağılımları kullanıldı. RNG seed'leri 353, 354, 355 ve örnek sayıları sırasıyla 240, 512, 2048. Aynı çekilişe $0.01$, $1$ ve $100$ çarpanları uygulandı. Pilot MaxAbs MSE değerleri $4.94\times10^{-10}$ ile $3.40\times10^3$ arasındaydı. Başlangıçta clipping oranı $0.25s_0$ için %0.20–76.76, $0.65s_0$ için %0.10–34.58 ve $s_0$ için %0 oldu.

Her adayda aynı üç başlangıç ve 100 güncelleme kullanıldı. Seçim puanı, her tensörde üç başlangıcın ve tüm gözlemlerin en küçük $J/J(s_0)$ değerinin 27 tensör üzerindeki ortalamasıydı. Bu puan kayıtlı en iyi ölçeğin nasıl seçildiğiyle uyumlu. Son adım kayıpları, MaxAbs'tan kötü biten başlangıçlar, başlangıç ve tüm adımların mutlak gradyan özetleri ve projeksiyon sayıları ayrıca kaydedildi. Eşitlikte küçük LR seçildi. Gerçek koşul LR değerleri yalnızca normalize pilot seçiminden geldi.

| Bit | Yöntem | Seçilen LR | Normalize pilot puanı | Config içindeki en iyi LR ve puanı | Ham pilotun en iyi LR ve puanı |
|---|---|---:|---:|---|---|
| 4 | GD | 0.03 | 0.749939 | 0.01 · 0.751469 | 0.0001 · 0.815714 |
| 4 | Adam | 0.05 | 0.748928 | 0.05 · 0.748928 | 0.05 · 0.748928 |
| 8 | GD | 0.0003 | 0.969585 | 0.01 · 0.996614 | 0.003 · 0.989848 |
| 8 | Adam | 0.005 | 0.969325 | 0.005 · 0.969325 | 0.01 · 0.967441 |

Config'deki GD adayları 0.01, 0.1, 1 ve 10'du. Bunlar 8-bit pilotta gereken daha küçük adımları hiç denemiyordu. 4 bitte, genişletilen aralık 0.01 ile 0.1 arasındaki 0.03'ü buldu ve puan daha az değişti. Adam'ın config adayları 0.005, 0.02 ve 0.05'ti. Genişletilmiş tarama normalize Adam'da seçimi değiştirmedi. Ham 8-bit Adam pilotu daha iyi bir en-iyi-adım puanı verdi. Bu nedenle pilot, normalizasyonun Adam'ı sistematik olarak iyileştirdiğini göstermiyor.

### Ham MSE ile normalize MSE neden farklı davranıyor?

Bir tensörü $a$ ile çarparsak $s_0$ da $a$ ile çarpılır. Aynı $t$ için kodlar aynı kalır ve ham MSE ile ham gradyan $a^2$ ile değişir. Ham GD'de aynı LR bu yüzden farklı tensörlerde çok küçük veya çok büyük bir adım üretebilir. Normalize kayıpta bu çarpan gider. Öte yandan, clipping varken $J(s_0)$ küçükse normalize gradyan çok büyük olabilir. Pilot başlangıçlarında mutlak gradyan ölçümleri şöyleydi.

| Bit | Ham min / medyan / maks | Normalize min / medyan / maks |
|---|---|---|
| 4 | $7.95\times10^{-8}$ / $0.0903$ / $9.03\times10^3$ | $0.131$ / $2.47$ / $89.8$ |
| 8 | $7.17\times10^{-9}$ / $0.0802$ / $9.34\times10^3$ | $2.25$ / $452$ / $2.95\times10^4$ |

8 bit ve GD için eski LR olan 1, ham pilotta 8.100 adımın 2.548'ini, normalize pilotta 7.647'sini sınıra taşıdı. Seçilen 0.0003 ile normalize pilotta sayı 2.100'e düştü. Üç başlangıç boyunca ortalama son $J/J(s_0)$, ham GD pilot kazananında 2.455,53, normalize GD pilot kazananında 1,32 oldu. Normalizasyonun yanında LR'yi küçültmek gerekti.

Adam'da pozitif bir çarpan moment oranından büyük ölçüde gider. Ham ve normalize adımlar arasında kalan fark, $\epsilon$ sabitinin ölçeklenmemesi ve farklı adımların farklı rounding bölgelerine gidebilmesidir. Ayrıca büyük clipping gradyanlarından sonra geçmiş momentler küçük yerel gradyana hemen uyum sağlayamaz. Pilot, küçük LR'nin daha iyi bir en-iyi-adım puanı verebildiğini, fakat uzak başlangıçlara 100 adımın yetmeyebildiğini gösterdi. Normalize 8-bit Adam pilotunda seçilen LR ile 81 başlangıcın 57'si MaxAbs'tan kötü bitti.

### Eski prototipte görülen sorunlar

Arşivdeki notebook, ham $dJ/dt$ ile ilerliyordu. Yalnızca pilotun skorunu MaxAbs'a bölüyordu. Pilot bir tane 512 elemanlı, uç değerli Gaussian tensörüne dayanıyordu. Ayrıca LR'yi son adımların ortalamasına göre seçerken gerçek koşul tablosunda görülen en iyi adımı öne çıkarıyordu. Arşivdeki GD ve Adam fonksiyonları aynı ONNX ağırlıklarıyla yeniden çalıştırıldı. 108 tekil koşudaki en iyi ve son MSE değerleri eski CSV ile $10^{-9}$ göreli toleransta eşleşti.

Eski GD'de 54 başlangıcın 36'sı MaxAbs'tan kötü bitti. En kötü son MSE, MaxAbs'ın yaklaşık 13.422 katıydı. Eski Adam'da 54 başlangıcın 24'ü MaxAbs'tan kötü bitti ve en kötü oran yaklaşık 36,44'tü. Yeni Adam'da kötü son adım sayısı 20'ye düştü ama en kötü tekil sonuç büyüdü. Yeni 8-bit Adam'ın 0.25 başlangıcından çıkan dokuz koşuda da son kayıp MaxAbs'ın 631,76–10.483,07 katıydı. Bu dokuz koşunun hiçbirinde sınır projeksiyonu yoktu. Başlangıçtaki ağır clipping ve küçük LR ile 100 adımda alınabilen yol bu başarısızlıkla tutarlı.

## YOLO sonuçları

Her hücre MaxAbs'a göre MSE azalmasını yüzde olarak gösterir. Ortalama ve örneklem standart sapması ($ddof=1$) aynı katman ve bit için üç training seed üzerinden hesaplandı. GD ve Adam için üç başlangıçta görülen en iyi ölçek kullanıldı.

| Katman | Bit | Grid Search | GD | Adam |
|---|---:|---:|---:|---:|
| İlk | 4 | 26.23 ± 1.22 | 26.24 ± 1.21 | 26.24 ± 1.21 |
| Orta | 4 | 29.71 ± 8.45 | 29.72 ± 8.44 | 29.72 ± 8.44 |
| Son | 4 | 20.83 ± 2.91 | 20.86 ± 2.90 | 20.87 ± 2.91 |
| İlk | 8 | 4.64 ± 7.22 | 5.00 ± 8.28 | 5.01 ± 8.26 |
| Orta | 8 | 1.58 ± 2.27 | 1.63 ± 1.34 | 2.15 ± 1.84 |
| Son | 8 | 6.37 ± 5.19 | 10.13 ± 3.91 | 8.26 ± 1.36 |

- Grid Search 18/18 koşulda MaxAbs'tan iyi bir aday buldu. Son taranan aday $1.50s_0$ ve 18/18 koşulda MaxAbs'tan kötü. Yöntem döndürdüğü ölçeği en düşük aday kaybından seçiyor.
- GD 18/18 koşulda MaxAbs'ı geçti ve 14/18 koşulda Grid Search'ten düşük MSE buldu. 54 tekil başlangıcın 9'u MaxAbs'ı geçemedi, 17'si MaxAbs'tan kötü bitti. Üç başlangıcın en iyi ölçeğini veren koşunun son adımı 8-bit seed 0 son, seed 2 ilk ve seed 2 son katmanlarda kötüydü. Bu üç son kayıp sırasıyla MaxAbs'ın 1,14, 1,05 ve 1,04 katıydı.
- Adam 18/18 koşulda MaxAbs'ı geçti ve 16/18 koşulda Grid Search'ten düşük MSE buldu. 54 tekil başlangıcın 18'i MaxAbs'ı geçemedi, 20'si MaxAbs'tan kötü bitti. Bu 20 koşul, 8 bitte 0.25 ve 0.65 başlangıçlı 18 koşunun tamamı ve 4 bitte seed 0 ile 2'nin son katmanındaki 0.25 başlangıçlarıydı. En kötü sonuç seed 2, son katman, 8 bit, başlangıç 0.25. Üç başlangıcın en iyi ölçeğini veren koşunun son adımı ise 18/18 durumda MaxAbs'ın altındaydı.
- GD'nin MaxAbs'tan kötü biten 17 başlangıcı arasında 8-bit ilk katmanda seed 1 (0.25, 0.65) ve seed 2 (üçü de), orta katmanda seed 1 (0.65), son katmanda seed 0 ve 2 (üçü de) ve seed 1 (0.25, 0.65) vardı. Kalan üçü 4-bit son katmanda seed 0 (0.25) ve seed 2 (0.25, 0.65).

YOLO'da başlangıç gradyanlarının mutlak değer medyanı, 4 bitte ham ve normalize objective için sırasıyla 0,0151 ve 3,02, 8 bitte 0,0125 ve 871 oldu. Seçilen LR ile GD, 4 bitte 3 ve 8 bitte 408 adımda sınıra projekte edildi. Adam'da projeksiyon görülmedi. Her adımın işaretli gradyanı yakınsama CSV'sinde yer alıyor.

## Metrikler, bütçe ve dosyalar

$e=\hat w-w$, MSE $=\mathrm{mean}(e^2)$, MAE $=\mathrm{mean}(|e|)$, RMSE $=\sqrt{\mathrm{MSE}}$, Relative L2 $=\|e\|_2/\|w\|_2$ ve SQNR $=10\log_{10}(\|w\|_2^2/\|e\|_2^2)$ dB. Clipped-code rate, $|\mathrm{rint}(w_i/s)|>Q$ olan elemanların oranı. MSE iyileşmesi $100(1-J/J(s_0))$. Ham MSE ile normalize kayıp, en iyi ve son ölçek için ayrı kaydedildi. MAE, RMSE, Relative L2, SQNR ve clipping metrikleri seçilen en iyi ölçekte hesaplandı. MaxAbs satırı referans metriklerini içeriyor.

| Yöntem | Arama objective değerlendirmesi | Gradyan değerlendirmesi | Güncelleme |
|---|---:|---:|---:|
| MaxAbs | 0 | 0 | 0 |
| Grid Search | 201 | 0 | 0 |
| GD veya Adam, tek başlangıç | 101 | 100 | 100 |
| GD veya Adam, üç başlangıç | 303 | 300 | 300 |

Her koşulda ayrıca tek bir MaxAbs objective değerlendirmesi ortak kullanıldı. GD ve Adam'da 100 adımda loss ve gradyan aynı kodlardan hesaplanıyor. 101. loss değerlendirmesi son güncellemeden sonra yapılıyor. Zamanlar optimizasyon çağrılarını kapsıyor. MaxAbs süresi scale ve baseline MSE hesabını, üç başlangıçlı süre üç çağrının toplamını gösteriyor. Model I/O, CSV, grafik ve son metrik hesabı ölçüm dışında. İlk CLI koşusunda tek koşul başına yaklaşık süreler MaxAbs 0,04 ms, Grid 3,6 ms, GD 7,5 ms ve Adam 7,9 ms idi. GD ve Adam daha fazla objective değerlendirmesi yapıyor. Bu süreler tek makinedeki ölçümler.

Tensör boyutu $n$, aday sayısı $K$, başlangıç sayısı $R$ ve güncelleme sayısı $T$ olsun. MaxAbs ve bir objective değerlendirmesi $O(n)$ zaman ve $O(n)$ çalışma belleği kullanır. Grid toplam $O(Kn)$ zaman, geçmiş dahil $O(n+K)$ bellek kullanır. GD ve Adam toplam $O(R(T+1)n)$ zaman, tüm geçmişler dahil $O(n+R(T+1))$ bellek kullanır. Adam iki skaler moment taşır. Pilot, her bit ve yöntem için tensör ve LR kombinasyonları üzerinden aynı koşuları iki objective türüyle tekrarlar.

- [optimization.csv](../results/optimization.csv) 180 satır içerir. `single` MaxAbs ve Grid'i, `start` bağımsız başlangıçları, `multi` GD ve Adam'ın üç başlangıçlı seçimini gösterir. `multi` satırındaki final, en iyi ölçeği veren başlangıcın 100. güncellemesinden sonradır. Grid satırındaki final, son taranan adaydır. Her iki yöntemde döndürülen ölçek `best_scale` alanındadır.
- [optimization_summary.csv](../results/optimization_summary.csv) üç seed için 60 grup ortalaması ve örneklem standart sapması içerir.
- [convergence.csv](../results/convergence.csv) 14.544 kayıt içerir. Her başlangıcın ham ve normalize adım gradyanı, loss ve best-so-far kaydı burada. Grid için adım numarası aday sırası.
- [pilot_config.json](../results/pilot_config.json) pilot verisinin tarifini, adayları, seçimi ve hassasiyet ölçümlerini içerir.
- [Karşılaştırma](../results/figures/optimization_comparison.png) · [Yakınsama](../results/figures/convergence_comparison.png) · [Grid objective](../results/figures/objective_function.png) · [Pilot LR hassasiyeti](../results/figures/pilot_lr_sensitivity.png)

## Yeniden çalıştırma ve doğrulama

```bash
python -m src.experiments --pilot-only
python -m src.experiments --yolo-only
MPLBACKEND=Agg python -m src.plots_b
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

43 test geçti. 24 mevcut test ve 19 B testi çalıştı. B testleri, iki bit genişliğinde kod bölgesini aşmayan merkezi sonlu farkı, Adam'ın ilk iki moment düzeltmesini, üç başlangıç için scale sınırları ve pozitifliği, tekrar üretilebilirliği, genlik normalizasyonunu, sıfır tensörü ve tam rekonstrüksiyonu, ties-to-even ve clipping eşiğini, 201 grid adayını kontrol etti. Ortamın otomatik pytest eklenti keşfi, ROS `launch_testing` eklentisinin eksik `yaml` bağımlılığında durduğu için eklenti keşfi kapatıldı.

İkinci çalıştırmada pilot JSON'u ve yakınsama CSV'si birebir eşleşti. Sonuç ve özet CSV'lerinde yalnızca ölçülen süreler değişti. 14.544 adımın objektifi ortak quantizer ile yeniden hesaplandı. 180 sonuç satırının metrikleri ve değerlendirme sayıları, 60 grubun ortalaması ve örneklem standart sapması ve dört PNG doğrulandı. Notebook biçimi doğrulandı ve dört kod hücresi sırayla çalıştırıldı. Jupyter'ın tam çekirdek yürütmesi ortamdaki soket kısıtı yüzünden başlamadı.

Eski B notebook'u, checkpoint'i, CSV'leri, pilot JSON'u ve üç figürü [yerel yedekte](../backups/experiment_b_before_rewrite/) duruyor. A1, A2 ve ortak dosyaların başlangıç SHA-256 değerleriyle son değerleri eşleşti. Mertcan için bu incelemede doğrulanmış bir A1/A2 kod veya sonuç sorunu bulunmadı.
