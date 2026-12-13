# Connect 4 — Pekiştirmeli Öğrenme Algoritmaları Karşılaştırması ve Double DQN Ajanı

Hazır RL kütüphanesi kullanılmadan sıfırdan geliştirilen ortak bir Connect 4 (`6×7`) ortamında beş pekiştirmeli öğrenme algoritmasının (**Double DQN**, **Deep SARSA**, **DQN**, **MC On-policy**, **MC Off-policy**) karşılaştırılması ve seçilen **Double DQN** ajanının 1 milyon bölümlük ölçekleme çalışması.

> **Proje Türü ve Katkım:** Bu çalışma Pekiştirmeli Öğrenme dersi kapsamında ekip projesi olarak geliştirilmiştir. Projede tüm algoritmaların ortak değerlendirme testleri, ikili lig maçları, Minimax referans kıyaslamaları ve sonuç analizlerinden oluşan karşılaştırma sürecinden (`notebooks/Connect4_Karsilastirma.ipynb`) sorumluydum.

## Teknik Mimari ve Ortak Altyapı
* **Ortak Ortam ve Yardımcı Sınıflar (`notebooks/base.ipynb`):** Yalnızca NumPy ve Matplotlib kullanılarak sıfırdan yazılmış `Connect4Env` (`6×7` tahta, 84 boyutlu iki düzlemli durum kodlaması, geçersiz sütun maskelemesi, `γ = 0.99`), `MLP` (ReLU + Adam + Huber/MSE kaybı + hard/soft target update), `ReplayBuffer`, `NStepBuffer`, `QTable` ve standart `policy_fn(state, valid) -> sütun` arayüzü.
* **Double DQN İki Aşamalı Ölçekleme:**
  * *Aşama 1 (200 bin bölüm, CPU/NumPy):* Kolaydan zora rakip müfredatı (random → heuristic → %20 random / %40 heuristic / %40 self-play), sağ-sol ayna veri artırımı ve yumuşak hedef güncellemesi (`τ = 0.005`) ile ön eğitim yapıldı *(Aşama 1 betiği ekip arşivinde tutulduğundan depoda yalnızca nihai Aşama 2 devam eğitimi yer almaktadır)*.
  * *Aşama 2 (+1 milyon bölüm, GPU/PyTorch — `notebooks/Double_DQN.ipynb`):* Aşama 1'in en iyi ağırlıklarından (`best.npz`) devam edilerek 256 paralel oyun ve potansiyel tabanlı ödül şekillendirme (`Φ(s) = 0.05·açık3lü_ajan − 0.05·açık3lü_rakip`) ile eğitim tamamlandı.
* **Fiziksel Robot Entegrasyonu:** Seçilen Double DQN ağırlığı (`best.npz`, ~700 KB) PC tarafında `MLP.load` ile yüklenip USB seri port üzerinden Raspberry Pi Pico kontrolcüsüne sütun komutu gönderilecek şekilde tasarlanmıştır *(donanım/seri haberleşme betikleri ayrı ekip modülü olarak yürütüldüğünden bu depoda yalnızca RL model ve karşılaştırma katmanı yer almaktadır)*.

## Ortak Test ve Lig Sonuçları
Tüm ajanlar aynı tohum (`SEED = 2024`) ve açgözlü politika (`ε = 0`) ile **1.000 random** ve **1.000 heuristic** oyunda test edildi; ayrıca her ikili arasında ilk iki hamlesi rastgele **200 maçlık lig** oynandı. Detaylı grafikler ve çıktı tabloları `notebooks/Connect4_Karsilastirma.ipynb` içerisinde yer almaktadır.

| Ajan | Mimari / Boyut | Eğitim Bütçesi | vs Random (K%) | vs Heuristic (K%) | RL Ligi Ort. (K%) |
|---|---|---|---:|---:|---:|
| **Double DQN** | MLP 84-256-256-7 (89K param) | 1,2M bölüm (müfredat + self-play) | **98,9%** | **85,1%** | **89%** |
| **Deep SARSA** | MLP 84-128-64-7 (20K param) | 100K bölüm (random) | 94,0% | 15,3% | 65% |
| **MC On-policy** | Q-Tablo (544K durum, %55,1 kapsama) | 100K bölüm (random) | 79,0% | 20,0% | 35% |
| **DQN** | MLP 84-128-128-7 (28K param) | 10K bölüm (random) | 63,5% | 8,3% | 36% |
| **MC Off-policy** | Q-Tablo (431K durum, %56,8 kapsama) | 100K bölüm (random) | 59,1% | 4,0% | 25% |
| *Rastgele (Ref.)* | — | — | 49,8% | 3,1% | — |

## Metodolojik Notlar ve Sınırlar
* **Eşit Bütçe Notu:** Eşit bütçeli ilk aşama (10 bin bölüm, random rakip) testinde Deep SARSA (%95,0) öndeyken, tabular yöntemler `4,5 × 10¹²` konumluk durum uzayında genelleme yapamadığı için (~%55–57 kapsama) ölçekleme bütçesi off-policy replay avantajına sahip Double DQN'e ayrılmıştır. Her kaydedilmiş koşunun birebir hiperparametreleri ilgili sonuç arşivindeki `hparams.json` dosyasında yer almaktadır.
* **Arama Tabanlı Tavan:** Referans olarak eklenen 2 hamle derinlikli Minimax (RL değildir, robotta kullanılmamıştır) Double DQN'i %91 oranında yenmektedir; daha güçlü rakiplerle self-play ve ödül şekillendirme ablasyonu sonraki geliştirme adımları olarak belirlenmiştir.

## Eğitilmiş Modeller ve Sonuç Arşivleri (Releases)
Q-tablo (`.pkl`) ve 1 milyon bölümlük eğitim geçmişi (`history.json`) dosyaları boyut sınırları nedeniyle depo içine değil **GitHub Releases** bölümüne eklenmiştir:
* Tüm 5 ajanın ağırlık, eğitim grafiği ve değerlendirme arşivlerine buradan ulaşabilirsiniz: https://github.com/mehmetbarankaya/connect4-rl-benchmark/releases/tag/v1.0
## Klasör Yapısı
* `notebooks/base.ipynb`: Ortak `Connect4Env` ve sıfırdan NumPy RL bileşenleri.
* `notebooks/Double_DQN.ipynb`: Double DQN GPU devam eğitimi ve çıktıları.
* `notebooks/Connect4_Karsilastirma.ipynb`: 5 ajan + Minimax referanslı ortak test, lig ve görselleştirmeler.
* `notebooks/`: Diğer algoritmaların eğitim notebook'ları (`03_DQN.ipynb`, `05_Deep_SARSA.ipynb`, `08_MC_On-policy.ipynb`, `09_MC_Off-policy.ipynb`).
* `requirements.txt`: Gerekli Python kütüphaneleri.

## Kurulum ve Karşılaştırmayı Tekrar Çalıştırma
```bash
git clone https://github.com/mehmetbarankaya/connect4-rl-benchmark.git
cd connect4-rl-benchmark
pip install -r requirements.txt
```
Karşılaştırma notebook'unu (`notebooks/Connect4_Karsilastirma.ipynb`) baştan çalıştırmak için Releases sayfasındaki 5 `.zip` dosyasını indirip ana dizinde oluşturacağınız `results/` klasörüne çıkarmanız yeterlidir.
