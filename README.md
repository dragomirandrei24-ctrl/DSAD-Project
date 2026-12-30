# Proiect DSAD — ACP și Clustering (`Country-data.csv`)

Proiect Python de analiză multivariată care aplică **Analiza în Componente Principale (ACP)** și **Analiza de Clustering** (ierarhic Ward, comparat cu `complete`, `average` și validat cu `K-Means`) pe indicatori socio-economici globali, cu funcții comentate clar în română, tabelele de rezultate exportate și cele **8 grafice principale**.

## Informații proiect & Echipă
- **Disciplină:** Analiza Datelor (DSAD)
- **Echipă:**
  - `Dragomir Bogdan` — Grupa `1078`
  - `Dragomir Andrei-Silviu` — Grupa `1078`
- **Sursă dataset (Kaggle):** [Unsupervised Learning on Country Data — `Country-data.csv`](https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data) (`167` țări × `9` indicatori socio-economici continui, fără valori lipsă și fără duplicate).

---

## Structura proiectului

```text
DSAD/
├── data_in/
│   ├── Country-data.csv          # Datele brute (Kaggle)
│   └── data-dictionary.csv       # Descrierea coloanelor
├── data_out/
│   ├── acp/                      # R, Varianta, Teste_Adecvare, KMO_MSA, C, S, R_xc, Cosin, Contrib, Comm, Statistici_Descriptive
│   └── clustering/               # Partitii, Comparatie_Metode, Metrici_Validare, Profil_Clustere_k3, ANOVA_Clustere_k3
├── graphics/
│   ├── acp/                      # 4 grafice PNG principale
│   └── clustering/               # 4 grafice PNG principale
├── functii.py                    # Funcții comune (nan_replace_df, standardizare, acp, teste_bartlett_kmo, calcul_partitie)
├── grafice.py                    # Funcții grafice (corelograma, plot_varianta, f_scatterplot, plot_ierarhie, plot_partitie, plot_comparatie_silhouette)
├── main_acp.py                   # Flux complet ACP
├── main_clustering.py            # Flux complet Clustering ierarhic (Ward) + validare K-Means
├── requirements.txt
└── README.md                     # Mini-raportul proiectului
```

### Rulare
```bash
pip install -r requirements.txt
python main_acp.py
python main_clustering.py
```

---

## Descrierea datelor (`data_in/data-dictionary.csv`)

Ambele metode (**ACP** și **Clustering**) sunt **nesupervizate** și lucrează pe același set de date (`167` țări × `9` variabile continue), permițând vizualizarea directă a clusterelor în primele două axe principale.

| Variabilă | Descriere (unitate de măsură) | Min | Medie | Max | Skewness |
| --- | --- | ---: | ---: | ---: | ---: |
| `child_mort` | Decese sub 5 ani la 1.000 de nașteri vii | 2.60 | 38.27 | 208.00 | 1.45 |
| `exports` | Exporturi bunuri și servicii (`%` din PIB/loc.) | 0.11 | 41.11 | 200.00 | 2.45 |
| `health` | Cheltuieli totale cu sănătatea (`%` din PIB/loc.) | 1.81 | 6.82 | 17.90 | 0.71 |
| `imports` | Importuri bunuri și servicii (`%` din PIB/loc.) | 0.07 | 46.89 | 174.00 | 1.91 |
| `income` | Venit net mediu pe locuitor (USD) | 609 | 17.145 | 125.000 | 2.23 |
| `inflation` | Rata anuală de creștere a deflatorului PIB (`%`) | −4.21 | 7.78 | 104.00 | 5.15 |
| `life_expec` | Speranța de viață la naștere (ani) | 32.10 | 70.56 | 82.80 | −0.97 |
| `total_fer` | Număr mediu de copii per femeie | 1.15 | 2.95 | 7.49 | 0.97 |
| `gdpp` | PIB pe locuitor (USD) | 231 | 12.964 | 105.000 | 2.22 |

---

## 1. Analiza în Componente Principale (ACP) — `main_acp.py`

### 1.1 Curățare, standardizare și teste de adecvare
- **Curățare:** `0` valori lipsă, `0` duplicate (`nan_replace_df` și `drop_duplicates`). Valorile extreme reale (`Haiti`, `Nigeria`, `Luxembourg`, `Singapore`, `Qatar`) sunt păstrate și interpretate.
- **Standardizare Z-score (`ddof=0`):** obligatorie deoarece `income` și `gdpp` au ordinul `10⁴–10⁵`, iar `total_fer` este între `1.15` și `7.49`.

| Test | Rezultat | Concluzie |
| --- | --- | --- |
| Determinant `det(R)` | `7.3681e-04` | Matrice nesingulară, cu corelații substanțiale |
| **Bartlett de sfericitate** (`df = 36`) | `χ² = 1169.74`, `p = 3.14e-222` | **Respinge H₀ (`R ≠ I`)** → datele sunt adecvate pentru ACP |
| **KMO global** | **`0.6779`** | Acceptabil (MSA < 0.50: `imports = 0.4114`, `health = 0.3637`) |
| Validare manual vs `sklearn PCA` | `max|Δλ| = 1.22e-15` | Identitate numerică (`ddof=0` vs `ddof=1` ajustat) |

![Corelograma R](graphics/acp/Corelograma_R.png)

### 1.2 Varianța explicată și selecția componentelor

| Componentă | Varianta (`λ`) | Procent (%) | Cumulat (%) |
| --- | ---: | ---: | ---: |
| **c1** | **4.136** | **45.95%** | **45.95%** |
| **c2** | **1.546** | **17.18%** | **63.13%** |
| **c3** | **1.170** | **13.00%** | **76.14%** |
| **c4** | 0.995 | 11.05% | **87.19%** |
| c5–c9 | 1.153 (sumă) | 12.81% | 100.00% |

- **Kaiser (`λ > 1`):** `k = 3` (`76.14%`).
- **Procent minimal (`≥ 80%`) și Cattell (elbow):** `k = 4` (`87.19%`, `λ₄ = 0.995`).

![Plot Varianta](graphics/acp/PlotVarianta.png)

### 1.3 Interpretarea axelor, contributori principali și poziția României 

| Indicator | `c1` (Dezvoltare) | `c2` (Deschidere comercială) | `c3` (Inflație vs Sănătate) | Comunalitate `c1–c3` |
| --- | ---: | ---: | ---: | ---: |
| `life_expec` | **+0.866** | −0.277 | +0.123 | **0.842** |
| `child_mort` | **−0.853** | +0.240 | −0.032 | **0.786** |
| `total_fer` | **−0.821** | +0.193 | +0.021 | 0.712 |
| `income` | **+0.810** | +0.028 | +0.326 | **0.764** |
| `gdpp` | **+0.799** | −0.057 | +0.133 | 0.659 |
| `exports` | +0.577 | **+0.763** | +0.157 | **0.939** |
| `imports` | +0.328 | **+0.835** | −0.325 | **0.911** |
| `inflation` | −0.393 | −0.011 | **+0.695** | 0.638 |
| `health` | +0.307 | −0.302 | **−0.646** | 0.602 |

- **Top 3 contributori (`Contrib.csv`):**
  - `c1`: `Luxembourg` (`6.93%`), `Singapore` (`4.84%`), `Nigeria` (`3.49%`).
  - `c2`: `Singapore` (`17.29%`), `Luxembourg` (`9.11%`), `Malta` (`8.79%`).
  - `c3`: `Nigeria` (`19.10%`), `Qatar` (`6.79%`), `Venezuela` (`4.92%`).
- **România:** `child_mort = 11.5`, `life_expec = 73.7`, `income = 17.800`, `gdpp = 8.230`, `exports = 32.6%`, `imports = 38.8%`, `health = 5.58%`, `inflation = 3.53%`, `total_fer = 1.59` → `c1 = +0.573`, `c2 = −0.637`, `c3 = +0.086`, `cos²(c1..c3) = 0.367` (profil intermediar, aproape de origine).

| Cercul corelațiilor (`c1` vs `c2`) | Harta țărilor (`c1` vs `c2`) |
| :---: | :---: |
| ![Cercul Corelatiilor](graphics/acp/Cercul_Corelatiilor_C1_C2.png) | ![Plot Scoruri](graphics/acp/Plot_Scoruri_C1_C2.png) |

---

## 2. Analiza de Clustering — `main_clustering.py`

### 2.1 Compararea metodelor de agregare (pe date standardizate)

| Metodă | Corelație Cophenetică | Silhouette (`k=3`) | Calinski-Harabasz (`k=3`) | Davies-Bouldin (`k=3`) | Dimensiuni clustere (`k=3`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`ward`** *(aleasă)* | `0.5290` | `0.2456` | **`50.72`** | `1.2998` | **`[27, 34, 106]`** |
| `complete` | `0.4909` | `0.2901` | `49.65` | `1.0849` | `[3, 55, 109]` |
| `average` | `0.8394` | `0.5620` | `18.87` | `0.5134` | `[1, 3, 163]` *(izolează outlieri)* |

Deși `average` are corelație cophenetică mai mare, el formează un cluster cu o singură țară și grupează 163 de țări împreună. **`ward`** oferă singura segmentare echilibrată și utilă economic (`27 / 34 / 106`) și cel mai bun scor `Calinski-Harabasz` (`50.72`).

### 2.2 Partiția optimală (Elbow) vs partiția `k = 3`
- **Elbow (`k = 2`, `prag = 23.77`):** `Silhouette = 0.3153`, dimensiuni `[34, 133]` (separă doar țările dezvoltate de restul).
- **Partiția aleasă (`k = 3`, `prag = 18.51`):** `Silhouette = 0.2456`, dimensiuni `[27, 106, 34]` (separă distinct țările vulnerabile, medii și dezvoltate).

| Dendrograma optimală (`k = 2`, `prag = 23.77`) | Dendrograma cu 3 clustere (`prag = 18.51`) |
| :---: | :---: |
| ![Dendrograma Opt](graphics/clustering/Dendrograma_Opt.png) | ![Dendrograma k3](graphics/clustering/Dendrograma_k3.png) |

### 2.3 Validare `k = 2..6` (Ward vs K-Means) și proiecția ACP

| `k` | Silhouette (Ward) | Silhouette (K-Means) | Calinski-Harabasz (Ward) | Davies-Bouldin (Ward) | ARI (Ward vs K-Means) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | **`0.3153`** | `0.2874` | **`51.88`** | `1.3273` | `0.0337` |
| **3** | `0.2456` | `0.2833` | **`50.72`** | `1.2998` | **`0.5370`** |
| 4 | `0.2481` | `0.2960` | `48.26` | **`1.0801`** | `0.5240` |
| 5 | `0.2193` | **`0.2993`** | `49.15` | `1.3008` | `0.3825` |
| 6 | `0.2177` | `0.2287` | `48.55` | `1.1128` | **`0.5711`** |

- **Țări de graniță (`Partitii.csv`):** `8` țări au `Silhouette < 0` la `k = 2` și `24` țări la `k = 3` (ex. `Angola = −0.3446`, `Bahrain = −0.0921`), reflectând caracterul continuu al dezvoltării economice. **România** este încadrată solid în **`C2`** (`Silhouette = 0.4081`).

| Partiția Ward (`k = 3`) în planul ACP | Comparație Silhouette (`Ward` vs `K-Means`) |
| :---: | :---: |
| ![Partitie k3 PCA](graphics/clustering/Partitie_k3_PCA.png) | ![Silhouette Comparatie](graphics/clustering/Silhouette_Comparatie.png) |

### 2.4 Profilul celor 3 clustere (`Profil_Clustere_k3.csv`) și testul ANOVA

| Cluster | Nr. țări | `child_mort` | `income` | `gdpp` | `life_expec` | `total_fer` | `exports` | `health` | Exemple reprezentative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **C1** | **27** | **105.07** | **1.589,74** | **667,89** | **57.25** | **5.43** | 23.59 | 6.51 | Vulnerabile: `Haiti`, `Afghanistan`, `Chad`, `Niger`, `Sierra Leone`, `Burundi` |
| **C2** | **106** | 31.62 | 11.341,89 | 6.407,37 | 70.92 | 2.65 | 39.99 | 6.35 | Medii: **`Romania`**, `Brazil`, `China`, `Bulgaria`, `Albania`, `Nigeria` |
| **C3** | **34** | **5.96** | **47.588,24** | **43.170,59** | **79.98** | **1.89** | 58.51 | 8.50 | Dezvoltate: `Luxembourg`, `Singapore`, `Norway`, `Switzerland`, `Germany`, `United States` |

- **Testul ANOVA (`data_out/clustering/ANOVA_Clustere_k3.csv`):** `7` din `9` indicatori prezintă diferențe extrem de semnificative între clustere (`p < 0.05`): `gdpp` (`F = 201.95, p = 5.84e-45`), `income` (`F = 169.94`), `life_expec` (`F = 120.67`), `child_mort` (`F = 120.51`), `total_fer` (`F = 105.57`), `exports` (`F = 14.47`), `health` (`F = 8.83`). Doar `inflation` (`p = 0.0517`) și `imports` (`p = 0.236`) nu diferă semnificativ între cele 3 grupe la testul ANOVA parametric (din cauza asimetriei puternice a lui `inflation`, ex. `Nigeria = 104%`).

---

## 3. Concluzii
- **ACP** comprimă cei 9 indicatori în 3–4 axe ortogonale interpretabile (`c1` dezvoltare `45.95%`, `c2` comerț `17.18%`, `c3` inflație vs sănătate `13.00%`), confirmate de testul Bartlett (`p = 3.14e-222`), KMO (`0.6779`) și validate exact față de `sklearn` (`max|Δλ| = 1.22e-15`).
- **Clustering-ul Ward (`k = 3`)** confirmă și operaționalizează structura găsită de ACP: separă **27 de țări vulnerabile (`C1`)**, **106 țări medii (`C2`, inclusiv România cu `Silhouette = 0.4081`)** și **34 de țări dezvoltate (`C3`)**, cu diferențe validate statistic prin ANOVA și acord bun cu K-Means (`ARI = 0.5370`).
- Cele 3 clustere se aliniază direct de-a lungul primei componente principale (`c1` / `Z1`), confirmând că principalul factor de diferențiere globală este nivelul de dezvoltare socio-economică.
