import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score

from functii import nan_replace_df, standardizare, calcul_partitie, salvare_ndarray
from grafice import plot_ierarhie, plot_partitie, plot_comparatie_silhouette

# 1. Creare directoare, incarcare date, curatare si standardizare Z-score
os.makedirs("data_out/clustering", exist_ok=True)
os.makedirs("graphics/clustering", exist_ok=True)

t = pd.read_csv("data_in/Country-data.csv", index_col=0)
nan_replace_df(t)
t = t.drop_duplicates()

variabile_observate = list(t)
x = t[variabile_observate].values
x_std = standardizare(x, ddof=0)
distante = pdist(x_std, metric="euclidean")

# 2. Compararea metodelor de agregare (ward, complete, average) pentru k = 3
randuri_metode = []
for metoda in ["ward", "complete", "average"]:
    h_temp = linkage(x_std, metoda)
    coph, _ = cophenet(h_temp, distante)
    _, _, p3_temp = calcul_partitie(h_temp, 3)
    sil = silhouette_score(x_std, p3_temp)
    ch = calinski_harabasz_score(x_std, p3_temp)
    db = davies_bouldin_score(x_std, p3_temp)
    marimi = sorted(pd.Series(p3_temp).value_counts().tolist())
    randuri_metode.append({"Metoda": metoda, "Cophenetic": round(coph, 4), "Silhouette_k3": round(sil, 4), "CH_k3": round(ch, 2), "DB_k3": round(db, 4), "Dimensiuni": str(marimi)})

t_metode = pd.DataFrame(randuri_metode)
t_metode.to_csv("data_out/clustering/Comparatie_Metode.csv", index=False)

# 3. Calculul ierarhiei finale (Ward), partitia optimala (Elbow) si partitia cu 3 clusteri
metoda_grupare = "ward"
h = linkage(x_std, metoda_grupare)

k_opt, color_threshold_opt, p_opt = calcul_partitie(h)
plot_ierarhie(h, None, color_threshold_opt, "Partitia optimala (k=" + str(k_opt) + ")", "graphics/clustering/Dendrograma_Opt.png")

t_partitii = pd.DataFrame(data={"Partitie_O": p_opt}, index=t.index)
scoruri_silh_opt = silhouette_samples(x_std, p_opt)
t_partitii["Scor_Silh_Opt"] = np.round(scoruri_silh_opt, 4)
scor_silh_opt = float(silhouette_score(x_std, p_opt))

k, color_threshold_k, p_k = calcul_partitie(h, 3)
plot_ierarhie(h, None, color_threshold_k, "Partitia din " + str(k) + " clusteri", "graphics/clustering/Dendrograma_k3.png")
scoruri_silh_k = silhouette_samples(x_std, p_k)
t_partitii["Partitie_" + str(k)] = p_k
t_partitii["Scor_Silh_k3"] = np.round(scoruri_silh_k, 4)
scor_silh_k = float(silhouette_score(x_std, p_k))
t_partitii.to_csv("data_out/clustering/Partitii.csv")

# 4. Vizualizarea partitiei din 3 clusteri in primele 2 axe principale (ACP)
acp = PCA(2)
z = acp.fit_transform(x_std)
t_z = salvare_ndarray(z, t.index, ["Z1", "Z2"], None)
tg_z = t_z.groupby(by=p_k).mean()
tari_reper = ["Romania", "Luxembourg", "Singapore", "Malta", "Nigeria", "Haiti", "United States"]
plot_partitie(t_z, tg_z, p_k, scor_silh_k, "Partitia din 3 clusteri (Ward)", "graphics/clustering/Partitie_k3_PCA.png", tari_reper)

# 5. Validarea si comparatia Ward vs K-Means pentru k = 2..6 (Silhouette, CH, DB, ARI)
valori_k = [2, 3, 4, 5, 6]
scoruri_ward = []
scoruri_kmeans = []
randuri_metrici = []

for kk in valori_k:
    _, _, pk_ward = calcul_partitie(h, kk)
    pk_km = KMeans(n_clusters=kk, random_state=42, n_init=10).fit_predict(x_std)
    sil_w = float(silhouette_score(x_std, pk_ward))
    sil_km = float(silhouette_score(x_std, pk_km))
    ch_w = float(calinski_harabasz_score(x_std, pk_ward))
    db_w = float(davies_bouldin_score(x_std, pk_ward))
    ari = float(adjusted_rand_score(pk_ward, pk_km))
    scoruri_ward.append(sil_w)
    scoruri_kmeans.append(sil_km)
    randuri_metrici.append({"k": kk, "Silhouette_Ward": round(sil_w, 4), "Silhouette_KMeans": round(sil_km, 4), "CH_Ward": round(ch_w, 2), "DB_Ward": round(db_w, 4), "ARI_Ward_KMeans": round(ari, 4)})

t_metrici = pd.DataFrame(randuri_metrici)
t_metrici.to_csv("data_out/clustering/Metrici_Validare.csv", index=False)
plot_comparatie_silhouette(valori_k, scoruri_ward, scoruri_kmeans, "graphics/clustering/Silhouette_Comparatie.png")

# 6. Profilul mediu al clusterilor (in unitati originale) si testul ANOVA pe variabile
profil = t[variabile_observate].groupby(by=p_k).mean().round(2)
profil["Numar_tari"] = pd.Series(p_k, index=t.index).value_counts()
profil.index.name = "Cluster"
profil.to_csv("data_out/clustering/Profil_Clustere_k3.csv")

randuri_anova = []
for col in variabile_observate:
    grupuri = [t.loc[p_k == cl, col].values for cl in sorted(np.unique(p_k))]
    stat_f, p_val = stats.f_oneway(*grupuri)
    randuri_anova.append({"Variabila": col, "ANOVA_F": round(float(stat_f), 2), "p_value": f"{p_val:.2e}", "Semnificativ": "Da" if p_val < 0.05 else "Nu"})

t_anova = pd.DataFrame(randuri_anova).sort_values(by="ANOVA_F", ascending=False)
t_anova.to_csv("data_out/clustering/ANOVA_Clustere_k3.csv", index=False)

# 7. Afisarea rezumatului in consola
print("=== REZULTATE CLUSTERING ===")
print(t_metode.to_string(index=False))
print("\nPartitie optimala Elbow: k=", k_opt, "| prag=", round(color_threshold_opt, 2), "| Silh=", round(scor_silh_opt, 4))
print("Partitie 3 clusteri (Ward): prag=", round(color_threshold_k, 2), "| Silh=", round(scor_silh_k, 4))
print("\nValidare k = 2..6:")
print(t_metrici.to_string(index=False))
print("\nProfil mediu (Ward, k=3):")
print(profil)
print("\nRomania se afla in clusterul:", t_partitii.loc["Romania", "Partitie_3"])
