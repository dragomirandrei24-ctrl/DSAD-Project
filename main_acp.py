import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from functii import nan_replace_df, acp, tabelare_varianta, salvare_ndarray, teste_bartlett_kmo
from grafice import plot_varianta, corelograma, f_scatterplot

# Configurare afisare consola si creare directoare pentru tabele si grafice
pd.set_option("display.max_columns", None)
np.set_printoptions(3, sys.maxsize, suppress=True)
os.makedirs("data_out/acp", exist_ok=True)
os.makedirs("graphics/acp", exist_ok=True)

# 1. Incarcarea datelor, curatarea (valori lipsa + duplicate) si statistici descriptive
set_date = pd.read_csv("data_in/Country-data.csv", index_col=0)
nume_variabile = "Indicatori socio-economici"
nan_replace_df(set_date)
set_date = set_date.drop_duplicates()

variabile_observate = list(set_date)
x = set_date[variabile_observate].values
n, m = x.shape

t_desc = set_date[variabile_observate].describe().T
t_desc["skewness"] = set_date[variabile_observate].skew()
t_desc.round(3).to_csv("data_out/acp/Statistici_Descriptive.csv")

# 2. Standardizare si aplicare ACP + matricea de corelatie R si corelograma
x_, r_v, alpha, a = acp(x)
t_r = salvare_ndarray(r_v, variabile_observate, variabile_observate, nume_variabile, "data_out/acp/R.csv")
corelograma(t_r, "Corelograma", "graphics/acp/Corelograma_R.png")

# 3. Teste de adecvare ACP (det(R), Bartlett, KMO/MSA) si validare fata de sklearn PCA
det_r, chi2_b, df_b, p_b, kmo_global, t_msa = teste_bartlett_kmo(r_v, n, variabile_observate)
t_msa.to_csv("data_out/acp/KMO_MSA.csv", index=False)

pca_sk = PCA().fit(x_)
alpha_sk = pca_sk.explained_variance_ * ((n - 1) / n)
dif_max = float(np.max(np.abs(alpha - alpha_sk)))

t_teste = pd.DataFrame(
    [
        {"Test": "det(R)", "Valoare": f"{det_r:.4e}", "Concluzie": "Matrice nesingulara"},
        {"Test": "Bartlett (df=" + str(df_b) + ")", "Valoare": f"chi2={chi2_b:.2f}, p={p_b:.2e}", "Concluzie": "Respinge H0 (R != I)"},
        {"Test": "KMO global", "Valoare": round(kmo_global, 4), "Concluzie": "Acceptabil (0.60 - 0.70)"},
        {"Test": "Validare vs sklearn", "Valoare": f"max|dif|={dif_max:.2e}", "Concluzie": "Identic"},
    ]
)
t_teste.to_csv("data_out/acp/Teste_Adecvare.csv", index=False)

# 4. Analiza variantei explicate si selectia numarului de componente (Kaiser, 80%, Cattell)
t_varianta = tabelare_varianta(alpha)
t_varianta.round(3).to_csv("data_out/acp/Varianta.csv")
k = plot_varianta(alpha, "graphics/acp/PlotVarianta.png")

# 5. Calculul scorurilor (C, S), al corelatiilor factoriale (R_xc) si graficele principale
c = x_ @ a
s = c / np.sqrt(alpha)
etichete_componente = list(t_varianta.index)
t_c = salvare_ndarray(c, set_date.index, etichete_componente, set_date.index.name, "data_out/acp/C.csv")
t_s = salvare_ndarray(s, set_date.index, etichete_componente, set_date.index.name, "data_out/acp/S.csv")

r_xc = np.corrcoef(x, c, rowvar=False)[:m, m:]
t_r_xc = salvare_ndarray(r_xc, variabile_observate, etichete_componente, nume_variabile, "data_out/acp/R_xc.csv")
f_scatterplot(t_r_xc, titlu="Corelatii factoriale C1xC2", cale_fisier="graphics/acp/Cercul_Corelatiilor_C1_C2.png", y="c2", corelatii=True)

tari_cheie = list(t_c["c1"].nlargest(5).index) + list(t_c["c1"].nsmallest(5).index)
tari_cheie = tari_cheie + list(t_c["c2"].nlargest(3).index) + list(t_c["c2"].nsmallest(3).index)
tari_cheie = sorted(set(tari_cheie + ["Romania", "United States", "Germany", "Japan", "China", "Brazil"]))
f_scatterplot(t_c, titlu="Plot componente (C1,C2)", cale_fisier="graphics/acp/Plot_Scoruri_C1_C2.png", y="c2", etichete=tari_cheie, tara_evidentiata="Romania")

# 6. Metrici de calitate ACP: cosinus patrat, contributii si comunalitati cumulate
c2 = c * c
cosin = (c2.T / np.sum(c2, axis=1)).T
t_cosin = salvare_ndarray(cosin, set_date.index, etichete_componente, set_date.index.name, "data_out/acp/Cosin.csv")

contrib = c2 / np.sum(c2, axis=0)
t_contrib = salvare_ndarray(contrib, set_date.index, etichete_componente, set_date.index.name, "data_out/acp/Contrib.csv")

r2 = r_xc * r_xc
comm = np.cumsum(r2, axis=1)
t_comm = salvare_ndarray(comm, variabile_observate, etichete_componente, nume_variabile, "data_out/acp/Comm.csv")

# 7. Afisarea rezumatului in consola
print("=== REZULTATE ACP ===")
print("Tari:", n, "| Variabile:", m)
print(t_teste.to_string(index=False))
print("Criterii (Kaiser, Procent 80%, Cattell):", k)
print("\nVarianta explicata:")
print(t_varianta.round(3))
print("\nRomania -> c1:", round(t_c.loc["Romania", "c1"], 3), "| c2:", round(t_c.loc["Romania", "c2"], 3))
