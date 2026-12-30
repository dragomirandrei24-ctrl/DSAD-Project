import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy import stats


# Inlocuieste valorile lipsa (NaN) din tabel: cu media pentru coloanele numerice
# si cu modul (cea mai frecventa valoare) pentru coloanele nenumerice.
def nan_replace_df(t: pd.DataFrame):
    for c in t.columns:
        if any(t[c].isna()):
            if is_numeric_dtype(t[c]):
                t.fillna({c: t[c].mean()}, inplace=True)
            else:
                t.fillna({c: t[c].mode()[0]}, inplace=True)


# Standardizeaza matricea x (scoruri Z: medie 0 si abatere standard 1 pe fiecare coloana).
# Necesara in ACP si Clustering cand variabilele au unitati de masura diferite.
def standardizare(x: np.ndarray, ddof=0):
    medii = np.mean(x, axis=0)
    abateri = np.std(x, axis=0, ddof=ddof)
    x_ = (x - medii) / abateri
    return x_


# Aplica Analiza in Componente Principale (ACP) pe matricea x.
# Calculeaza matricea centrata/standardizata (x_), matricea de corelatie/covarianta (r_v),
# valorile proprii sortate descrescator (alpha) si vectorii proprii corespunzatori (a).
# Foloseste eigh pentru stabilitate numerica si fixeaza semnul dominant pozitiv pe fiecare axa.
def acp(x: np.ndarray, scal=True, ddof=0):
    n, m = x.shape
    x_ = x - np.mean(x, axis=0)
    if scal:
        x_ = x_ / np.std(x, axis=0, ddof=ddof)
    r_v = (1 / (n - ddof)) * x_.T @ x_
    valp, vecp = np.linalg.eigh(r_v)
    k = np.flip(np.argsort(valp))
    alpha = valp[k]
    a = vecp[:, k]
    for j in range(m):
        idx_max = np.argmax(np.abs(a[:, j]))
        if a[idx_max, j] < 0:
            a[:, j] = -a[:, j]
    return x_, r_v, alpha, a


# Construieste tabelul cu varianta explicata de fiecare componenta (c1, c2, ...):
# valoarea proprie, varianta cumulata, procentul individual si procentul cumulat.
def tabelare_varianta(alpha: np.ndarray):
    procente = alpha * 100 / sum(alpha)
    t = pd.DataFrame(
        {
            "Varianta": alpha,
            "Varianta cumulata": np.cumsum(alpha),
            "Procent varianta": procente,
            "Procent cumulat": np.cumsum(procente),
        },
        index=["c" + str(i + 1) for i in range(len(alpha))],
    )
    t.index.name = "Componenta"
    return t


# Transforma o matrice numpy intr-un DataFrame etichetat si il salveaza optional in CSV.
def salvare_ndarray(x: np.ndarray, nume_linii, nume_coloane, nume_index=None, nume_fisier_output=None):
    temp = pd.DataFrame(x, index=nume_linii, columns=nume_coloane)
    temp.index.name = nume_index
    if nume_fisier_output is not None:
        temp.round(4).to_csv(nume_fisier_output)
    return temp


# Verifica adecvarea datelor pentru ACP prin:
# - determinantul matricei de corelatie det(R) (nesingularitate)
# - testul Bartlett de sfericitate (H0: variabilele sunt necorelate, R = I)
# - indicele global KMO si valorile individuale MSA pe fiecare variabila.
def teste_bartlett_kmo(r: np.ndarray, n: int, nume_variabile):
    p = len(nume_variabile)
    det_r = float(np.linalg.det(r))
    chi2_b = float(-(n - 1 - (2 * p + 5) / 6) * np.log(det_r))
    df_b = int(p * (p - 1) / 2)
    p_val = float(stats.chi2.sf(chi2_b, df_b))

    r_inv = np.linalg.inv(r)
    diag = np.sqrt(np.diag(r_inv))
    r_partial = -r_inv / np.outer(diag, diag)
    np.fill_diagonal(r_partial, 0)

    r_fara_diag = r.copy()
    np.fill_diagonal(r_fara_diag, 0)

    suma_r2 = np.sum(r_fara_diag ** 2)
    suma_p2 = np.sum(r_partial ** 2)
    kmo_global = float(suma_r2 / (suma_r2 + suma_p2))

    msa = np.sum(r_fara_diag ** 2, axis=0) / (np.sum(r_fara_diag ** 2, axis=0) + np.sum(r_partial ** 2, axis=0))
    t_msa = pd.DataFrame({"Variabila": nume_variabile, "MSA": np.round(msa, 4)})
    t_msa = t_msa.sort_values(by="MSA", ascending=False)
    return det_r, chi2_b, df_b, p_val, kmo_global, t_msa


# Extrage partitia din matricea de ierarhie h (clustering aglomerativ).
# Daca k este None, determina numarul optimal de clusteri prin metoda Elbow (salt maxim al distantei).
# Returneaza numarul de clusteri k, pragul de taiere pentru dendrograma si vectorul de apartenenta (C1, C2, ...).
def calcul_partitie(h: np.ndarray, k=None):
    m = h.shape[0]
    n = m + 1
    if k is None:
        diferente = h[1:, 2] - h[:m - 1, 2]
        j = int(np.argmax(diferente)) + 1
        k = n - j
    else:
        j = n - k
    color_threshold = float((h[j, 2] + h[j - 1, 2]) / 2)
    c = np.arange(n)
    for i in range(j):
        k1 = h[i, 0]
        k2 = h[i, 1]
        c[c == k1] = n + i
        c[c == k2] = n + i
    partitie = ["C" + str(i + 1) for i in pd.Categorical(c).codes]
    return k, color_threshold, np.array(partitie)
