import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from seaborn import heatmap, scatterplot


# Traseaza scree plot-ul valorilor proprii si marcheaza cele 3 criterii de selectie
# a numarului de componente: Kaiser (lambda > 1), procent minimal (80%) si Cattell (elbow).
def plot_varianta(alpha: np.ndarray, cale_fisier="graphics/acp/PlotVarianta.png", scal=True, procent_minimal=80):
    m = len(alpha)
    x = np.arange(1, m + 1)
    f = plt.figure("Scree-Plot", figsize=(9, 6))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title("Plot varianta", color="b", fontsize=16)
    ax.set_xlabel("Componenta", fontsize=12)
    ax.set_ylabel("Varianta", fontsize=12)
    ax.set_xticks(x)
    ax.plot(x, alpha)
    ax.scatter(x, alpha, c="r", alpha=0.5)

    k1 = None
    if scal:
        k1 = len(np.where(alpha > 1)[0])
        ax.axhline(1, c="g", label="Criteriul Kaiser (k=" + str(k1) + ")")

    procent_cumulat = np.cumsum(alpha * 100 / sum(alpha))
    k2 = int(np.where(procent_cumulat > procent_minimal)[0][0]) + 1
    ax.axhline(alpha[k2 - 1], c="m", label="Procent minimal (" + str(procent_minimal) + "%, k=" + str(k2) + ")")

    eps = alpha[:m - 1] - alpha[1:]
    sigma = eps[:m - 2] - eps[1:]
    k3 = None
    negative = sigma < 0
    if any(negative):
        k3 = int(np.where(negative)[0][0]) + 2
        ax.axhline(alpha[k3 - 1], c="c", linestyle="--", label="Criteriul Cattell / elbow (k=" + str(k3) + ")")

    ax.legend()
    plt.savefig(cale_fisier, dpi=150, bbox_inches="tight")
    plt.close(f)
    return k1, k2, k3


# Deseneaza o corelograma (heatmap) pentru matricea de corelatie sau alte metrici din tabel.
def corelograma(t: pd.DataFrame, titlu="Corelograma", cale_fisier="graphics/acp/Corelograma.png", vmin=-1, cmap="RdYlBu", annot=True):
    f = plt.figure(titlu, figsize=(9, 6))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title(titlu, color="b", fontsize=16)
    heatmap(t, vmin=vmin, vmax=1, cmap=cmap, annot=annot, fmt=".2f", ax=ax)
    plt.savefig(cale_fisier, dpi=150, bbox_inches="tight")
    plt.close(f)


# Reprezinta in plan 2D fie cercul corelatiilor factoriale (corelatii=True, cu cercul unitate
# si pragul verde de 0.7), fie harta scorurilor tarilor (corelatii=False, cu Romania evidentiata).
def f_scatterplot(t: pd.DataFrame, x="c1", y="c2", titlu="Plot scoruri", cale_fisier="graphics/acp/Plot.png", corelatii=False, etichete=None, tara_evidentiata=None):
    f = plt.figure(titlu, figsize=(9, 7))
    ax = f.add_subplot(1, 1, 1, aspect=1)
    ax.set_title(titlu, color="b", fontsize=16)

    if corelatii:
        pas = 0.05
        theta = np.arange(0, np.pi * 2 + pas, pas)
        ax.plot(np.cos(theta), np.sin(theta))
        ax.plot(np.cos(theta) * 0.7, np.sin(theta) * 0.7, c="g")

    ax.axhline(0, c="k")
    ax.axvline(0, c="k")
    ax.scatter(t[x], t[y], c="r")
    ax.set_xlabel(x, fontdict={"fontsize": 12})
    ax.set_ylabel(y, fontdict={"fontsize": 12})

    if tara_evidentiata is not None and tara_evidentiata in t.index:
        ax.scatter(t.loc[tara_evidentiata, x], t.loc[tara_evidentiata, y], c="gold", s=160, marker="*", edgecolor="k", zorder=5, label=tara_evidentiata)
        ax.legend(loc="upper left")

    lista_etichete = t.index if etichete is None else etichete
    for nume in lista_etichete:
        dx = 0.03 if corelatii else (-1.3 if nume == "Luxembourg" else 0.1)
        dy = 0.04 if nume == "child_mort" else (-0.07 if nume == "total_fer" else 0.03)
        ax.text(t.loc[nume, x] + dx, t.loc[nume, y] + dy, nume, fontsize=8.5 if not corelatii else 9.5)

    plt.savefig(cale_fisier, dpi=150, bbox_inches="tight")
    plt.close(f)


# Deseneaza dendrograma ierarhiei de clusteri si linia rosie orizontala la pragul de taiere.
# Cand etichete=None, ascunde numele celor 167 de tari pentru ca graficul sa ramana lizibil.
def plot_ierarhie(h: np.ndarray, etichete=None, color_threshold=0, titlu="Plot Ierarhie", cale_fisier="graphics/clustering/Dendrograma.png"):
    f = plt.figure(titlu, figsize=(10, 6))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title(titlu, fontdict={"fontsize": 16})
    dendrogram(h, color_threshold=color_threshold, labels=etichete, no_labels=(etichete is None), ax=ax)
    if color_threshold != 0:
        ax.axhline(color_threshold, c="r")
    ax.set_xlabel("Tari grupate (n = 167)")
    ax.set_ylabel("Distanta de agregare (Ward)")
    plt.savefig(cale_fisier, dpi=150, bbox_inches="tight")
    plt.close(f)


# Proiecteaza partitia obtinuta prin clustering in primele 2 axe principale (Z1, Z2),
# afisand centroizii clusterilor ca patrate si scorul Silhouette mediu in titlu.
def plot_partitie(t_z: pd.DataFrame, t_gz: pd.DataFrame, p, scor_silh, titlu, cale_fisier, etichete_tari=None):
    f = plt.figure(figsize=(9, 8))
    ax = f.add_subplot(1, 1, 1, aspect=1)
    ax.set_title(titlu + ". Scor Silh: " + str(round(scor_silh, 4)), fontdict={"fontsize": 15})
    clase = np.unique(p)
    scatterplot(t_z, x="Z1", y="Z2", hue=p, hue_order=clase, ax=ax)
    scatterplot(t_gz, x="Z1", y="Z2", hue=clase, hue_order=clase, legend=False, marker="s", s=150, edgecolor="k", ax=ax)
    if etichete_tari is not None:
        for tara in etichete_tari:
            if tara in t_z.index:
                dx = -1.3 if tara == "Luxembourg" else 0.08
                ax.text(t_z.loc[tara, "Z1"] + dx, t_z.loc[tara, "Z2"] + 0.08, tara, fontsize=8.5, fontweight="bold" if tara == "Romania" else "normal")
    plt.savefig(cale_fisier, dpi=150, bbox_inches="tight")
    plt.close(f)


# Compara evolutia scorului Silhouette mediu intre clustering-ul ierarhic Ward si K-Means
# pentru valorile testate ale numarului de clusteri k.
def plot_comparatie_silhouette(valori_k, scoruri_ward, scoruri_kmeans, cale_fisier):
    f = plt.figure("Comparatie Silhouette", figsize=(9, 5))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title("Scor Silhouette mediu (Ward vs K-Means)", color="b", fontsize=15)
    ax.plot(valori_k, scoruri_ward, marker="o", label="Ward (ierarhic)")
    ax.plot(valori_k, scoruri_kmeans, marker="s", linestyle="--", label="K-Means")
    ax.set_xlabel("Numar de clusteri (k)", fontsize=12)
    ax.set_ylabel("Scor Silhouette mediu", fontsize=12)
    ax.set_xticks(valori_k)
    ax.legend()
    plt.savefig(cale_fisier, dpi=150, bbox_inches="tight")
    plt.close(f)
