"""Risque d'hospitalisation ou de passage aux urgences à 12 mois (Synthea).

Plan d'analyse fixé à l'avance (TRIPOD+AI, validation interne) :
- Avec quelques milliers de patients, couper un petit jeu de test gaspille des
  données et donne des estimations instables (Steyerberg, 2019). Tout l'échantillon
  sert donc au développement, et la performance est estimée par validation
  croisée répétée (5 plis x 10 répétitions) puis corrigée de l'optimisme par
  bootstrap (Harrell, 200 rééchantillonnages).
- Le choix du modèle ne regarde que la validation croisée, avec une règle
  annoncée : garder la régression logistique, sauf si le gradient boosting
  gagne au moins 0,01 d'AUC. (Version précédente : le modèle était choisi sur
  le jeu de test, ce qui rendait ce test optimiste.)
- Comptes très asymétriques (consultations jusqu'à 175 par an) : log(1 + x).
  L'âge entre par une spline cubique.
- Équité : par sexe et quintile de revenu, rapport observé/attendu (O/E) et AUC
  sur les prédictions hors échantillon, avec IC 95 % par bootstrap.
- Sensibilité : exclusion des personnes décédées pendant le suivi (risque concurrent).

Usage : python modeliser.py [cohorte.csv]
"""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from sklearn.inspection import permutation_importance

SEED = 2026
fichier = sys.argv[1] if len(sys.argv) > 1 else "cohorte synthea.csv"
d = pd.read_csv(fichier)
if "deces_pendant_suivi" not in d:
    d["deces_pendant_suivi"] = 0
d["log_revenu"] = np.log1p(d["revenu"])
Y = "hospit_ou_urgences_12mois"
y = d[Y].to_numpy()
COMPTES = ["nb_pathologies", "nb_medicaments", "hospit_12mois_avant", "urgences_12mois_avant",
           "consult_12mois_avant"]
CONTINUES = ["imc", "pas", "log_revenu"]
BIN = ["tabac_actuel_ou_ancien", "diabete", "hypertension", "insuffisance_cardiaque", "bpco",
       "insuffisance_renale", "asthme", "depression"]
CAT = ["sexe"]
VARS = ["age"] + CONTINUES + COMPTES + BIN + CAT
X = d[VARS]

log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
prep_lr = ColumnTransformer([
    ("age", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sp", SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear")),
                      ("std", StandardScaler())]), ["age"]),
    ("cont", Pipeline([("imp", SimpleImputer(strategy="median")), ("std", StandardScaler())]), CONTINUES),
    ("comptes", Pipeline([("imp", SimpleImputer(strategy="median")), ("log", log1p),
                          ("std", StandardScaler())]), COMPTES),
    ("bin", "passthrough", BIN),
    ("cat", OneHotEncoder(drop="first"), CAT)])
prep_gb = ColumnTransformer([("num", "passthrough", ["age"] + CONTINUES + COMPTES + BIN),
                             ("cat", OneHotEncoder(drop="first"), CAT)])
MODELES = {
    "Régression logistique": Pipeline([("prep", prep_lr), ("m", LogisticRegression(C=0.3, max_iter=5000))]),
    "Gradient boosting": Pipeline([("prep", prep_gb), ("m", HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=7, min_samples_leaf=40,
        l2_regularization=1.0, random_state=SEED))]),
}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def mesures(yv, p):
    lp = logit(p)
    inter = sm.GLM(yv, np.ones(len(yv)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    pente = sm.GLM(yv, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    br = brier_score_loss(yv, p)
    return {"auc": roc_auc_score(yv, p), "brier": br, "brier_standardise": 1 - br / (yv.mean() * (1 - yv.mean())),
            "intercept_calibration": inter, "pente_calibration": pente, "observe_sur_attendu": yv.mean() / p.mean()}


# 1. Validation croisée répétée : comparaison des modèles et prédictions hors échantillon
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
auc_plis = {k: [] for k in MODELES}
oof = {k: np.zeros(len(y)) for k in MODELES}
for i, (tr, te) in enumerate(rcv.split(X, y)):
    for nom, m in MODELES.items():
        p = clone(m).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        auc_plis[nom].append(roc_auc_score(y[te], p))
        oof[nom][te] += p / 10
cv = {nom: {"auc_moyenne": round(float(np.mean(v)), 4), "auc_et": round(float(np.std(v)), 4)}
      for nom, v in auc_plis.items()}
ecart = np.array(auc_plis["Gradient boosting"]) - np.array(auc_plis["Régression logistique"])
cv["ecart_gb_moins_lr"] = {"moyenne": round(float(ecart.mean()), 4),
                           "part_des_plis_ou_gb_fait_mieux": round(float((ecart > 0).mean()), 3)}
retenu = "Gradient boosting" if ecart.mean() >= 0.01 else "Régression logistique"
print(json.dumps(cv, ensure_ascii=False), "->", retenu)

# 2. Performance corrigée de l'optimisme (bootstrap de Harrell) pour le modèle retenu
final = clone(MODELES[retenu]).fit(X, y)
apparent = mesures(y, final.predict_proba(X)[:, 1])
rng = np.random.default_rng(SEED)
optimisme = []
for b in range(200):
    i = rng.integers(0, len(y), len(y))
    if y[i].min() == y[i].max():
        continue
    mb = clone(MODELES[retenu]).fit(X.iloc[i], y[i])
    boot = mesures(y[i], mb.predict_proba(X.iloc[i])[:, 1])
    orig = mesures(y, mb.predict_proba(X)[:, 1])
    optimisme.append({k: boot[k] - orig[k] for k in boot})
optimisme = pd.DataFrame(optimisme)
corrige = {k: {"apparente": round(float(apparent[k]), 4), "optimisme": round(float(optimisme[k].mean()), 4),
               "corrigee": round(float(apparent[k] - optimisme[k].mean()), 4)} for k in apparent}

# Mesures hors échantillon (validation croisée répétée) avec IC 95 % bootstrap
p_oof = oof[retenu]
reps = [mesures(y[i], p_oof[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(500))]
reps = pd.DataFrame(reps)
hors_echantillon = {k: {"estimation": round(float(v), 4),
                        "ic95": [round(float(reps[k].quantile(0.025)), 4), round(float(reps[k].quantile(0.975)), 4)]}
                    for k, v in mesures(y, p_oof).items()}

# 3. Équité (prédictions hors échantillon)
dt = d.copy(); dt["p"] = p_oof
dt["quintile_revenu"] = pd.qcut(dt["revenu"], 5, labels=["Q1 (plus faible)", "Q2", "Q3", "Q4", "Q5 (plus élevé)"])
equite = []
for var in ["sexe", "quintile_revenu"]:
    for g, sub in dt.groupby(var, observed=True):
        ys, ps = sub[Y].to_numpy(), sub["p"].to_numpy()
        bo = []
        for _ in range(500):
            i = rng.integers(0, len(ys), len(ys))
            if ys[i].min() != ys[i].max():
                bo.append((ys[i].mean() / ps[i].mean(), roc_auc_score(ys[i], ps[i])))
        bo = np.array(bo)
        equite.append(dict(variable=var, groupe=str(g), n=int(len(sub)), evenements=int(ys.sum()),
                           taux_observe=round(float(ys.mean()), 3), risque_predit_moyen=round(float(ps.mean()), 3),
                           o_sur_e=round(float(ys.mean() / ps.mean()), 3),
                           o_sur_e_ic95=[round(float(np.quantile(bo[:, 0], q)), 3) for q in (0.025, 0.975)],
                           auc=round(float(roc_auc_score(ys, ps)), 3),
                           auc_ic95=[round(float(np.quantile(bo[:, 1], q)), 3) for q in (0.025, 0.975)]))

# 4. Sensibilité : sans les personnes décédées pendant le suivi
vivants = d["deces_pendant_suivi"].to_numpy() == 0
sens = {"deces_pendant_suivi": int((~vivants).sum())}
if (~vivants).sum() > 0:
    pv = np.zeros(vivants.sum())
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[vivants], y[vivants]):
        pv[te] = clone(MODELES[retenu]).fit(X[vivants].iloc[tr], y[vivants][tr]).predict_proba(X[vivants].iloc[te])[:, 1]
    sens["auc_sans_deces"] = round(float(roc_auc_score(y[vivants], pv)), 4)

sortie = dict(
    cohorte=dict(fichier=fichier, adultes=int(len(d)), evenements=int(y.sum()), taux_evenement=round(float(y.mean()), 3)),
    validation_croisee_repetee=cv,
    regle_de_choix="régression logistique sauf gain d'AUC >= 0,01 du gradient boosting en validation croisée",
    modele_retenu=retenu, performance_corrigee_optimisme=corrige,
    performance_hors_echantillon=hors_echantillon, equite=equite, sensibilite=sens)
json.dump(sortie, open("performances.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: sortie[k] for k in ("cohorte", "modele_retenu", "performance_corrigee_optimisme", "sensibilite")},
                 ensure_ascii=False, indent=1))

# Figures
coul = {"Régression logistique": "#2b5d63", "Gradient boosting": "#c0583e"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for nom, p in oof.items():
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color=coul[nom], lw=2, label=f"{nom} (AUC {roc_auc_score(y, p):.3f})")
    o = np.argsort(p)
    ax[1].plot(p[o], lowess(y, p, frac=2 / 3, it=0, return_sorted=False)[o], color=coul[nom], lw=2, label=nom)
ax[0].plot([0, 1], [0, 1], ":", color="grey")
ax[0].set(xlabel="1 - spécificité", ylabel="Sensibilité", title="Discrimination (hors échantillon, VC répétée)")
lim = float(np.quantile(p_oof, 0.99)) * 1.1
ax[1].plot([0, lim], [0, lim], ":", color="grey")
ax[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Risque prédit", ylabel="Fréquence observée (lissage)",
          title="Calibration (hors échantillon)")
seuils = np.linspace(0.05, 0.5, 46); pt = y.mean()
for nom, p in oof.items():
    ax[2].plot(seuils, [((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t) for t in seuils],
               color=coul[nom], lw=2, label=nom)
ax[2].plot(seuils, [pt - (1 - pt) * t / (1 - t) for t in seuils], color="#c8964f", lw=1.2, label="Tous")
ax[2].axhline(0, color="grey", ls=":", label="Aucun")
ax[2].set(ylim=(-0.02, pt * 1.05), xlabel="Seuil de risque", ylabel="Bénéfice net", title="Courbe de décision")
for a in ax:
    a.legend(frameon=False, fontsize=8); a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Synthea : hospitalisation ou urgences à 12 mois ({len(d)} adultes)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig("1 discrimination et calibration.png", dpi=160)

pi = permutation_importance(final, X, y, scoring="roc_auc", n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=VARS).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.barh(imp.index, imp.values, color="#3f7f86")
ax.set(xlabel="Perte d'AUC quand la variable est permutée", title=f"Importance des variables ({retenu.lower()})")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("2 importance des variables.png", dpi=160)

eq = pd.DataFrame(equite)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
yy = np.arange(len(eq))[::-1]
ax.errorbar(eq["o_sur_e"], yy, xerr=[eq["o_sur_e"] - eq["o_sur_e_ic95"].str[0], eq["o_sur_e_ic95"].str[1] - eq["o_sur_e"]],
            fmt="o", color="#2b5d63", capsize=3)
ax.axvline(1, color="grey", ls="--")
ax.set_yticks(yy)
ax.set_yticklabels([f"{ {'sexe': 'Sexe', 'quintile_revenu': 'Revenu'}[v]} · {g} (n={n}, AUC {a:.2f})"
                    for v, g, n, a in zip(eq["variable"], eq["groupe"], eq["n"], eq["auc"])], fontsize=8.5)
ax.set_xlabel("Rapport observé / attendu (IC 95 %) : 1 = bien calibré, > 1 = risque sous-estimé")
ax.set_title("Équité : calibration par sous-groupe (prédictions hors échantillon)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("3 equite par sous-groupe.png", dpi=160)
