import os
import pandas as pd
pd.plotting.register_matplotlib_converters()
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, auc, ConfusionMatrixDisplay, roc_curve)

sns.set_theme(style="whitegrid", context="notebook")
os.makedirs("figures", exist_ok=True)


kepler_data_path = 'cumulative.csv'

kepler_data = pd.read_csv(kepler_data_path)

know = kepler_data[kepler_data['koi_disposition'] != 'CANDIDATE']
candidates = kepler_data[kepler_data['koi_disposition'] == 'CANDIDATE']


y = (know['koi_disposition'] == 'CONFIRMED').astype(int)
Clase_positiva = 1

features = [
    'koi_period', 'koi_time0bk', 'koi_impact', 'koi_duration',
    'koi_depth', 'koi_prad', 'koi_teq', 'koi_insol',
    'koi_model_snr', 'koi_tce_plnt_num', 'koi_steff',
    'koi_slogg', 'koi_srad', 'ra', 'dec', 'koi_kepmag'
]

X = know[features]
X_candidates = candidates[features]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)


classifiers = [
    ("MLP", make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    )),
    ("KNN", make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    )),
    ("DecisionTree", DecisionTreeClassifier(random_state=42)),
    ("XGBoost", XGBClassifier(random_state=42, eval_metric='logloss')),
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
trained_models = {}

for name, clf in classifiers:
    #Cross validation
    cv_out = cross_validate(
        clf, X_train, y_train,
        cv=cv,
        scoring=['roc_auc', 'f1', 'accuracy'],
        return_train_score=True
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    trained_models[name] = clf
    results.append({
        "model": name,
        "cv_train_auc": cv_out["train_roc_auc"].mean(),
        "cv_val_auc":   cv_out["test_roc_auc"].mean(),
        "cv_val_std":   cv_out["test_roc_auc"].std(),
        "test_auc":     roc_auc_score(y_test, y_prob),
        "test_f1":      f1_score(y_test, y_pred, pos_label=Clase_positiva, zero_division=0), # type: ignore
        "test_prec":    precision_score(y_test, y_pred, pos_label=Clase_positiva, zero_division=0), # type: ignore
        "test_rec":     recall_score(y_test, y_pred, pos_label=Clase_positiva, zero_division=0), # type: ignore
        "test_acc":     accuracy_score(y_test, y_pred),
        "fit_time_s":   cv_out["fit_time"].mean(),
    })

#    results_df = pd.DataFrame(results).sort_values(by="test_auc", ascending=False)
#    print(results_df.to_string(index=False, float_format="%.4f"))

# Mapa físico de las señales
plt.figure(figsize=(8,5))
sns.scatterplot(
    data=know, # type: ignore
    x="koi_period",
    y="koi_prad",
    hue="koi_disposition",
    palette={"FALSE POSITIVE": "#bdbdbd", "CONFIRMED": "#e6550d"},
    alpha=0.45,
    s=14,
    linewidth=0,
)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Periodo orbital (días)")
plt.ylabel("Tamaño del planeta (radios terrestres)")
plt.title("Señales de NASA Kepler: Planetas confirmados vs. Falsos positivos")
plt.legend(title="")
sns.despine()
plt.tight_layout()
plt.savefig("figures/01_kepler_signals.png", dpi=300)
plt.show()
