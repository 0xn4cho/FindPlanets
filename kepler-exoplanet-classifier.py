import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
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
