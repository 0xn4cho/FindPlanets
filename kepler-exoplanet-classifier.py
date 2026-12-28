import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, auc, ConfusionMatrixDisplay, roc_curve)

kepler_data_path = 'cumulative.csv'

kepler_data = pd.read_csv(kepler_data_path)

know = kepler_data[kepler_data['koi_disposition'] != 'CANDIDATE']
candidates = kepler_data[kepler_data['koi_disposition'] == 'CANDIDATE']

y = know['koi_disposition']

features = [
    'koi_period', 'koi_time0bk', 'koi_impact', 'koi_duration',
    'koi_depth', 'koi_prad', 'koi_teq', 'koi_insol',
    'koi_model_snr', 'koi_tce_plnt_num', 'koi_steff',
    'koi_slogg', 'koi_srad', 'ra', 'dec', 'koi_kepmag'
]

X = know[features]
X_candidates = candidates[features]


kepler_model= DecisionTreeRegressor(random_state = 1)

kepler_model.fit(X, y)

print("Predicciones")
print(X.head())
print("Las predicciones son")
print(kepler_model.predict(X.head()))
