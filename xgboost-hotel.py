import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('hotel_bookings.csv')

df = df.drop(columns=['reservation_status', 'reservation_status_date', 'country'])

df['children'] = df['children'].fillna(0)
df['agent'] = df['agent'].fillna(0)
df['company'] = df['company'].fillna(0)

df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=['is_canceled'])
y = df['is_canceled']

X_train_hotel, X_test_hotel, y_train_hotel, y_test_hotel = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_amostra, _, y_amostra, _ = train_test_split(
    X_train_hotel,
    y_train_hotel,
    train_size=10000,
    random_state=42,
    stratify=y_train_hotel
)

scale_pos_weight = (y_amostra == 0).sum() / (y_amostra == 1).sum()

grid_xgb = RandomizedSearchCV(
    XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=42, n_jobs=-1),
    {
        'n_estimators': [50, 100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1, 0.3],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.8, 1.0]
    },
    n_iter=20,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    random_state=42
)

print("\nXGBoost")
grid_xgb.fit(X_amostra, y_amostra)
best_model_xgb = grid_xgb.best_estimator_

print("Melhores parâmetros:", grid_xgb.best_params_)

y_pred_xgb_treino = best_model_xgb.predict(X_amostra)

print("Acurácia treino:", accuracy_score(y_amostra, y_pred_xgb_treino))
print("Precisão treino:", precision_score(y_amostra, y_pred_xgb_treino))
print("Revocação treino:", recall_score(y_amostra, y_pred_xgb_treino))
print("F1 treino:", f1_score(y_amostra, y_pred_xgb_treino))
print("\nMatriz de confusão treino:")
print(confusion_matrix(y_amostra, y_pred_xgb_treino))
print("\nRelatório de classificação treino:")
print(classification_report(y_amostra, y_pred_xgb_treino))

y_pred_xgb = best_model_xgb.predict(X_test_hotel)

print("Acurácia teste:", accuracy_score(y_test_hotel, y_pred_xgb))
print("Precisão teste:", precision_score(y_test_hotel, y_pred_xgb))
print("Revocação teste:", recall_score(y_test_hotel, y_pred_xgb))
print("F1 teste:", f1_score(y_test_hotel, y_pred_xgb))
print("\nMatriz de confusão teste:")
print(confusion_matrix(y_test_hotel, y_pred_xgb))
print("\nRelatório de classificação teste:")
print(classification_report(y_test_hotel, y_pred_xgb))



# ilustrações

scaler_viz = StandardScaler()
X_amostra_scaled = scaler_viz.fit_transform(X_amostra)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_amostra_scaled)

best_params = grid_xgb.best_params_
xgb_viz = XGBClassifier(
    n_estimators=best_params['n_estimators'],
    learning_rate=best_params['learning_rate'],
    max_depth=best_params['max_depth'],
    subsample=best_params['subsample'],
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42
)
xgb_viz.fit(X_pca, y_amostra)

x_min, x_max = X_pca[:, 0].min() - 0.5, X_pca[:, 0].max() + 0.5
y_min, y_max = X_pca[:, 1].min() - 0.5, X_pca[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
Z = xgb_viz.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(10, 7))
plt.contourf(xx, yy, Z, alpha=0.25, cmap='RdBu')
plt.contour(xx, yy, Z, colors='k', linewidths=0.8)
plt.scatter(X_pca[y_amostra == 0, 0], X_pca[y_amostra == 0, 1], label='Não cancelado', alpha=0.3, s=10)
plt.scatter(X_pca[y_amostra == 1, 0], X_pca[y_amostra == 1, 1], label='Cancelado', alpha=0.3, s=10)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title(f'XGBoost Hotel (lr={best_params["learning_rate"]}, max_depth={best_params["max_depth"]}) - Fronteira de decisão (PCA 2D)')
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()
