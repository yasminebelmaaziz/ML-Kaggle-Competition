import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from sklearn.metrics import f1_score
from tensorflow.keras.models import load_model
import numpy as np
import os
import pandas as pd
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense,Dropout
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split



def load_values():
    train = np.load("train.npz", mmap_mode='r')  # évite de tout charger d’un coup
    X_train = train['X_train']
    y_train = train['y_train']
    
    X_test=np.load("test.npz", mmap_mode='r')
    X_test_npz=X_test['X_test']
    ids = X_test['ids']

    return X_train.astype(np.int16), y_train.astype(np.int16),X_test_npz.astype(np.int16),ids

X_train, y_train,X_test_npz,ids=load_values()


# Split pour validation si besoin
X_train, X_test, y_train, y_test= train_test_split(X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

def reduce_with_pca(X_train, X_test,X_test_npz_1, var_threshold=0.1):
    n_samples, n_features = X_train.shape
    print(f"🔍 Données initiales : {n_samples} échantillons, {n_features} features")

    # --- Étape 1 : Sélection des features les plus variables
    sample_size = min(700, n_samples)
    X_sample = X_train[:sample_size].astype(np.float32)
    vt = VarianceThreshold(threshold=var_threshold)
    vt.fit(X_sample)
    support_mask = vt.get_support()
    print(f"✅ Features conservées après VarianceThreshold : {support_mask.sum()} / {n_features}")

    # --- Étape 2 : Standardisation
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train[:, support_mask].astype(np.float32))
    X_test_scaled  = scaler.transform(X_test[:, support_mask].astype(np.float32))
    X_test_npz_scaled  = scaler.transform(X_test_npz_1[:, support_mask].astype(np.float32))
    # --- Étape 3 : PCA
    max_components = min(X_train_scaled.shape[0], X_train_scaled.shape[1])
    print(f"ℹ️ Nombre de composantes PCA utilisées : {max_components}")
    pca = PCA(n_components=max_components)
    X_train_reduced = pca.fit_transform(X_train_scaled)
    X_test_reduced  = pca.transform(X_test_scaled)
    X_test_npz_reduced = pca.transform(X_test_npz_scaled)
    print(f"🎯 Réduction terminée : nouvelle forme {X_train_reduced.shape}")
    return X_train_reduced, X_test_reduced, support_mask,X_test_npz_reduced

X_train_reduced, X_test_reduced, support_mask,X_test_npz_reduced=reduce_with_pca(X_train, X_test,X_test_npz, var_threshold=0.1)

sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_reduced, y_train)

print(f"Avant SMOTE : {X_train_reduced.shape[0]} échantillons, Positifs : {sum(y_train==1)}")
print(f"Après SMOTE : {X_train_res.shape[0]} échantillons, Positifs : {sum(y_train_res==1)}")

if os.path.exists("my_model.h5"):
    model=load_model("my_model.h5")
else:
#Encoding data
    model=Sequential([
        Dense(1024,activation='relu',input_dim=X_train_reduced.shape[1]),
        Dropout(0.2),
        Dense(512,activation='relu'),
        Dropout(0.2),
        Dense(256,activation='relu'),
        Dropout(0.2),
        Dense(128,activation='relu'),
        Dropout(0.2),
        Dense(64,activation='relu'),
        Dense(1, activation='sigmoid'),
        ])

    model.compile(optimizer='adam', loss='binary_crossentropy',metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
    model.summary()
    BATCH_SIZE = 256
    training_epochs = 3
    history = model.fit(
        X_train_reduced, y_train,
        epochs=training_epochs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        validation_split=0.1,
        verbose=2
    )
    model.save("my_model.h5")

y_pred_prob_test = model.predict(X_test_reduced)
y_pred_test = (y_pred_prob_test  > 0.5).astype(int)

y_pred_prob_train = model.predict(X_train_reduced)
y_pred_train = (y_pred_prob_train > 0.5).astype(int)

train_loss, train_acc, train_precision, train_recall = model.evaluate(X_train_reduced, y_train, verbose=0)
test_loss, test_acc, test_precision, test_recall = model.evaluate(X_test_reduced, y_test, verbose=0)
test_f1 = f1_score(y_test, y_pred_test, average='macro')
train_f1 = f1_score(y_train, y_pred_train, average='macro')

print("Seuil à default de 0.5:")
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Train Precision: {train_precision:.4f}")
print(f"Train Recall: {train_recall:.4f}")
print(f"Train Macro F1-score: {train_f1:.4f}")

print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test Macro F1-score: {test_f1:.4f}")

from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np

def find_best_threshold(model, X_test, y_test, thresholds=np.arange(0.1, 0.9, 0.01)):
    """
    Cherche le seuil optimal pour maximiser le F1-score sur le test.
    - model : modèle Keras entraîné
    - X_test : données de test
    - y_test : labels de test
    - thresholds : liste de seuils à tester
    """
    y_proba = model.predict(X_test).ravel()  # probabilités
    best_f1 = 0
    best_thresh = 0.5
    best_metrics = {}

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            best_metrics = {
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred)
            }

    print(f"✅ Meilleur seuil : {best_thresh:.2f} -> F1: {best_f1:.4f}, "
          f"Precision: {best_metrics['precision']:.4f}, Recall: {best_metrics['recall']:.4f}")
    return best_thresh

best_thresh = find_best_threshold(model, X_test_reduced, y_test)

# Prédictions finales
y_proba = model.predict(X_test_reduced).ravel()
y_pred_test_seuil = (y_proba >= best_thresh).astype(int)

test_loss, test_acc, test_precision, test_recall = model.evaluate(X_test_reduced, y_pred_test_seuil, verbose=0)
test_f1 = f1_score(y_pred_test_seuil, y_pred_test, average='macro')
print(f"Ajustument du seuil à {best_thresh}:")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test Macro F1-score: {test_f1:.4f}")


# --- 2. Prédictions ---
y_pred_prob_final = model.predict(X_test_npz_reduced)
y_pred_final = (y_pred_prob_final > best_thresh).astype(int).ravel()  # ravel() pour 1D

# --- 3. Création du DataFrame final ---
submission = pd.DataFrame({
    'id': ids,
    'label': y_pred_final
})


# --- 4. Sauvegarde en CSV ---
submission.to_csv("submission_predictions_1.csv", index=False)

print("✅ Fichier 'submission_predictions_1.csv' créé avec succès !")
print(submission.head())


