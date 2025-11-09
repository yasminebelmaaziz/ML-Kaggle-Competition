import numpy as np
import os
import pandas as pd


import tensorflow as tf
from tensorflow.keras.models import load_model,Sequential
from tensorflow.keras.layers import Dense,Dropout

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import ADASYN
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from imblearn.over_sampling import SMOTE

## Version en 0.76

def load_values():
    train = np.load("data/train.npz", mmap_mode='r')  # évite de tout charger d’un coup
    X_train = train['X_train']
    y_train = train['y_train']
    
    X_test=np.load("data/test.npz", mmap_mode='r')
    X_test_npz=X_test['X_test']
    ids = X_test['ids']

    return X_train.astype(np.int16), y_train.astype(np.int16),X_test_npz.astype(np.int16),ids

#Load values
X_train, y_train,X_test_npz,ids=load_values()


# Split pour validation 
X_train, X_test, y_train, y_test= train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

#Reduction de dimension via PCA
def reduce_with_pca(X_train, X_test,X_test_npz_1, var_threshold=0.1):
    n_samples, n_features = X_train.shape
    print(f"Données initiales : {n_samples} échantillons, {n_features} features")

    # --- Étape 1 : Sélection des features les plus variables
    sample_size = min(700, n_samples)
    X_sample = X_train[:sample_size].astype(np.float32)
    vt = VarianceThreshold(threshold=var_threshold)
    vt.fit(X_sample)
    support_mask = vt.get_support()
    print(f"Features conservées après VarianceThreshold : {support_mask.sum()} / {n_features}")

    # --- Étape 2 : Standardisation
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train[:, support_mask].astype(np.float32))
    X_test_scaled  = scaler.transform(X_test[:, support_mask].astype(np.float32))
    X_test_npz_scaled  = scaler.transform(X_test_npz_1[:, support_mask].astype(np.float32))
    # --- Étape 3 : PCA
    max_components = min(X_train_scaled.shape[0], X_train_scaled.shape[1])
    print(f"Nombre de composantes PCA utilisées : {max_components}")
    pca = PCA(n_components=max_components)
    X_train_reduced = pca.fit_transform(X_train_scaled)
    X_test_reduced  = pca.transform(X_test_scaled)
    X_test_npz_reduced = pca.transform(X_test_npz_scaled)
    print(f"Réduction terminée : nouvelle forme {X_train_reduced.shape}")
    return X_train_reduced, X_test_reduced, support_mask,X_test_npz_reduced

X_train_reduced, X_test_reduced, support_mask,X_test_npz_reduced=reduce_with_pca(X_train, X_test,X_test_npz, var_threshold=0.1)

# Sur echantillonnage SMOTE
sm = ADASYN(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_reduced, y_train)

print(f"Avant SMOTE : {X_train_reduced.shape[0]} échantillons, Positifs : {sum(y_train==1)}")
print(f"Après SMOTE : {X_train_res.shape[0]} échantillons, Positifs : {sum(y_train_res==1)}")

if os.path.exists("my_model.h5"):
    model=load_model("my_model.h5")
else:
#Model MLP
    model=Sequential([
        Dense(1024,activation='relu',input_dim=X_train_res.shape[1]),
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
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_res), y=y_train_res)
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    model.summary()
    BATCH_SIZE = 128
    training_epochs = 3
    history = model.fit(X_train_res, y_train_res,
        epochs=training_epochs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        validation_split=0.1,
        verbose=2,
    class_weight=class_weight_dict)

    model.save("my_model.h5")

# Compute predictions and evaluate
y_pred_prob_test = model.predict(X_test_reduced)
y_pred_test = (y_pred_prob_test  > 0.5).astype(int)

y_pred_prob_train = model.predict(X_train_res)
y_pred_train = (y_pred_prob_train > 0.5).astype(int)

train_loss, train_acc, train_precision, train_recall = model.evaluate(X_train_res, y_train_res, verbose=0)
test_loss, test_acc, test_precision, test_recall = model.evaluate(X_test_reduced, y_test, verbose=0)

#Compute f_1 score
test_f1 = f1_score(y_test, y_pred_test, average='macro')
train_f1 = f1_score(y_train_res, y_pred_train, average='macro')

# Metrics sur un seuil de 0.5
print("Seuil à default de 0.5:")
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Train Precision: {train_precision:.4f}")
print(f"Train Recall: {train_recall:.4f}")
print(f"Train Macro F1-score: {train_f1:.4f}")

print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test Macro F1-score: {test_f1:.4f}")


# recherche du meilleur seuil de prediction
def find_best_threshold(model, X_test, y_test, thresholds=np.arange(0.1, 0.9, 0.01)):
    y_proba = model.predict(X_test).ravel()  # probabilités
    best_f1 = 0
    best_thresh = 0.5
    best_metrics = {}

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred,average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            best_metrics = {
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred)
            }

    print(f"Meilleur seuil : {best_thresh:.2f} -> F1: {best_f1:.4f}, "
          f"Precision: {best_metrics['precision']:.4f}, Recall: {best_metrics['recall']:.4f}")
    return best_thresh

best_thresh = find_best_threshold(model, X_test_reduced, y_test)

# Prédictions finales sur le meilleur seuil
y_proba = model.predict(X_test_reduced).ravel()
y_pred_test_seuil = (y_proba >= best_thresh).astype(int)

test_loss, test_acc, test_precision, test_recall = model.evaluate(X_test_reduced, y_pred_test_seuil, verbose=0)
test_f1 = f1_score(y_pred_test_seuil, y_pred_test, average='macro')

#Metrics d'évaluation sur le meilleur seuil
print(f"Ajustument du seuil à {best_thresh}:")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test Macro F1-score: {test_f1:.4f}")


# --- 2. Prédictions sur le jeu de test final ---
y_pred_prob_final = model.predict(X_test_npz_reduced)
y_pred_final = (y_pred_prob_final > best_thresh).astype(int).ravel()  # ravel() pour 1D

# --- 3. Création du DataFrame final ---
submission = pd.DataFrame({
    'id': ids,
    'label': y_pred_final
})


# --- 4. Sauvegarde en CSV ---
submission.to_csv("results/submission_predictions_3_2.csv", index=False)

print("✅ Fichier 'submission_predictions_3_2.csv' créé avec succès !")
print(submission.head())