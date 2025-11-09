import numpy as np
import os
import pandas as pd


import tensorflow as tf
from tensorflow.keras.models import load_model,Sequential
from tensorflow.keras.layers import Dense,Dropout,LeakyReLU,ReLU
from tensorflow.keras import regularizers
from imblearn.over_sampling import SMOTE, KMeansSMOTE
from imblearn.combine import SMOTEENN
from sklearn.utils.class_weight import compute_class_weight

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score,accuracy_score

from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from process_data import load_values,reduce_with_pca,preprocess_with_smote_pca


skf = StratifiedKFold(n_splits=7, shuffle=True)


#Load values
X_train, y_train,X_test_npz,ids=load_values()
print("Taille données brutes:",X_train.shape)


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

    print(f"Meilleur seuil : {best_thresh:.2f} -> F1-macro: {best_f1:.4f}, "
          f"Precision: {best_metrics['precision']:.4f}, Recall: {best_metrics['recall']:.4f}")
    return best_thresh


# Split pour validation 
#X_train, X_test, y_train, y_test= train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

# Version Simple du modele MLP realu

f1_scores = []
accuracies = []
precisions = []
recalls = []
f1_per_classe_dict={}
threshold_list=[]
for fold, (train_index, test_index) in enumerate(skf.split(X_train, y_train)):
        print(f"\n===== Fold {fold+1} / 7 =====")

        # Séparer les données du fold
        X_tr, X_te = X_train[train_index], X_train[test_index]
        y_tr, y_te = y_train[train_index], y_train[test_index]

        # Réduction via PCA
        #X_tr_reduced, X_te_reduced, support_mask= reduce_with_pca(X_tr, X_te, var_threshold=0.1)
        X_final,y_final, X_te_final, support_mask=preprocess_with_smote_pca(X_tr, y_tr, X_te, var_threshold=0.1)


        '''
        print("Forme finale :", X_final.shape, y_final.shape)
        print(f"Avant SMOTE : {X_tr_reduced.shape[0]} échantillons,Shape globale:{X_tr_reduced.shape} ")
        print(f"Après SMOTE : {X_tr_res.shape[0]} échantillons, Shape globale:{X_tr_res.shape }")
        print(f"Après SMOTEEN + KMeansSMOTE: {X_final.shape[0]} échantillons, Shape globale:{X_final.shape }")
        '''
        # Modèle MLP
        model=Sequential([
        Dense(1024,activation='relu',input_dim=X_final.shape[1]),
        Dropout(0.2),
        Dense(512,activation='relu'),
        Dropout(0.2),
        Dense(256,activation='relu'),
        Dropout(0.2),
        Dense(128,activation='relu'),
        Dropout(0.2),
        Dense(64,activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid'),
        ])
        model.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy',tf.keras.metrics.Precision()])
        
        class_weights = compute_class_weight('balanced', classes=np.unique(y_final), y=y_final)
        class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

        model.fit(X_final, y_final,
          epochs=3,
          batch_size=128,
          shuffle=True,
          verbose=2,
          class_weight=class_weight_dict)

        # Recherche meilleur seuil ed prediction
        best_threshold=find_best_threshold(model,X_te_final,y_te)
        threshold_list.append(best_threshold)
        # Prédictions sur le fold de test
        y_pred_prob = model.predict(X_te_final)
        y_pred = (y_pred_prob > best_threshold).astype(int)
        

        # Évaluation
        f1 = f1_score(y_te, y_pred, average='macro')
        test_acc = accuracy_score(y_te, y_pred)
        test_precision = precision_score(y_te, y_pred)
        test_recall = recall_score(y_te, y_pred)
        f1_per_class = f1_score(y_te, y_pred, average=None)
        print("F-1 per test class:",f1_per_class)
        f1_per_classe_dict[fold+1]=f1_per_class
                
        f1_scores.append(f1)
        accuracies.append(test_acc)
        precisions.append(test_precision)
        recalls.append(test_recall)

        print(f"Fold {fold+1}: acc={test_acc:.3f}, prec={test_precision:.3f}, rec={test_recall:.3f}, f1-Macro={f1:.3f}")
        

print("\n===== Résultats globaux du modèle suite au K-cross validation =====")
print(f"Accuracy moyenne   : {np.mean(accuracies):.3f}")
print(f"Précision moyenne  : {np.mean(precisions):.3f}")
print(f"Rappel moyen  : {np.mean(recalls):.3f}")
print(f"F1-Macro-score moyen  : {np.mean(f1_scores):.3f}")
print(f"Threshold  Median: {np.median(threshold_list)}")
print("F1-score per class for each fold:",f1_per_classe_dict)

# Process all training data and test data
X_tr_final, y_tr_final, X_test_npz_reduced, support_mask = preprocess_with_smote_pca(X_train, y_train, X_test_npz, var_threshold=0.1)

model=Sequential([
        Dense(1024,activation='relu',input_dim=X_tr_final.shape[1]),
        Dropout(0.2),
        Dense(512,activation='relu'),
        Dropout(0.2),
        Dense(256,activation='relu'),
        Dropout(0.2),
        Dense(128,activation='relu'),
        Dropout(0.2),
        Dense(64,activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid'),
Dense(1, activation='sigmoid'),
])
model.compile(optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy',tf.keras.metrics.Precision()])

class_weights = compute_class_weight('balanced', classes=np.unique(y_tr_final), y=y_tr_final)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

model.fit(X_tr_final, y_tr_final,
    epochs=3,
    batch_size=128,
    shuffle=True,
    verbose=2,
    class_weight=class_weight_dict)

# --- 2. Prédictions sur le jeu de test final ---
y_pred_prob_final = model.predict(X_test_npz_reduced)
y_pred_final = (y_pred_prob_final > np.median(threshold_list)).astype(int).ravel()  # prendre la médianne des threshold

# --- 3. Création du DataFrame final ---
submission = pd.DataFrame({
    'id': ids,
    'label': y_pred_final
})


# --- 4. Sauvegarde en CSV ---
submission.to_csv("results/submission_predictions_avec_median.csv", index=False)

print("✅ Fichier 'submission_predictions_avec_median.csv' créé avec succès !")
print(submission.head())