import numpy as np
import os
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import f1_score, precision_score, recall_score

def load_values():
    train = np.load("data/train.npz", mmap_mode='r')  # évite de tout charger d’un coup
    X_train = train['X_train']
    y_train = train['y_train']
    
    X_test=np.load("data/test.npz", mmap_mode='r')
    X_test_npz=X_test['X_test']
    ids = X_test['ids']

    return X_train.astype(np.int16), y_train.astype(np.int16),X_test_npz.astype(np.int16),ids

def find_best_threshold(model, X_test, y_test, thresholds=np.arange(0.1, 0.9, 0.01)):
    y_proba = model.predict_proba(X_test)[:, 1].ravel()# probabilités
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
#Load values
X_train, y_train,X_test_npz,ids=load_values()


# Split pour validation 
X_train, X_test, y_train, y_test= train_test_split(X_train, y_train, test_size=0.2,random_state=42,shuffle=True, stratify=y_train)

#Reduction de dimension via PCA
n_samples, n_features = X_train.shape
print(f"Données initiales : {n_samples} échantillons, {n_features} features")

# --- Étape 1 : Sélection des features les plus variables
sample_size = min(1000, n_samples)
X_sample =X_train#X_train[:sample_size].astype(np.float32)
vt = VarianceThreshold(0.05)#threshold=0.055
vt.fit(X_sample)
support_mask = vt.get_support()
print(f"Features conservées après VarianceThreshold : {support_mask.sum()} / {n_features}")

X_train_selected = X_train[:, support_mask].astype(np.float32)
X_test_selected  = X_test[:, support_mask].astype(np.float32)
X_test_npz_selected=X_test_npz[:, support_mask].astype(np.float32)



# 2️⃣ Oversampling
ros = RandomOverSampler(random_state=42)
X_train_selected, y_train = ros.fit_resample(X_train_selected, y_train)
'''
from sklearn.feature_selection import SelectKBest, f_classif

selector = SelectKBest(f_classif, k=40000)
X_train_selected = selector.fit_transform(X_train_selected, y_train)
X_test_selected =selector.transform(X_test_selected)
X_test_npz_selected =selector.transform(X_test_npz_selected)
'''
#X_train_reduced, X_test_reduced, support_mask,X_test_npz_reduced=reduce_with_pca(X_train, X_test,X_test_npz, var_threshold=0.06)
#print(f"Avant SMOTE : {X_train_reduced.shape[0]} échantillons, Positifs : {sum(y_train==1)}")
#print(f"Après SMOTE : {X_train_res.shape[0]} échantillons, Positifs : {sum(y_train_res==1)}")
#print("Shape X_train: ",X_train_res.shape)
#print("Shape y_train: ",y_train_res.shape)
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier
import pandas as pd
'''
# --- 1. Logistic Regression ---
clf_logreg = LogisticRegression(max_iter=4000, class_weight='balanced', n_jobs=-1)
clf_logreg.fit(X_train_res, y_train_res)

y_pred_test_lr = clf_logreg.predict(X_test_reduced)
test_f1_lr = f1_score(y_test, y_pred_test_lr, average='macro')
print("=== Logistic Regression ===")
print(f"Test Macro F1-score: {test_f1_lr:.4f}\n")
'''


clf_lgb=LGBMClassifier(
    n_estimators=800,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    num_leaves=63,
    max_depth=6,  
    boosting_type='dart',
    class_weight='balanced',
    n_jobs=-1,
    verbose=2
)
'''
clf_lgb = LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.04,
    subsample=0.7,
    colsample_bytree=0.3,
    random_state=42,
    num_leaves=63,
    max_depth=6,  
    boosting_type='gbdt', #gbdt # dart
    class_weight='balanced',
    n_jobs=-1,
    verbose=2
)
'''


clf_lgb.fit(X_train_selected, y_train)

# --- Trouver le meilleur seuil sur le jeu de test ---
best_thresh = find_best_threshold(clf_lgb, X_test_selected , y_test)
# Appliquer le meilleur seuil
y_pred_proba_test_lgb = clf_lgb.predict_proba(X_test_selected )[:, 1]
y_pred_proba_train_lgb = clf_lgb.predict_proba(X_train_selected )[:, 1]
y_pred_test_lgb = (y_pred_proba_test_lgb >= best_thresh).astype(int)
y_pred_test_lgb_05 = (y_pred_proba_test_lgb >= 0.5).astype(int)
y_pred_train_lgb_05 = (y_pred_proba_train_lgb >= 0.5).astype(int)
test_f1_lgb = f1_score(y_test, y_pred_test_lgb, average='macro')
test_f1_lgb_05 = f1_score(y_test, y_pred_test_lgb_05, average='macro')
train_f1_lgb = f1_score(y_train, y_pred_train_lgb_05, average='macro')

print("=== LGBM (optimized threshold) ===")
print(f"Test Macro F1-score: {test_f1_lgb:.4f}\n")
print(f"Train Macro F1-score seuil à 0.5: {train_f1_lgb:.4f}\n")
print(f"Test Macro F1-score seuil 0.5: {test_f1_lgb_05 :.4f}\n")
# --- 3. Choisir le meilleur modèle ---




y_pred_proba_final = clf_lgb.predict_proba(X_test_npz_selected)[:, 1]
y_pred_final_best = (y_pred_proba_final >= best_thresh).astype(int)
y_pred_final_best_05 = (y_pred_proba_final >= 0.5).astype(int)




# --- 5. Création du DataFrame de soumission ---
submission_best = pd.DataFrame({
    'id': ids,
    'label': y_pred_final_best
})

submission_05 = pd.DataFrame({
    'id': ids,
    'label': y_pred_final_best_05
})

# --- 6. Sauvegarde ---
submission_best.to_csv(f"results/submission_lgbm_{best_thresh}_dart.csv", index=False)
submission_05.to_csv(f"results/submission_lgbm_0.5_dart.csv", index=False)

print(f"✅ Fichier 'submission_lgbm_{best_thresh}.csv' créé avec succès !")
print(submission_05.head())
print(submission_best.head())