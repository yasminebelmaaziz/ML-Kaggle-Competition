import numpy as np
import os
import pandas as pd



from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE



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
X_train, X_test, y_train, y_test= train_test_split(X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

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
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_reduced, y_train)

print(f"Avant SMOTE : {X_train_reduced.shape[0]} échantillons, Positifs : {sum(y_train==1)}")
print(f"Après SMOTE : {X_train_res.shape[0]} échantillons, Positifs : {sum(y_train_res==1)}")


#Model random Forest
random_forest = RandomForestClassifier(random_state=0)

param_grid_random_forest = {
    'n_estimators': [10,100,300] ,
    'max_depth': [None,20] ,
    'bootstrap': [True,False],
}

# Step 3: Assign scorer to 'accuracy'
scorer = 'accuracy' # TODO


# Step 4: Perform grid search for each model using 9-fold StratifiedKFold cross-validation
def perform_grid_search(model, X_train, y_train, params):
    # Define the cross-validation strategy
    strat_kfold = StratifiedKFold(n_splits=10) # TODO

    # Grid search for the model
    grid_search = GridSearchCV(model,params,cv=strat_kfold,scoring=scorer,verbose=2) # TODO
    # TODO fit to the data
    grid_search.fit(X_train, y_train)
    best_param = grid_search.best_params_ # TODO
    best_score = grid_search.best_score_ # TODO
    print("Best parameters are:", best_param)
    print("Best score is:", best_score)

    # Return the fitted grid search objects
    return grid_search, best_param, best_score

grid_random_forest, best_params_random_forest, best_score_random_forest  = perform_grid_search(random_forest,X_train_res,y_train_res,param_grid_random_forest) # TODO
random_forest_final=RandomForestClassifier(**best_params_random_forest,random_state=0)
random_forest_final.fit(X_train_res,y_train_res)
y_pred_test=random_forest_final.predict(X_test_reduced)
y_pred_train=random_forest_final.predict(X_train_res)

train_precision, train_recall=precision_score(y_pred_train,y_train_res),recall_score(y_pred_train,y_train_res)
test_precision, test_recall = precision_score(y_pred_test,y_test),recall_score(y_pred_test,y_test)
                                                                               



#Compute f_1 score
test_f1 = f1_score(y_test, y_pred_test, average='macro')
train_f1 = f1_score(y_train, y_pred_train, average='macro')

print(" RESULTATS RANDOM FOREST:")
print(f"Train Precision: {train_precision:.4f}")
print(f"Train Recall: {train_recall:.4f}")
print(f"Test Macro F1-score: {train_f1:.4f}")

print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test Macro F1-score: {test_f1:.4f}")