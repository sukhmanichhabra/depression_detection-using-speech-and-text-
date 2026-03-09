"""metrics.py — evaluation metrics for depression detection"""
import numpy as np
from sklearn.metrics import accuracy_score,roc_auc_score,f1_score,precision_score,recall_score,confusion_matrix

def compute_all_metrics(y_true, y_pred_prob, threshold=0.5):
    y_pred=(np.array(y_pred_prob)>=threshold).astype(int); y_true=np.array(y_true).astype(int)
    return {
        "accuracy": accuracy_score(y_true,y_pred),
        "f1": f1_score(y_true,y_pred,zero_division=0),
        "precision": precision_score(y_true,y_pred,zero_division=0),
        "recall": recall_score(y_true,y_pred,zero_division=0),
        "auc": roc_auc_score(y_true,y_pred_prob) if len(set(y_true))>1 else 0.5,
        "confusion": confusion_matrix(y_true,y_pred).tolist(),
    }

def rmse(y_true,y_pred):
    return np.sqrt(np.mean((np.array(y_true)-np.array(y_pred))**2))
