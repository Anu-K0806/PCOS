from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from plot_confusion_matrix import plot_confusion_matrix

def evaluate_model(model, X_test, y_test, confusion_matrix_path: Path | None = None):
    predictions = model.predict(X_test)
    
    # For binary classification
    y_pred_binary = (predictions[0] > 0.5).astype(int)
    
    print("PCOS Detection Report:")
    print(classification_report(y_test[0], y_pred_binary))
    
    # For multiclass classification
    y_pred_multi = np.argmax(predictions[1], axis=1)
    
    print("\nPCOS Type Classification Report:")
    print(classification_report(y_test[1], y_pred_multi))
    
    # Confusion matrix
    cm = confusion_matrix(y_test[1], y_pred_multi)
    
    labels = [f"Type {int(label)}" for label in sorted(np.unique(y_test[1]))]
    output_path = confusion_matrix_path or Path("artifacts/confusion_matrix.png")
    plot_confusion_matrix(labels=labels, matrix=cm, output_path=output_path)
    print(f"Confusion matrix saved to {output_path.resolve()}")