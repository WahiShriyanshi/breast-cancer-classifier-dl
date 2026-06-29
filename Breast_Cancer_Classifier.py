import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print("=" * 45)
print("DATASET LOADED")
print("=" * 45)
print(f"Shape        : {df.shape}")
print(f"Features     : {df.shape[1] - 1}")
print(f"Samples      : {df.shape[0]}")
print(f"Classes      : {df['target'].nunique()}")
print(f"\nClass distribution:")
print(f"  Benign (1)   : {(df['target'] == 1).sum()}")
print(f"  Malignant (0): {(df['target'] == 0).sum()}")

print("\n" + "=" * 45)
print("MISSING VALUE CHECK")
print("=" * 45)
missing = df.isnull().sum().sum()
print(f"Total missing values: {missing}")
if missing == 0:
    print("No missing values found. Dataset is clean.")
else:
    df.fillna(df.mean(), inplace=True)
    print(f"Missing values filled with column mean.")

print("\n" + "=" * 45)
print("CATEGORICAL VARIABLE CHECK")
print("=" * 45)
cat_cols = df.select_dtypes(include='object').columns.tolist()
if len(cat_cols) == 0:
    print("No categorical columns found.")
    print("All features are numeric. No encoding needed.")
else:
    print(f"Categorical columns found: {cat_cols}")

X = df.drop('target', axis=1).values
y = df['target'].values
print("\n" + "=" * 45)
print("FEATURES & LABELS SEPARATED")
print("=" * 45)
print(f"X shape (features) : {X.shape}")
print(f"y shape (labels)   : {y.shape}")

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print("\n" + "=" * 45)
print("DATASET SPLIT")
print("=" * 45)
print(f"Training set   : {X_train.shape[0]} samples ({round(X_train.shape[0]/len(X)*100)}%)")
print(f"Validation set : {X_val.shape[0]} samples ({round(X_val.shape[0]/len(X)*100)}%)")
print(f"Test set       : {X_test.shape[0]} samples ({round(X_test.shape[0]/len(X)*100)}%)")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

print("\n" + "=" * 45)
print("FEATURES NORMALIZED (StandardScaler)")
print("=" * 45)
print(f"Mean (train) : {X_train.mean().round(4)}")
print(f"Std  (train) : {X_train.std().round(4)}")
print("\nDataset preparation complete!")
print("X_train, X_val, X_test, y_train, y_val, y_test are ready.")
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

model = Sequential([
    Input(shape=(30,)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.summary()

print("\n" + "=" * 45)
print("MODEL ARCHITECTURE SUMMARY")
print("=" * 45)
print(f"Input neurons     : 30  (one per feature)")
print(f"Hidden layer 1    : 128 neurons  | ReLU")
print(f"Hidden layer 2    : 64  neurons  | ReLU")
print(f"Hidden layer 3    : 32  neurons  | ReLU")
print(f"Output layer      : 1   neuron   | Sigmoid")
print(f"Loss function     : Binary Crossentropy")
print(f"Optimizer         : Adam")
print("=" * 45)
print("Model design complete!")
from tensorflow.keras.callbacks import EarlyStopping

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n" + "=" * 45)
print("MODEL COMPILATION")
print("=" * 45)
print(f"Optimizer         : Adam")
print(f"Loss function     : Binary Crossentropy")
print(f"Metric            : Accuracy")

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

print("\n" + "=" * 45)
print("MODEL TRAINING STARTED")
print("=" * 45)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

print("\n" + "=" * 45)
print("MODEL TRAINING COMPLETE")
print("=" * 45)
print(f"Total epochs run  : {len(history.history['loss'])}")
print(f"Final train loss  : {history.history['loss'][-1]:.4f}")
print(f"Final val loss    : {history.history['val_loss'][-1]:.4f}")
print(f"Final train acc   : {history.history['accuracy'][-1]:.4f}")
print(f"Final val acc     : {history.history['val_accuracy'][-1]:.4f}")
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print("\n" + "=" * 45)
print("PERFORMANCE EVALUATION ON TEST SET")
print("=" * 45)
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")

print("\n" + "=" * 45)
print("CLASSIFICATION REPORT")
print("=" * 45)
print(classification_report(y_test, y_pred,
      target_names=['Malignant', 'Benign']))

print("\n" + "=" * 45)
print("CONFUSION MATRIX")
print("=" * 45)
cm = confusion_matrix(y_test, y_pred)
print(f"                Predicted")
print(f"                Malignant  Benign")
print(f"Actual Malignant   {cm[0][0]}        {cm[0][1]}")
print(f"Actual Benign      {cm[1][0]}        {cm[1][1]}")
print(f"\nTrue Positives  (Benign correct)    : {cm[1][1]}")
print(f"True Negatives  (Malignant correct) : {cm[0][0]}")
print(f"False Positives (Malignant as Benign): {cm[0][1]}")
print(f"False Negatives (Benign as Malignant): {cm[1][0]}")
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss', color='blue')
plt.plot(history.history['val_loss'], label='Val Loss', color='orange')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('loss_accuracy_curves.png', dpi=150, bbox_inches='tight')
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'])
plt.title('Confusion Matrix Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nAll 5 steps complete! Project is done.")