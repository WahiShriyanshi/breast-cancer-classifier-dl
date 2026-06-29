# 🎗️ Breast Cancer Classifier

A Feedforward Neural Network (MLP) built to classify breast tumors as **Malignant** or **Benign** using the Wisconsin Breast Cancer Dataset.

---

## 📌 Problem Statement
Binary classification of breast tumors using deep learning — predicting whether a tumor is malignant (cancerous) or benign (non-cancerous).

---

## 📊 Dataset
- **Source:** Wisconsin Breast Cancer Dataset (sklearn)
- **Samples:** 569
- **Features:** 30 (radius, texture, perimeter, area, etc.)
- **Classes:** Malignant (0), Benign (1)

---

## 🧠 Model Architecture

| Layer | Neurons | Activation |
|-------|---------|------------|
| Input | 30 | — |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Hidden Layer 3 | 32 | ReLU |
| Output | 1 | Sigmoid |

- **Loss Function:** Binary Crossentropy
- **Optimizer:** Adam
- **Early Stopping:** Patience = 10

---

## 📈 Results

| Metric | Score |
|--------|-------|
| Accuracy | 94% |
| Precision | 95% |
| Recall | 94% |
| F1-Score | 94% |

---

## 🛠️ Technologies Used
- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn

---

## 🚀 How to Run

**1. Install dependencies:**
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

**2. Run the project:**
```bash
python Breast_Cancer_Classifier.py
```

---

## 📂 Project Structure
```
breast-cancer-classifier-dl/
├── Breast_Cancer_Classifier.py   
├── confusion_matrix.png          
├── loss_accuracy_curves.png      
└── README.md                     
```
