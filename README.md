# CDC Diabetes Risk Predictor: Traditional ML vs. Deep Learning

**Authors:** Shatlyn Henriquez & Alyssa Grullon  
**Course:** CSC 466 – Artificial Intelligence & Machine Learning (Farmingdale State College)

## Overview
This project compares a **Traditional Machine Learning** model (Random Forest) against a **Deep Learning** model (PyTorch Multilayer Perceptron) and a **Simple Baseline** (Dummy Classifier) to predict diabetes risk from tabular health survey data. 

Because only ~14% of individuals in the dataset have diabetes, accuracy alone is misleading. Our evaluation focuses on **Recall**, **F1-Score**, and **ROC-AUC**, prioritizing the identification of at-risk patients for early medical screening.

## Dataset
* **Source:** [CDC Diabetes Health Indicators Dataset](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) (UCI Machine Learning Repository, ID: `891`)
* **Size:** 253,680 total rows and 21 health/lifestyle features (e.g., `BMI`, `HighBP`, `HighChol`, `GenHlth`, `Age`, `PhysActivity`).
* **Subsampling & Split:** We used a stratified 50,000-row subsample (`random_state=42`) to preserve the original 86% / 14% class ratio while keeping training fast. Data was split into 80% training pool / 20% untouched test set, with the training pool further split 85% / 15% into train and validation sets. Features were scaled using `StandardScaler` fit strictly on the training set to prevent data leakage.
* **How to Obtain:** No manual download is required. The notebook automatically fetches the dataset directly from UCI using the `ucimlrepo` Python package.

## Dependencies
* Python 3.8+
* `ucimlrepo`
* `pandas`
* `numpy`
* `matplotlib`
* `scikit-learn`
* `torch` (PyTorch)

## How to Run

### Option A: Google Colab (Recommended)
1. Upload `Diabetes_Predictor.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Run the cells in order from top to bottom (or click **Runtime → Run all**).
3. The first cell automatically installs `ucimlrepo`, and all remaining libraries (`scikit-learn`, `torch`, `pandas`, `matplotlib`) are pre-installed in Colab.

### Option B: Local Jupyter Notebook / VS Code
1. Install the required packages:
   ```bash
   pip install ucimlrepo pandas numpy matplotlib scikit-learn torch
   ```
2. Open `Diabetes_Predictor.ipynb` in Jupyter Notebook or VS Code.
3. Run all cells from top to bottom. Total runtime is under 1 minute on a standard CPU.

## Final Test Set Results (10,000 Unseen Patients)

### Model Performance
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy Baseline** | 86.1% | 0.0% | 0.0% | 0.00 | 0.50 |
| **Random Forest** *(100 trees, depth 8)* | 74.0% | **32.1%** | 77.6% | **0.45** | 0.84 |
| **Deep Learning MLP** *(21→64→32→1)* | 70.2% | 29.8% | **83.9%** | 0.44 | **0.84** |

### Speed Comparison
| Model | Training Time | Prediction Time (10k rows) |
| :--- | :---: | :---: |
| **Dummy Baseline** | < 0.01 s | < 0.01 s |
| **Random Forest** | **1.10 s** | 0.27 s |
| **Deep Learning MLP** | 4.99 s | **0.01 s** |

## Key Takeaways & Error Analysis
* **Baseline Trap:** The Dummy Baseline achieved 86.1% accuracy simply by predicting "No Diabetes" for everyone, resulting in 0% Recall.
* **Model Tradeoffs:** Both trained models performed closely (~0.84 ROC-AUC) without overfitting. **Random Forest** achieved the highest F1-Score (0.4537) and trained ~4.5x faster, while the **PyTorch MLP** achieved higher Recall (83.9% vs. 77.6%) and predicted much faster.
* **Error Analysis & Limitation:** Both models missed 215 diabetic patients on the test set. Inspecting these false negatives showed patients who appeared healthy on paper (normal BMI, no high cholesterol, good self reported general health), highlighting the main limitation of relying on self-reported survey data without clinical blood tests (such as A1C).
