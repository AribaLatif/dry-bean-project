# Dry Bean Variety Prediction Using Machine Learning

**Student:** Ariba Latif
**Registration No:** FA24-BBD-095
**Project type:** Multiclass classification, final year / semester project

This project predicts which of **seven registered dry bean varieties** a bean belongs to, using 16 shape and size measurements calculated from camera images. It includes:

- a Jupyter notebook with exploration, preprocessing, five models, evaluation and interpretation,
- a training script that produces the saved model and all result files,
- a Streamlit web app that makes real predictions with the saved model.

---

## 1. Dataset

| Item | Details |
|---|---|
| Name | Dry Bean Dataset |
| Developed by | Murat Koklu and Ilker Ali Ozkan, Faculty of Technology, Selcuk University, Turkey |
| Original source | https://www.muratkoklu.com/datasets/ (also listed on the UCI Machine Learning Repository: https://archive.ics.uci.edu/ml/datasets/Dry+Bean+Dataset) |
| File used | `data/Dry_Bean_Dataset.xlsx` (copied from the `archive.zip` provided by the student) |
| Rows / columns | 13,611 rows, 17 columns (16 features + `Class`) |
| Data type | Structured and fully numerical. The only categorical column is the target label. This is **not** a text/NLP dataset. |
| Missing values | None |
| Exact duplicate rows | 68 (all in the HOROZ class); removed before training, leaving 13,543 rows |
| Target classes | BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA |

**Citation (please cite if you use this dataset):**
Koklu, M. and Ozkan, I.A. (2020). *Multiclass Classification of Dry Beans Using Computer Vision and Machine Learning Techniques.* Computers and Electronics in Agriculture, 174, 105507. DOI: https://doi.org/10.1016/j.compag.2020.105507

**Licence and redistribution:** The dataset file is included so the project runs without a separate download. The UCI listing for this dataset states the CC BY 4.0 licence, which allows sharing with attribution. Check the source page above before publishing the project more widely.

### The 16 features

| Feature | Meaning |
|---|---|
| Area | Number of pixels inside the bean |
| Perimeter | Length of the bean outline |
| MajorAxisLength | Length of the longest line through the bean |
| MinorAxisLength | Length of the shortest line across the bean |
| AspectRation | Major axis ÷ minor axis (spelling as in the source file) |
| Eccentricity | How stretched the bean is (0 = circle, 1 = very long) |
| ConvexArea | Area of the smallest convex shape covering the bean |
| EquivDiameter | Diameter of a circle with the same area |
| Extent | Bean area ÷ area of its bounding box |
| Solidity | Bean area ÷ convex area |
| roundness | (4πA) ÷ P², how close to a circle |
| Compactness | Equivalent diameter ÷ major axis |
| ShapeFactor1–4 | Four formula-based shape indices |

---

## 2. Project structure

```
Dry_Bean_Classification_Project/
│
├── data/
│   └── Dry_Bean_Dataset.xlsx        # original dataset
│
├── models/
│   ├── best_model.joblib            # trained best pipeline (scaler + classifier)
│   ├── label_encoder.joblib         # maps class numbers back to bean names
│   ├── feature_names.json           # the 16 feature names in training order
│   └── best_model_info.json         # which model was chosen, its settings and scores
│
├── notebooks/
│   └── model_training.ipynb         # full notebook with outputs and interpretation
│
├── results/                         # all tables, charts and logs (see section 6)
│
├── app.py                           # Streamlit web application
├── train_model.py                   # training script (creates models/ and results/)
├── eda.py                           # exploration charts (class distribution, distributions, correlation)
├── requirements.txt                 # exact Python package versions
└── README.md                        # this file
```

---

## 3. Method (short version)

1. **Cleaning:** remove the 68 exact duplicate rows before splitting, so no bean can appear in both training and test data.
2. **Split:** 80% training (10,834 rows) and 20% testing (2,709 rows), **stratified** so every class keeps its share. Random seed 42.
3. **Preprocessing:** `StandardScaler` inside each pipeline for models that need it (Logistic Regression, SVM, KNN). Trees skip scaling. The scaler is fitted only on training data.
4. **Models:** Logistic Regression, Decision Tree, Random Forest, SVM (RBF kernel) and KNN, each tuned with `GridSearchCV` (5-fold cross-validation on the training set, scored by macro F1).
5. **Evaluation:** every tuned model is scored once on the same test set using accuracy, precision, recall and F1 (macro and weighted), plus confusion matrices.
6. **Selection:** the best model is the one with the highest **cross-validated macro F1 on training data**. The test set is not used for selection.

---

## 4. Results (actual run, full deduplicated dataset)

Test set: 2,709 beans. Sorted by macro F1.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | CV macro F1 (train) |
|---|---|---|---|---|---|---|
| **SVM** | **0.9236** | **0.9356** | **0.9340** | **0.9347** | 0.9236 | **0.9438** |
| Random Forest | 0.9199 | 0.9330 | 0.9302 | 0.9315 | 0.9199 | 0.9364 |
| Logistic Regression | 0.9206 | 0.9324 | 0.9299 | 0.9310 | 0.9208 | 0.9368 |
| KNN | 0.9133 | 0.9277 | 0.9239 | 0.9254 | 0.9134 | 0.9370 |
| Decision Tree | 0.9051 | 0.9204 | 0.9194 | 0.9197 | 0.9052 | 0.9236 |

**Selected model: SVM** (RBF kernel, C = 10, gamma = "scale"). It has the highest CV macro F1, the highest test accuracy, the highest macro precision and the highest macro F1.

**Hardest classes:** SIRA has the lowest F1 for every model. Most errors are between SIRA and DERMASON, because their shapes are very similar. BOMBAY is the easiest class (F1 about 1.00).

**Sample-size option (1,000 records):** The brief mentions a stratified sample of exactly 1,000 records. The script supports this with one setting (`SAMPLE_SIZE = 1000` in `train_model.py`). I tested that option in a separate copy, so the main results above were not changed. With 1,000 records, all seven classes are present (BOMBAY has 38), and the selected model is **Logistic Regression**, because it has the highest CV macro F1 (0.9238 against SVM's 0.9204). On the test set, SVM still has the highest accuracy (0.910). The selection rule depends only on training data, so this result is correct for that sample.

---

## 5. How to run the project in VS Code

### Step 1 - Install Python and VS Code
Install **Python 3.12** (the version the project was tested with) and **Visual Studio Code**. In VS Code, install the **Python** extension and, optionally, the **Jupyter** extension.

### Step 2 - Open the project
Unzip `Dry_Bean_Classification_Project.zip`, then in VS Code choose **File → Open Folder** and select the `Dry_Bean_Classification_Project` folder.

### Step 3 - Create a virtual environment and install the libraries
Open the terminal in VS Code (**Terminal → New Terminal**) and run:

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

### Step 4 - Train the models (creates the saved model and results)
```bash
python train_model.py
```
This takes about **2 minutes**. It prints the comparison table and writes all files to `models/` and `results/`. You can also run `python eda.py` to recreate the exploration charts.

### Step 5 - Run the Streamlit app
```bash
streamlit run app.py
```
Streamlit prints a local address, usually **http://localhost:8501**. Open it in your browser. Use the sidebar to move between **Home**, **Dataset Explorer**, **Model Comparison** and **Prediction System**. In the prediction section, enter the 16 measurements (or press *Fill in with a random real bean* to load a real bean from the dataset), then press **Predict**.

### Step 6 - Open the notebook
Open `notebooks/model_training.ipynb` in VS Code, select the `.venv` interpreter as the kernel, and choose **Run All**. The notebook takes about 2 minutes to run and shows every chart, table and interpretation inline. It loads the saved model from `models/` and confirms that it gives the same predictions.

---

## 6. Output files (`results/`)

| File | Contents |
|---|---|
| `model_comparison_table.csv` | Full metrics table for all five models |
| `classification_reports.txt` | Precision, recall and F1 per class for each model |
| `confusion_matrix_<model>.png` / `.csv` | Confusion matrix for each model (test set) |
| `accuracy_comparison.png` | Accuracy bar chart |
| `precision_comparison.png` | Macro and weighted precision bar chart |
| `recall_comparison.png` | Macro and weighted recall bar chart |
| `f1_comparison.png` | Macro and weighted F1 bar chart |
| `per_class_f1_heatmap.png`, `per_class_f1.csv` | Per-class F1 for each model |
| `class_distribution.png` | Samples per class |
| `feature_distributions.png` | Histogram of all 16 features |
| `correlation_heatmap.png`, `feature_statistics.csv` | Feature correlations and summary statistics |
| `training_log.txt`, `eda_log.txt` | Console output from the scripts |

---

## 7. Troubleshooting

**The app does not open when I double-click `app.py`.** This is expected. A Streamlit app must be started from a terminal. Windows users can double-click `run_app.bat`, which sets everything up and opens the app in the browser. macOS and Linux users run `bash run_app.sh` in the terminal. Then open http://localhost:8501.

| Problem | Fix |
|---|---|
| `streamlit: command not found` | Activate the virtual environment first, then run `pip install -r requirements.txt` |
| `Could not load the saved model` in the app | Run `python train_model.py` to create `models/best_model.joblib` |
| `Chart not found` in the app | Run `python train_model.py` (and `python eda.py` for the exploration charts) |
| `FileNotFoundError ... Dry_Bean_Dataset.xlsx` | Make sure the file is in the `data/` folder |
| Jupyter cannot find the kernel | In VS Code, choose the `.venv` interpreter via **Select Kernel** |
| Training takes long | Normal: the grid search runs about 2 minutes. Set `n_jobs` to 1 in `train_model.py` on a slow machine |

---

## 8. Limitations

- SIRA and DERMASON are hard to separate because their shapes overlap.
- Several features are almost perfectly correlated (for example Area and ConvexArea), so the feature set contains redundancy. All 16 features are kept because the brief asks for them.
- The hyperparameter grids are small, because the aim was a fair comparison rather than the maximum possible score. Logistic Regression and SVM chose the largest C in their grid, so a wider grid might improve them slightly.
- The saved model is trained on the 80% training split only, so the test results stay honest.
