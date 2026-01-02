
---

# 🧠 Problem Difficulty Predictor

A **machine-learning–powered Streamlit web app** that predicts the **difficulty level of programming problems** (Easy / Medium / Hard) based on their textual description.

The application uses **regression models** to compute a numeric difficulty score (1–10) and then maps that score to a difficulty class using **data-optimized thresholds**.

## 🎥 Demo Video
https://drive.google.com/file/d/1vAmKDVrcl7olVyKdDrgWU8iucIHKe-9W/view?usp=sharing

## ✨ Features

* **Multi-Field Analysis**: Accepts Problem Description, Input Format, and Output Format.
* **Advanced NLP**: Uses `TF-IDF` vectorization with character and word n-grams to extract deep textual features.
* **Ensemble Learning**: Supports multiple regression models including **SVR**, **Ridge**, and **Voting Ensembles**.
* **Smart Classification**: Converts continuous regression scores into discrete classes (Easy, Medium, Hard) using optimized cutoffs.
* **Interactive UI**: Fast, user-friendly interface built with **Streamlit**.

## 📊 Dataset Used

* **File**: `problems_data.jsonl`
* **Content**: A collection of programming problem statements.
* **Preprocessing**:
* Handled missing values and structured data using Pandas.
* **Sample I/O Normalization**: Converted dictionary-based sample inputs/outputs into a single text string format:
`"input: {value} output: {value}"`.



## ⚙️ Approach and Models

### 1. Feature Engineering

The raw text is processed using a `ColumnTransformer` with distinct `TfidfVectorizer` configurations to capture different aspects of the problem statement:

* **Title**: Max features 2000.
* **Description**: Max features 10000 (1-2 word n-grams).
* **Input/Output Descriptions**: Max features 4000 each.
* **Sample I/O**: Character-level n-grams (3-5) with max features 12000 to capture structural patterns in data examples.

### 2. Regression Models

I trained several regression models to predict a continuous difficulty score (1-10):

* **ElasticNet**
* **Ridge Regression**
* **Support Vector Regressor (SVR)**
* **Gradient Boosting**
* **Voting Ensemble**: Combines predictions from multiple models for better stability.

### 3. Classification Strategy

While classification models (Logistic Regression, SVM) were experimented with, the best results were achieved by **thresholding regression scores**:

* **Easy**: Score  2.7
* **Medium**: 2.7  Score  5.0
* **Hard**: Score  5.0

## 📈 Evaluation Metrics

The models were evaluated using both regression error metrics and classification accuracy (after thresholding scores into Easy/Medium/Hard buckets). The **Voting Ensemble** achieved the following performance:

* **Accuracy (Derived Classification):** 53% (0.53)
* **Mean Absolute Error (MAE):** 1.70
* **Root Mean Squared Error (RMSE):** 2.00

*These metrics indicate that while the exact score prediction has an average error of about 1.7 points (on a 1-10 scale)

---

## 🚀 Steps to Run the Project Locally

### Prerequisites

* Python 3.8+
* pip

### Installation

1. **Clone the repository**:
```bash
git clone <https://github.com/Manhar007/auto.judge.git>
cd <auto.judge>

```


2. **Install dependencies**:
```bash
pip install streamlit pandas scikit-learn joblib numpy

```


3. **Generate Models**:
If `regression_models.pkl` is missing, open `code.ipynb` in Jupyter Notebook and run all cells to train and save the models.
4. **Run the App**:
```bash
streamlit run app.py

```



## 🖥️ Web Interface Explained

1. **Sidebar Configuration**:
* **Select Model**: Choose the algorithm used for prediction (e.g., Voting Ensemble, SVR).


2. **Input Section**:
* **Problem Description**: Paste the main text of the coding problem.
* **Input/Output Details**: Paste specific constraint descriptions .


3. **Prediction Output**:
* Displays the **Predicted Score** (e.g., 3.45).
* Displays the **Class** with color-coding:
* 🟢 Easy
* 🟠 Medium
* 🔴 Hard





## 📂 Project Structure

```text
├── app.py                  # Streamlit application entry point
├── code.ipynb              # Notebook for EDA, training, and evaluation
├── problems_data.jsonl     # Labeled dataset
├── regression_models.pkl   # Serialized trained regression models
├── classification_models.pkl # Serialized classification models
├── thresholds.py           # Logic for score-to-class optimization
└── README.md               # Project documentation

```

## 👤 Author

**[manhar]**

---

