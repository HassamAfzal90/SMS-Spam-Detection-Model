# SMS Spam Detection — NLP & Machine Learning Pipeline

A complete text classification project that detects whether an SMS message is **spam** or **ham** (legitimate). The notebook combines three assignments into one end-to-end pipeline: text preprocessing, classical ML model training, and performance evaluation with a live inference demo.

## 📂 Dataset

- **Source:** [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (Kaggle)
- **Format:** CSV with two columns — `label` (`ham` / `spam`) and `text` (the raw SMS message)

## 🧭 Project Structure

The notebook is organized into three parts:

### Assignment 2 — Text Preprocessing
- Load and clean the raw dataset (drop unused columns, rename headers)
- Exploratory checks: shape, column info, null values
- **NLTK pipeline:** tokenization, lowercasing, stopword & punctuation removal
- **spaCy pipeline:** tokenization, lemmatization, stopword & punctuation removal
- **Custom cleaning:** contraction expansion, special character/number removal, whitespace normalization
- Combine outputs into a single processed dataframe (`text`, `nltk_tokens`, `spacy_tokens`, `lemmatized_text`)

### Assignment 3 — Model Training
- Filter invalid/missing labels and split data into train/test sets
- **Feature extraction:** TF-IDF vectorization (`max_features=5000`)
- **Models trained:**
  - Multinomial Naive Bayes
  - Logistic Regression
  - Linear SVM
- Accuracy, classification report, and confusion matrix for each model
- Save the best model (Naive Bayes) and the TF-IDF vectorizer with `joblib`
- Hyperparameter check: Naive Bayes accuracy across different `alpha` smoothing values

### Assignment 4 — Evaluation & Deployment
- Detailed metrics on the Naive Bayes model: **accuracy, precision, recall, F1-score**
- Visualized confusion matrix (Seaborn heatmap)
- Inference test on unseen sample messages with predicted label + confidence scores
- **Interactive Gradio web app** for real-time spam prediction from user input

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Data handling | `pandas`, `numpy` |
| NLP preprocessing | `nltk`, `spacy`, `contractions`, `re` |
| Feature extraction | `scikit-learn` (`TfidfVectorizer`) |
| Modeling | `scikit-learn` (`MultinomialNB`, `LogisticRegression`, `LinearSVC`) |
| Evaluation & viz | `scikit-learn.metrics`, `matplotlib`, `seaborn` |
| Model persistence | `joblib` |
| Deployment/demo | `gradio` |

## ▶️ How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy nltk spacy contractions scikit-learn matplotlib seaborn joblib gradio
   python -m spacy download en_core_web_sm
   ```
2. Download NLTK resources (handled in-notebook):
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   ```
3. Place the dataset at the path expected in the notebook (`spam.csv`), or update the file path if running outside Kaggle.
4. Run all cells in order — later cells depend on variables/models created earlier (`X_train`, `tfidf`, `nb_model`, etc.).
5. The final cell launches a **Gradio** interface where you can type any message and get an instant spam/ham prediction with confidence scores.

## 📊 Results

The Naive Bayes model (used for final deployment) is evaluated with accuracy, precision, recall, and F1-score on the held-out test set, alongside a confusion matrix comparing it against Logistic Regression and SVM baselines. See the notebook output for exact numbers from your run.

## 📁 Output Artifacts

- `tfidf_vectorizer.pkl` — fitted TF-IDF vectorizer
- `nb_spam_model.pkl` — trained Naive Bayes spam classifier

## ✍️ Author

**Hassam Afzal**
BS Software Engineering, University of Lahore
