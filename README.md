# Spam SMS Detection System

MCA6214 Capstone (Track 2) - Generative AI with LLMs course.
Classifies SMS messages as **Spam** or **Ham (legitimate)** using TF-IDF features and
three classifiers (Multinomial Naive Bayes, Logistic Regression, Linear SVM), with a Flask
web interface showing the prediction and confidence score.

## Project structure
```
spam_sms_detection/
├── app.py               # Flask web app + JSON API
├── train.py             # EDA, training, evaluation, model comparison
├── requirements.txt
├── src/
│   ├── data_loader.py   # downloads + loads UCI SMS Spam Collection
│   └── preprocess.py    # text cleaning
├── templates/index.html # UI
├── data/                # dataset (auto-downloaded)
├── models/              # saved best model + metrics
└── outputs/             # charts + model_comparison.csv (for the report)
```

## Setup and run (macOS / Linux)
```bash
cd spam_sms_detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python train.py        # downloads data, trains models, writes outputs/ and models/
python app.py          # open http://127.0.0.1:5000
```
Windows: use `venv\Scripts\activate` instead of `source venv/bin/activate`.

## API
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"message": "You have won a FREE prize! Call now"}'
```

## Dataset
UCI SMS Spam Collection (Almeida & Hidalgo, 2011) - 5,574 English SMS messages
labelled ham/spam. Duplicates removed before training (5,171 unique).

## Method
1. Remove duplicates, map labels to 0/1.
2. Clean text: lowercase; replace URLs, currency symbols, phone numbers and numbers
   with tokens; remove punctuation and English stopwords.
3. TF-IDF (unigrams + bigrams, sublinear TF).
4. Stratified 80/20 train-test split (random_state = 42).
5. Train 3 classifiers; evaluate Accuracy, Precision, Recall, F1 and confusion matrix.
6. Save the best model by spam F1-score and serve it via Flask.
