# Spam Email Detection

A machine learning web application built with **Python**, **Flask**, and **Naive Bayes** to classify emails and text messages as **Spam** or **Not Spam (Ham)**.

## Features
- Trains a Naive Bayes text classification model (`train_model.py`)
- Interactive web interface powered by Flask (`app.py`, `templates/`, `static/`)
- Real-time prediction for any pasted email or message text

## Project Structure
```text
Spam-Email-Detection/
├── model/             # Saved trained model and vectorizer files
├── static/            # CSS and static assets
├── templates/         # HTML templates for the web UI
├── app.py             # Flask web application and prediction routes
├── train_model.py     # Data preprocessing, training, and saving the model
├── requirements.txt   # Python dependencies
└── .gitignore         # Ignored files and folders

## Screenshots
### Spam Prediction
![Spam Result](screenshots/spam_result.png)

### Not Spam (Ham) Prediction
![Not Spam Result](screenshots/ham_result.png)