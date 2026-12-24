# Loan Approval Prediction System

A Flask web application that predicts whether a loan application will be **Approved**
or **Rejected** using a Decision Tree classifier.

> **Disclaimer:** This is a demonstration only. Do not use it for real lending decisions.

## Screenshots

### Home Page
![Home page](assets/home.png)

### Dashboard
![Dashboard](assets/dashboard.png)

## Features

- User registration, login and logout with hashed passwords
- Add, view, edit and delete loan applications
- Each user sees only their own applications
- Automatic prediction with approval probability and decision path
- Search by applicant name, filter by result, and pagination
- Dashboard with approval and rejection counts and a chart
- Rule-based chatbot for loan questions
- CSRF protection, input validation and parameterized SQL queries

## Tech Stack

Python, Flask, Bootstrap 5, SQLite, scikit-learn, pandas, NumPy, joblib, Chart.js

## Input Features

| Input | Range |
|---|---|
| Applicant name | Up to 60 characters |
| Annual income (₹) | Above 0 |
| Age | 18 to 70 |
| Credit score | 300 to 900 |
| Loan amount (₹) | Above 0 |
| Employment status | Salaried, Self-Employed, Unemployed |

## Project Structure

```text
project/
├── assets/
│   ├── home.png
│   └── dashboard.png
├── templates/
│   ├── base.html
│   ├── register.html
│   ├── login.html
│   ├── index.html
│   ├── form.html
│   ├── dashboard.html
│   └── chat.html
├── app.py
├── model.py
├── model.pkl      (generated)
├── db.sqlite      (generated)
└── README.md
```

## Installation and Usage

1. Install the libraries:
   ```bash
   pip install flask pandas numpy scikit-learn joblib
   ```
2. Train the model (optional, as the app trains it if `model.pkl` is missing):
   ```bash
   python model.py
   ```
3. Start the application:
   ```bash
   python app.py
   ```
4. Open http://127.0.0.1:5000 and register an account.

## Machine Learning Model

- Algorithm: Decision Tree classifier (maximum depth 5, minimum 20 samples per leaf)
- Data: 2,000 synthetic loan applications
- Split: stratified 80% training, 20% testing
- Extra feature: loan-to-income ratio
- Evaluation: accuracy, precision, recall, F1-score and confusion matrix

## Chatbot Examples

- "Why was my loan rejected?" (select an application first)
- "How can I improve my credit score?"

## Limitations

- The data is synthetic, so results don't reflect real lending behaviour.
- The chatbot uses fixed rules and does not explain the model's reasoning.
- An internet connection is needed to load Bootstrap and Chart.js.