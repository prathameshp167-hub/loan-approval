import math
import secrets
import sqlite3
from contextlib import closing
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import (Flask, abort, flash, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from model import EMPLOYMENT, MODEL_PATH, encode, train

BASE = Path(__file__).resolve().parent
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train()
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
NUMBERS = {"income": ("Annual income (₹)", 1, 10**9), "age": ("Age", 18, 70),
           "credit_score": ("Credit score", 300, 900),
           "loan_amount": ("Loan amount (₹)", 1, 10**10)}


def db(sql, values=()):
    with closing(sqlite3.connect(BASE / "db.sqlite")) as con, con:
        con.row_factory = sqlite3.Row
        cur = con.execute(sql, values)
        return [dict(r) for r in cur.fetchall()], cur.lastrowid


db("""CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT)""")
db("""CREATE TABLE IF NOT EXISTS loans (
    id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT, income REAL, age REAL,
    credit_score REAL, loan_amount REAL, employment TEXT, status TEXT,
    probability REAL)""")


@app.before_request
def csrf_protect():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]:
        abort(400)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def own_loan(lid):
    """Return a loan only if it belongs to the logged-in user."""
    rows, _ = db("SELECT * FROM loans WHERE id=? AND user_id=?", (lid, session["user_id"]))
    if not rows:
        abort(404)
    return rows[0]


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        user = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        if not (3 <= len(user) <= 30 and len(password) >= 8):
            flash("Username: 3-30 characters. Password: at least 8.")
        else:
            try:
                db("INSERT INTO users (username, password) VALUES (?, ?)",
                   (user, generate_password_hash(password)))
                flash("Registered. Please log in.")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username already taken.")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        rows, _ = db("SELECT * FROM users WHERE username=?",
                     (request.form.get("username", "").strip().lower(),))
        if rows and check_password_hash(rows[0]["password"], request.form.get("password", "")):
            session.clear()
            session["user_id"] = rows[0]["id"]
            return redirect(url_for("index"))
        flash("Wrong username or password.")
    return render_template("login.html")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    q = request.args.get("q", "").strip()
    status = request.args.get("status", "")
    where, values = "user_id=? AND name LIKE ?", [session["user_id"], f"%{q}%"]
    if status in ("Approved", "Rejected"):
        where += " AND status=?"
        values.append(status)
    total = db(f"SELECT COUNT(*) AS n FROM loans WHERE {where}", values)[0][0]["n"]
    pages = max(1, math.ceil(total / 5))
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    loans, _ = db(f"SELECT * FROM loans WHERE {where} ORDER BY id DESC LIMIT 5 OFFSET ?",
                  values + [(page - 1) * 5])
    return render_template("index.html", loans=loans, q=q, status=status,
                           page=page, pages=pages)


def read_form():
    data = {"name": request.form.get("name", "").strip()[:60],
            "employment": request.form.get("employment")}
    if not data["name"] or data["employment"] not in EMPLOYMENT:
        raise ValueError("Enter a name and choose an employment status.")
    for key, (label, low, high) in NUMBERS.items():
        try:
            value = float(request.form.get(key, ""))
        except ValueError:
            raise ValueError(f"{label} must be a number.")
        if not (low <= value <= high):
            raise ValueError(f"{label} must be between {low} and {high}.")
        data[key] = value
    X = encode(pd.DataFrame([data]))
    chance = dict(zip(model.classes_, model.predict_proba(X)[0]))
    data["status"] = str(model.predict(X)[0])
    data["probability"] = round(float(chance["Approved"]) * 100, 1)
    return data


def decision_path(loan):
    X = encode(pd.DataFrame([loan]))
    tree, steps = model.tree_, []
    for node in model.decision_path(X).indices:
        if tree.children_left[node] == -1:
            continue
        name = X.columns[tree.feature[node]]
        value, limit = X.iloc[0][name], tree.threshold[node]
        steps.append(f"{name} = {value:,.2f} {'<=' if value <= limit else '>'} {limit:,.2f}")
    return steps


@app.route("/add", methods=["GET", "POST"])
@app.route("/edit/<int:lid>", methods=["GET", "POST"])
@login_required
def form(lid=None):
    saved = own_loan(lid) if lid is not None else None
    values = saved or {}
    if request.method == "POST":
        values = request.form
        try:
            d = read_form()
            if lid is None:
                d["user_id"] = session["user_id"]
                _, lid = db(f"INSERT INTO loans ({','.join(d)}) "
                            f"VALUES ({','.join('?' * len(d))})", list(d.values()))
            else:
                sets = ",".join(f"{c}=?" for c in d)
                db(f"UPDATE loans SET {sets} WHERE id=? AND user_id=?",
                   [*d.values(), lid, session["user_id"]])
            return redirect(url_for("form", lid=lid))
        except ValueError as error:
            flash(str(error))
    return render_template("form.html", v=values, saved=saved, numbers=NUMBERS,
                           options=EMPLOYMENT,
                           steps=decision_path(saved) if saved else [])


@app.post("/delete/<int:lid>")
@login_required
def delete(lid):
    db("DELETE FROM loans WHERE id=? AND user_id=?", (lid, session["user_id"]))
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    counts = {"Approved": 0, "Rejected": 0}
    rows, _ = db("SELECT status, COUNT(*) AS n FROM loans WHERE user_id=? GROUP BY status",
                 (session["user_id"],))
    counts.update({r["status"]: r["n"] for r in rows})
    return render_template("dashboard.html", counts=counts)


def answer(question, loan):
    q = question.lower()
    if "why" in q:
        if not loan:
            return "Select an application first."
        reasons = []
        if loan["credit_score"] < 700:
            reasons.append("Credit score is below 700.")
        if loan["loan_amount"] > 4 * loan["income"]:
            reasons.append("Loan is more than 4 times annual income.")
        if loan["employment"] == "Unemployed":
            reasons.append("There is no current employment.")
        return (f"{loan['name']}: {loan['status']}.\n"
                + ("\n".join(reasons) or "No common risk factor found.")
                + "\nThese are general checks. See the decision path for the model's rules.")
    if "credit" in q:
        return ("Pay every EMI and card bill on time, keep card usage low, avoid many "
                "loan applications and check your credit report for errors.")
    if "loan amount" in q or "income" in q:
        return "Ask for a smaller loan, make a larger down payment or add a co-applicant."
    if "employ" in q or "job" in q:
        return "Stable, documented income helps. Keep salary slips or tax returns ready."
    return "Ask why a loan was rejected, or about credit score, loan amount or employment."


@app.route("/chat", methods=["GET", "POST"])
@login_required
def chat():
    loans, _ = db("SELECT * FROM loans WHERE user_id=?", (session["user_id"],))
    question = request.form.get("question", "")[:200]
    selected = request.form.get("loan", type=int)
    loan = next((x for x in loans if x["id"] == selected), None)
    reply = answer(question, loan) if request.method == "POST" else None
    return render_template("chat.html", loans=loans, selected=selected,
                           question=question, reply=reply)


if __name__ == "__main__":
    app.run()