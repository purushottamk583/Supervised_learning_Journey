# CreditWise Loan System

A machine learning system that predicts whether a loan application should be **Approved** or **Rejected**, before final human verification.

## Problem Statement

SecureTrust Bank, a mid-sized financial company, offers personal and home loans across urban and rural India. Loan officers currently verify applications by hand, which is slow, inconsistent and open to bias. This causes two problems:

1. Good customers sometimes get rejected (lost business).
2. High-risk customers sometimes get approved (financial loss).

## Objective

Learn patterns from historical loan applications to give fast, accurate and fair approval predictions. This is a **binary classification** problem.

## Dataset

Each row is one loan applicant.

| Column | Description |
|---|---|
| `Applicant_ID` | Unique applicant ID |
| `Applicant_Income` | Monthly income of applicant |
| `Coapplicant_Income` | Monthly income of co-applicant |
| `Employment_Status` | Salaried / Self-Employed / Business |
| `Age` | Applicant age |
| `Marital_Status` | Married / Single |
| `Dependents` | Number of dependents |
| `Credit_Score` | Credit bureau score |
| `Existing_Loans` | Number of running loans |
| `DTI_Ratio` | Debt-to-Income ratio |
| `Savings` | Savings balance |
| `Collateral_Value` | Value of collateral provided |
| `Loan_Amount` | Loan amount requested |
| `Loan_Term` | Loan duration (months) |
| `Loan_Purpose` | Home / Education / Personal / Business |
| `Property_Area` | Urban / Semi-Urban / Rural |
| `Education_Level` | Graduate / Postgraduate / Undergraduate |
| `Gender` | Male / Female |
| `Employer_Category` | Govt / Private / Self |
| `Loan_Approved` | **Target:** 1 = Approved, 0 = Rejected |

## Planned Workflow

1. **Explore the data:** check distributions, missing values and class balance.
2. **Preprocess:** drop `Applicant_ID`, fill missing values, encode categories, scale numbers.
3. **Split:** stratified train and test sets.
4. **Train:** compare Logistic Regression, KNN and Naive Bayes.
5. **Tune:** use `Pipeline` with `GridSearchCV` to avoid data leakage.
6. **Evaluate:** on the untouched test set.

## Evaluation Metrics

| Metric | Why it matters here |
|---|---|
| Precision | Low precision means risky applicants get approved |
| Recall | Low recall means good applicants get rejected |
| F1 score | Balances both |
| Confusion matrix | Shows each type of error |

Approved (1) is treated as the positive class.

## Fairness

- Train without `Gender` and `Marital_Status`.
- Compare approval and error rates across groups, since other columns can still carry bias.
- The model supports loan officers; a human makes the final decision.

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
