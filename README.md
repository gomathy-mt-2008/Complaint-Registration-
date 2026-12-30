# Smart Complaint Registration & Triage System

An interactive, end-to-end **Complaint Registration and Management System** built with Python, Streamlit, and scikit-learn. It enables users to submit complaints, automatically classifies each issue by **category** and **priority** using a lightweight NLP model, lets users track ticket status, and provides an Admin Dashboard with analytics and status management.

## Features

- **Complaint Registration Form:** Clean intake UI with automatic Ticket ID generation (`CMP-XXXX`) and local CSV persistence.
- **AI/ML Auto-Triage:** Uses TF-IDF Vectorization + Logistic Regression to predict complaint **Category**, **Priority**, and responsible **Department** with confidence scores.
- **Live Triage Preview:** Test how the ML model classifies any complaint description before submitting.
- **Ticket Tracking:** Search any ticket by ID to view current status, department, priority, and remarks.
- **Admin Dashboard & Analytics:** KPI metrics, category/priority bar charts, multi-criteria filtering, inline status updates, and CSV export.
- **Ready-to-Run Sample Data:** Ships with 120 realistic synthetic complaints in `data/complaints_sample.csv`.

## Tech Stack

- **Language:** Python 3.9+
- **Web UI:** Streamlit
- **Data Processing:** pandas
- **Machine Learning / NLP:** scikit-learn (TF-IDF + Logistic Regression)
- **Storage:** Local CSV (no paid APIs, keys, or external database required)

## Project Structure

```text
complaint_registration_ai/
├── app.py                     # Main Streamlit application
├── ml_model.py                # TF-IDF + Logistic Regression auto-triage classifier
├── data_generator.py          # Synthetic sample complaint dataset generator
├── data/
│   └── complaints_sample.csv  # Pre-generated ready-to-run dataset (120 records)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## Setup & Run Locally

1. **Extract the ZIP file** and navigate into the project folder:
   ```bash
   cd complaint_registration_ai
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

The app will open automatically in your browser at `http://localhost:8501`.
