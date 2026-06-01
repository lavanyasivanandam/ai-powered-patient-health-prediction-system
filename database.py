import sqlite3
from datetime import datetime

DATABASE_NAME = "patients.db"

def get_connection():
    return sqlite3.connect(DATABASE_NAME)

def create_table():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT NOT NULL,
        dob TEXT NOT NULL,
        email TEXT NOT NULL,
        glucose REAL NOT NULL,
        haemoglobin REAL NOT NULL,
        cholesterol REAL NOT NULL,
        remarks TEXT
    )
    """)
    conn.commit()
    conn.close()

def add_patient(full_name, dob, email, glucose, haemoglobin, cholesterol, remarks):
    """
    Inserts a new patient record into the database.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO patients (full_name, dob, email, glucose, haemoglobin, cholesterol, remarks)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (full_name.strip(), dob, email.strip(), float(glucose), float(haemoglobin), float(cholesterol), remarks))
    patient_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return patient_id

def get_all_patients():
    """
    Fetches all patient records.
    Returns list of dictionaries.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_patient_by_id(patient_id):
    """
    Fetches a single patient record by ID.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE id = ?", (patient_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def update_patient(patient_id, full_name, dob, email, glucose, haemoglobin, cholesterol, remarks):
    """
    Updates an existing patient record.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE patients
    SET full_name = ?, dob = ?, email = ?, glucose = ?, haemoglobin = ?, cholesterol = ?, remarks = ?
    WHERE id = ?
    """, (full_name.strip(), dob, email.strip(), float(glucose), float(haemoglobin), float(cholesterol), remarks, patient_id))
    conn.commit()
    conn.close()

def delete_patient(patient_id):
    """
    Deletes a patient record by ID.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    conn.commit()
    conn.close()

def search_patients(query):
    """
    Searches patients by full name or email using a LIKE operator.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    search_str = f"%{query.strip()}%"
    cursor.execute("""
    SELECT * FROM patients 
    WHERE full_name LIKE ? OR email LIKE ?
    ORDER BY id DESC
    """, (search_str, search_str))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def seed_sample_data():
    """
    Seeds the database with 10 diverse patient records.
    Automatically generates predictions for each record during insertion.
    """
    # Import model dynamically to prevent circular imports
    import model
    
    # Check if we already have records; if so, skip to avoid duplicates
    existing = get_all_patients()
    if len(existing) >= 5:
        return False, "Database already has patient records."

    # High-fidelity sample profiles
    samples = [
        {"name": "Robert Miller", "dob": "1980-04-15", "email": "robert.miller@email.com", "glucose": 82.5, "hb": 15.2, "chol": 178.0},
        {"name": "Linda Thompson", "dob": "1965-11-23", "email": "lthompson@email.com", "glucose": 145.0, "hb": 13.1, "chol": 242.0},
        {"name": "Arthur Shelby", "dob": "1975-08-05", "email": "shelby.co@email.com", "glucose": 265.0, "hb": 12.4, "chol": 290.0},
        {"name": "Sophia Martinez", "dob": "1994-02-14", "email": "sophia.m@email.com", "glucose": 74.0, "hb": 9.4, "chol": 165.0},
        {"name": "David Carter", "dob": "1958-06-30", "email": "dcarter58@email.com", "glucose": 95.0, "hb": 14.8, "chol": 265.0},
        {"name": "Emma Watson", "dob": "1990-09-12", "email": "emma.watson@email.com", "glucose": 115.0, "hb": 11.2, "chol": 215.0},
        {"name": "James Vance", "dob": "2001-03-27", "email": "jvance@email.com", "glucose": 88.0, "hb": 18.2, "chol": 152.0},
        {"name": "Olivia Grace", "dob": "1948-12-01", "email": "olivia.g@email.com", "glucose": 105.0, "hb": 14.1, "chol": 190.0},
        {"name": "Marcus Aurelius", "dob": "1988-07-22", "email": "marcus.a@email.com", "glucose": 45.0, "hb": 16.0, "chol": 140.0}, # Hypoglycemic
        {"name": "Clara Barton", "dob": "1972-10-18", "email": "clara.b@email.com", "glucose": 90.0, "hb": 7.8, "chol": 185.0} # Severe Anemic
    ]

    # Initialize the tables first
    create_table()

    for p in samples:
        # Generate remarks using the ML engine
        remarks = model.generate_remarks(p["dob"], p["glucose"], p["hb"], p["chol"])
        add_patient(p["name"], p["dob"], p["email"], p["glucose"], p["hb"], p["chol"], remarks)

    return True, f"Successfully seeded {len(samples)} diverse patient profiles."