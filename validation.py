import re
from datetime import datetime

def validate_name(name):
    """
    Validates the patient's full name.
    Must contain only alphabetical characters and spaces, and be 2 to 50 characters long.
    """
    if not name or not isinstance(name, str):
        return False, "Full Name is required and must be a text value."
    
    name = name.strip()
    if len(name) < 2 or len(name) > 50:
        return False, "Full Name must be between 2 and 50 characters."
    
    # Allow letters, spaces, and hyphens/apostrophes commonly found in names
    if not re.match(r"^[a-zA-Z\s\-\'\.]+$", name):
        return False, "Full Name contains invalid characters. Only letters, spaces, hyphens, and apostrophes are allowed."
    
    return True, ""

def validate_email(email):
    """
    Validates the email address format.
    """
    if not email or not isinstance(email, str):
        return False, "Email address is required."
    
    email = email.strip()
    # Standard robust Email Regex requiring a TLD
    email_regex = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    if not re.match(email_regex, email):
        return False, "Invalid email address format."
    
    return True, ""

def validate_dob(dob):
    """
    Validates patient Date of Birth.
    Must be a valid date in the past, and patient must not be older than 120 years.
    Expects dob as a date object or a string formatted as YYYY-MM-DD.
    """
    if not dob:
        return False, "Date of Birth is required."
    
    try:
        if isinstance(dob, str):
            dob_date = datetime.strptime(dob.strip(), "%Y-%m-%d").date()
        else:
            dob_date = dob
    except ValueError:
        return False, "Date of Birth must be in the format YYYY-MM-DD."
    
    today = datetime.today().date()
    if dob_date > today:
        return False, "Date of Birth cannot be in the future."
    
    age = today.year - dob_date.year - ((today.month, today.day) < (dob_date.month, dob_date.day))
    if age > 120:
        return False, f"Age entered is {age} years. Date of Birth cannot represent an age greater than 120."
    
    return True, ""

def validate_biometrics(glucose, haemoglobin, cholesterol):
    """
    Validates biometric blood values.
    Glucose: positive float (20.0 to 600.0 mg/dL)
    Haemoglobin: positive float (2.0 to 25.0 g/dL)
    Cholesterol: positive float (50.0 to 600.0 mg/dL)
    """
    # Glucose validation
    try:
        glu_val = float(glucose)
        if glu_val < 20.0 or glu_val > 600.0:
            return False, "Glucose must be a realistic number between 20.0 and 600.0 mg/dL."
    except (ValueError, TypeError):
        return False, "Glucose value must be a valid numeric entry."

    # Haemoglobin validation
    try:
        hb_val = float(haemoglobin)
        if hb_val < 2.0 or hb_val > 25.0:
            return False, "Haemoglobin must be a realistic number between 2.0 and 25.0 g/dL."
    except (ValueError, TypeError):
        return False, "Haemoglobin value must be a valid numeric entry."

    # Cholesterol validation
    try:
        chol_val = float(cholesterol)
        if chol_val < 50.0 or chol_val > 600.0:
            return False, "Cholesterol must be a realistic number between 50.0 and 600.0 mg/dL."
    except (ValueError, TypeError):
        return False, "Cholesterol value must be a valid numeric entry."

    return True, ""

def validate_all(name, dob, email, glucose, haemoglobin, cholesterol):
    """
    Aggregated validation runner.
    """
    is_name_ok, err_name = validate_name(name)
    if not is_name_ok:
        return False, err_name
        
    is_dob_ok, err_dob = validate_dob(dob)
    if not is_dob_ok:
        return False, err_dob
        
    is_email_ok, err_email = validate_email(email)
    if not is_email_ok:
        return False, err_email
        
    is_bio_ok, err_bio = validate_biometrics(glucose, haemoglobin, cholesterol)
    if not is_bio_ok:
        return False, err_bio
        
    return True, ""
