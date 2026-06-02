# AI-Powered Patient Health Prediction System

## Project Overview

The AI-Powered Patient Health Prediction System is a healthcare management application that combines patient record management with machine learning-based disease risk prediction.

The system allows healthcare staff to manage patient records through CRUD operations (Create, Read, Update, Delete) while predicting potential health conditions based on blood test parameters.

---

## Features

### Patient Management
- Add new patient records
- View patient records
- Update patient information
- Delete patient records
- Search patient records

### Data Validation
- Full name validation
- Email validation
- Date of birth validation
- Numeric health parameter validation

### Health Prediction
- Diabetes Risk Prediction
- Cardiovascular Disease Risk Prediction
- Anemia Risk Prediction
- AI-generated remarks

### Database Management
- SQLite database integration
- Persistent data storage

---

## Technology Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| Backend | Python |
| Database | SQLite |
| Machine Learning | Scikit-Learn |
| Data Processing | Pandas |
| Model | Random Forest |

---

## Architecture Overview

```text
┌─────────────────────────┐
│      Streamlit          │
│-------------------------│
│ Patient Form            │
│ CRUD Operations         │
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│     Python Backend      │
│-------------------------│
│ Validation              │
│ Business Logic          │
│ CRUD Processing         │
└───────────┬─────────────┘
            │
     ┌──────┴──────┐
     ▼             ▼
┌───────────┐ ┌───────────┐
│ ML Model  │ │ SQLite DB │
└─────┬─────┘ └───────────┘
      │
      ▼
┌─────────────────────────┐
│ Health Risk Prediction  │
│ AI Generated Remarks    │
└─────────────────────────┘
```

---

## Database Fields

| Field | Description |
|---------|-------------|
| Full Name | Patient Name |
| Date of Birth | Patient DOB |
| Email Address | Contact Email |
| Glucose | Blood Glucose Level |
| Haemoglobin | Haemoglobin Concentration |
| Cholesterol | Cholesterol Level |
| Remarks | AI Generated Prediction |

---

## Future Enhancements

- PDF Report Generation
- Email Notifications
- Advanced Analytics Dashboard
- Cloud Database Integration
## Prerequisites

Before running the application, ensure the following software is installed on your system:

### Software Requirements

- Python 3.10 or later
- Visual Studio Code (Recommended)
- Git (Optional)

### Python Libraries

The project requires the following Python packages:

- streamlit
- pandas
- numpy
- scikit-learn
- matplotlib
- joblib
- sqlite3 (Built-in with Python)
