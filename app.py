import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Import local components
import database
import model
import validation

# Page Config
st.set_page_config(
    page_title="Aegis Health - ML Patient Analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database
database.create_table()

def get_clean_remarks_summary(remarks_str):
    """
    Parses the multi-line ML remarks string and returns a clean, 
    concise single-line summary of prediction results for table columns.
    """
    if not remarks_str:
        return "No Remarks"
        
    lines = remarks_str.split("\n")
    findings = []
    
    for line in lines:
        line = line.strip()
        # Look for the findings lines
        if line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ") or line.startswith("4. "):
            # Strip the numbering
            finding = line[3:]
            # Clean up redundant prefix words for maximum neatness
            finding = finding.replace("Diabetes Risk: ", "Diabetes: ")
            finding = finding.replace("Cardiovascular Risk: ", "Cardio: ")
            finding = finding.replace("Hematological Risk: ", "Hematology: ")
            finding = finding.replace("ML Confidence: ", "")
            findings.append(finding)
            
    if not findings:
        return remarks_str.replace("ML DIAGNOSTICS FINDINGS:", "").replace("\n", " | ").strip(" | ")
        
    return " | ".join(findings)

# Inject custom premium CSS for professional medical look and feel
st.markdown("""
<style>
    /* Google Fonts Import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Main body changes */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Title Cards */
    .metric-card {
        background-color: #f8f9fa;
        border-left: 5px solid #22d3ee;
        border-radius: 8px;
        padding: 18px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        margin-bottom: 15px;
    }
    .metric-card-title {
        font-size: 0.85rem;
        color: #6b7280;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .metric-card-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 5px;
    }
    
    /* Risk Tags */
    .risk-tag-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.75rem;
        border: 1px solid #fecaca;
    }
    .risk-tag-borderline {
        background-color: #fef3c7;
        color: #92400e;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.75rem;
        border: 1px solid #fde68a;
    }
    .risk-tag-normal {
        background-color: #dcfce7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.75rem;
        border: 1px solid #bbf7d0;
    }
    
    /* Medical Report styling */
    .report-box {
        background-color: #fafafa;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 24px;
        font-family: monospace;
        white-space: pre-wrap;
        color: #1e293b;
        line-height: 1.5;
        box-shadow: inset 0 2px 4px 0 rgb(0 0 0 / 0.05);
    }
</style>
""", unsafe_allow_html=True)

# Helper to categorize risk levels for summary stats
def get_risk_levels(glucose, cholesterol, haemoglobin):
    """
    Categorizes risk purely based on numbers to show in dashboard cards.
    """
    g = float(glucose)
    c = float(cholesterol)
    h = float(haemoglobin)
    
    is_high = g >= 126.0 or c >= 240.0 or h < 12.0
    is_border = (100.0 <= g < 126.0) or (200.0 <= c < 240.0)
    
    if is_high:
        return "High Risk"
    elif is_border:
        return "Borderline Risk"
    return "Normal"

# Sidebar Branding
st.sidebar.markdown("""
<div style="text-align: center; padding-bottom: 20px;">
    <h2 style="color: #0e7490; margin-bottom: 0; font-weight: 700;">🩺 AEGIS HEALTH</h2>
    <small style="color: #6b7280; text-transform: uppercase; font-weight: 600; letter-spacing: 0.1em;">ML Patient Diagnostic System</small>
</div>
""", unsafe_allow_html=True)

# Navigation Menu
menu = st.sidebar.radio(
    "Navigation",
    ["📊 Analytics Dashboard", "👥 Manage Patients (CRUD)", "➕ Register New Patient", "🤖 ML Model Studio"]
)

# Sidebar utilities for demo seeding
st.sidebar.markdown("---")
st.sidebar.markdown("### Demo Tools")
if st.sidebar.button("⚙️ Seed 10 Sample Patients", use_container_width=True):
    success, msg = database.seed_sample_data()
    if success:
        st.sidebar.success(msg)
        st.rerun()
    else:
        st.sidebar.warning(msg)

st.sidebar.markdown("""
<div style="margin-top: 40px; text-align: center; color: #9ca3af; font-size: 0.75rem;">
    Aegis Diagnostics v1.0.0<br/>Powered by Scikit-Learn RF Classifier
</div>
""", unsafe_allow_html=True)

# ----------------- PAGE 1: ANALYTICS DASHBOARD -----------------
if menu == "📊 Analytics Dashboard":
    st.markdown("# 📊 Clinical Population Analytics")
    st.markdown("Overview of aggregated clinical demographics and patient wellness indicators.")
    
    patients = database.get_all_patients()
    
    if not patients:
        st.info("No patient records found in the database. Use the 'Seed 10 Sample Patients' button in the sidebar to populate realistic sample data immediately.")
    else:
        df = pd.DataFrame(patients)
        
        # Calculate derived features
        df['age'] = df['dob'].apply(model.calculate_age)
        df['risk_class'] = df.apply(lambda r: get_risk_levels(r['glucose'], r['cholesterol'], r['haemoglobin']), axis=1)
        
        # Dashboard Cards Layout
        c1, c2, c3, c4 = st.columns(4)
        
        with c1:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #0e7490;">
                <div class="metric-card-title">Total Active Patients</div>
                <div class="metric-card-value">{len(df)}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c2:
            high_risk_count = len(df[df['risk_class'] == 'High Risk'])
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #ef4444;">
                <div class="metric-card-title">High Risk Referrals</div>
                <div class="metric-card-value" style="color: #b91c1c;">{high_risk_count}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c3:
            border_count = len(df[df['risk_class'] == 'Borderline Risk'])
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #f59e0b;">
                <div class="metric-card-title">Borderline Monitored</div>
                <div class="metric-card-value" style="color: #b45309;">{border_count}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c4:
            healthy_count = len(df[df['risk_class'] == 'Normal'])
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #10b981;">
                <div class="metric-card-title">Normal / Clear Profiles</div>
                <div class="metric-card-value" style="color: #047857;">{healthy_count}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # Graphs and Visualizations
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            st.markdown("### 🧬 Glucose vs Cholesterol Demographics")
            
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(
                data=df, 
                x="glucose", 
                y="cholesterol", 
                hue="risk_class", 
                palette={"High Risk": "#ef4444", "Borderline Risk": "#f59e0b", "Normal": "#10b981"},
                s=100,
                alpha=0.85,
                edgecolor="w",
                linewidth=0.8,
                ax=ax
            )
            
            # Clinical reference threshold lines
            ax.axvline(126.0, color="#b91c1c", linestyle="--", alpha=0.5, label="Diabetes Limit (126)")
            ax.axvline(100.0, color="#b45309", linestyle="--", alpha=0.5, label="Prediabetes Limit (100)")
            ax.axhline(240.0, color="#b91c1c", linestyle=":", alpha=0.5, label="High Cholesterol (240)")
            
            ax.set_title("Patient Lab Values Mapping Matrix", fontsize=11, fontweight="bold", pad=12)
            ax.set_xlabel("Fasting Glucose (mg/dL)")
            ax.set_ylabel("Total Cholesterol (mg/dL)")
            ax.legend(title="Risk Categorization", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            st.pyplot(fig)
            
        with col_g2:
            st.markdown("### 📊 Population Metric Distributions")
            
            fig, axes = plt.subplots(1, 3, figsize=(10, 4))
            
            # Glucose distribution
            sns.histplot(df["glucose"], kde=True, color="#0e7490", ax=axes[0])
            axes[0].set_title("Glucose (mg/dL)", fontsize=9, fontweight="semibold")
            axes[0].set_xlabel("")
            
            # Haemoglobin distribution
            sns.histplot(df["haemoglobin"], kde=True, color="#ec4899", ax=axes[1])
            axes[1].set_title("Haemoglobin (g/dL)", fontsize=9, fontweight="semibold")
            axes[1].set_xlabel("")
            
            # Cholesterol distribution
            sns.histplot(df["cholesterol"], kde=True, color="#f59e0b", ax=axes[2])
            axes[2].set_title("Cholesterol (mg/dL)", fontsize=9, fontweight="semibold")
            axes[2].set_xlabel("")
            
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("---")
        
        # Demographics Summary
        st.markdown("### 👥 Demographic and Metric Statistics Summary")
        stats_df = pd.DataFrame({
            "Metric": ["Average Age", "Average Glucose", "Average Haemoglobin", "Average Cholesterol"],
            "Value": [
                f"{df['age'].mean():.1f} years",
                f"{df['glucose'].mean():.1f} mg/dL",
                f"{df['haemoglobin'].mean():.2f} g/dL",
                f"{df['cholesterol'].mean():.1f} mg/dL"
            ],
            "Healthy Targets": [
                "18 - 85 years",
                "70.0 - 99.0 mg/dL",
                "12.0 - 17.5 g/dL",
                "< 200.0 mg/dL"
            ]
        })
        st.table(stats_df)

# ----------------- PAGE 2: MANAGE PATIENTS (CRUD) -----------------
elif menu == "👥 Manage Patients (CRUD)":
    st.markdown("# 👥 Manage Patient Database")
    st.markdown("Search, view details, modify metrics, or delete patient records inside SQLite storage.")
    
    # Search Bar
    search_query = st.text_input("🔍 Search Patients by Name or Email Address", "")
    
    if search_query:
        patients = database.search_patients(search_query)
    else:
        patients = database.get_all_patients()
        
    if not patients:
        st.info("No matching records found in database.")
    else:
        # Convert to display frame
        list_data = []
        for p in patients:
            age = model.calculate_age(p['dob'])
            risk = get_risk_levels(p['glucose'], p['cholesterol'], p['haemoglobin'])
            
            # Format display risk HTML
            if risk == "High Risk":
                risk_tag = "🔴 High Risk"
            elif risk == "Borderline Risk":
                risk_tag = "🟡 Borderline"
            else:
                risk_tag = "🟢 Normal"
                
            list_data.append({
                "ID": p['id'],
                "Full Name": p['full_name'],
                "Age": int(age),
                "Email": p['email'],
                "Glucose": p['glucose'],
                "Hb": p['haemoglobin'],
                "Cholesterol": p['cholesterol'],
                "Risk Rating": risk_tag,
                "Remarks": get_clean_remarks_summary(p['remarks'])
            })
            
        df_display = pd.DataFrame(list_data)
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Detail / Action Box
        st.markdown("### 📋 Interactive Patient Command Center")
        patient_ids = [p['id'] for p in patients]
        patient_names = [f"{p['full_name']} (ID: {p['id']})" for p in patients]
        
        selected_index = st.selectbox("Select Patient to View Clinical Report / Edit / Delete", range(len(patient_names)), format_func=lambda i: patient_names[i])
        
        if selected_index is not None:
            p_sel = patients[selected_index]
            p_id = p_sel['id']
            
            # Display detailed medical card
            col_d1, col_d2 = st.columns([2, 1])
            
            with col_d1:
                st.markdown(f"#### 🩺 Clinical Diagnosis Card: {p_sel['full_name']}")
                
                # Visual Metric Range Sliders (Display Reference Ranges)
                st.markdown(f"**Glucose Level:** {p_sel['glucose']} mg/dL")
                st.slider("Normal Fasting Range (70-99) | Prediabetes (100-125) | Diabetes (≥126)", 20.0, 350.0, float(p_sel['glucose']), disabled=True, key=f"glu_disp_{p_id}")
                
                st.markdown(f"**Haemoglobin Level:** {p_sel['haemoglobin']} g/dL")
                st.slider("Normal Range (12-17.5) | Anemia (<12)", 2.0, 22.0, float(p_sel['haemoglobin']), disabled=True, key=f"hb_disp_{p_id}")
                
                st.markdown(f"**Cholesterol Level:** {p_sel['cholesterol']} mg/dL")
                st.slider("Normal Range (<200) | Borderline (200-239) | High Risk (≥240)", 50.0, 450.0, float(p_sel['cholesterol']), disabled=True, key=f"chol_disp_{p_id}")
                
                # Show AI generated remarks in report layout
                st.markdown("**AI/ML Diagnostic Remarks & Medical Insights:**")
                st.markdown(f'<div class="report-box">{p_sel["remarks"]}</div>', unsafe_allow_html=True)
                
            with col_d2:
                st.markdown("#### ⚙️ Patient Controls")
                
                # EDIT EXPANDER
                with st.expander("📝 Modify Patient Metrics"):
                    edit_name = st.text_input("Name", p_sel['full_name'], key=f"edit_n_{p_id}")
                    edit_email = st.text_input("Email", p_sel['email'], key=f"edit_e_{p_id}")
                    edit_dob = st.date_input("Date of Birth", datetime.strptime(p_sel['dob'], "%Y-%m-%d").date(), key=f"edit_d_{p_id}")
                    edit_glu = st.number_input("Glucose (mg/dL)", 20.0, 600.0, float(p_sel['glucose']), key=f"edit_g_{p_id}")
                    edit_hb = st.number_input("Haemoglobin (g/dL)", 2.0, 25.0, float(p_sel['haemoglobin']), key=f"edit_h_{p_id}")
                    edit_chol = st.number_input("Cholesterol (mg/dL)", 50.0, 600.0, float(p_sel['cholesterol']), key=f"edit_c_{p_id}")
                    
                    if st.button("Save Updates & Re-run ML", use_container_width=True, key=f"save_{p_id}"):
                        # Validate
                        is_valid, err_msg = validation.validate_all(edit_name, edit_dob, edit_email, edit_glu, edit_hb, edit_chol)
                        if not is_valid:
                            st.error(err_msg)
                        else:
                            # Re-run ML prediction
                            new_remarks = model.generate_remarks(str(edit_dob), edit_glu, edit_hb, edit_chol)
                            database.update_patient(
                                p_id, edit_name, str(edit_dob), edit_email, edit_glu, edit_hb, edit_chol, new_remarks
                            )
                            st.success("Patient record updated successfully!")
                            st.rerun()
                            
                # DELETE SECTION
                st.markdown("---")
                st.markdown("<p style='color: #ef4444; font-weight:600; font-size:0.9rem;'>Critical Action Area</p>", unsafe_allow_html=True)
                confirm_delete = st.checkbox("Confirm permanent delete permission", key=f"confirm_del_{p_id}")
                
                if st.button("🚨 Delete Patient Record", use_container_width=True, disabled=not confirm_delete, key=f"del_{p_id}"):
                    database.delete_patient(p_id)
                    st.success("Record deleted successfully!")
                    st.rerun()

# ----------------- PAGE 3: REGISTER NEW PATIENT -----------------
elif menu == "➕ Register New Patient":
    st.markdown("# ➕ Register New Patient Record")
    st.markdown("Add a new patient record. Validated clinical details are immediately passed to our AI/ML model to generate instant diagnosis remarks.")
    
    # Registration Columns
    col_f1, col_f2 = st.columns([1, 1])
    
    with col_f1:
        st.markdown("### 📋 Patient Intake Form")
        
        with st.form("patient_registration_form"):
            reg_name = st.text_input("Patient Full Name", placeholder="e.g. Johnathan Doe")
            reg_email = st.text_input("Patient Email Address", placeholder="e.g. jdoe@email.com")
            reg_dob = st.date_input("Patient Date of Birth", min_value=datetime(1900, 1, 1).date(), max_value=datetime.today().date())
            
            st.markdown("#### Laboratory Panel Values")
            reg_glu = st.number_input("Fasting Glucose (mg/dL)", 20.0, 600.0, 90.0, step=0.5, help="Healthy fasting range is 70 to 99 mg/dL")
            reg_hb = st.number_input("Haemoglobin concentration (g/dL)", 2.0, 25.0, 14.5, step=0.1, help="Healthy range is 12 to 17.5 g/dL")
            reg_chol = st.number_input("Total Cholesterol (mg/dL)", 50.0, 600.0, 180.0, step=1.0, help="Healthy range is less than 200 mg/dL")
            
            submit_btn = st.form_submit_button("🩺 Run ML Assessment & Register Patient", use_container_width=True)
            
            if submit_btn:
                # Validate inputs
                is_valid, err_msg = validation.validate_all(reg_name, reg_dob, reg_email, reg_glu, reg_hb, reg_chol)
                if not is_valid:
                    st.error(f"❌ Input validation failed: {err_msg}")
                else:
                    # Execute ML model to obtain remarks
                    with st.spinner("Executing Scikit-Learn Random Forest diagnostics..."):
                        pred_remarks = model.generate_remarks(str(reg_dob), reg_glu, reg_hb, reg_chol)
                        
                    # Save to database
                    patient_id = database.add_patient(
                        reg_name, str(reg_dob), reg_email, reg_glu, reg_hb, reg_chol, pred_remarks
                    )
                    
                    st.success(f"✅ Patient registered successfully! Assigned Patient ID: {patient_id}")
                    # Cache standard registration in session state to display summary card in col_f2
                    st.session_state["last_registered"] = {
                        "id": patient_id,
                        "name": reg_name,
                        "email": reg_email,
                        "dob": str(reg_dob),
                        "glucose": reg_glu,
                        "hb": reg_hb,
                        "chol": reg_chol,
                        "remarks": pred_remarks
                    }
                    
    with col_f2:
        st.markdown("### 🔬 AI/ML Diagnostics Console")
        st.markdown("When you register a patient or type inputs, the clinical Random Forest models run inference.")
        
        # Real-time preview indicator box
        if "last_registered" in st.session_state:
            lr = st.session_state["last_registered"]
            st.markdown(f"#### 📄 Last Registered Patient Card (ID: {lr['id']})")
            
            c_meta1, c_meta2 = st.columns(2)
            c_meta1.metric("Name", lr['name'])
            c_meta2.metric("Email Address", lr['email'])
            
            st.markdown("**ML Generated Diagnosis & Remarks:**")
            st.markdown(f'<div class="report-box">{lr["remarks"]}</div>', unsafe_allow_html=True)
        else:
            st.info("Intake form predictions are rendered here upon submission. Try filling out the form and clicking 'Run ML Assessment'.")

# ----------------- PAGE 4: ML MODEL STUDIO -----------------
elif menu == "🤖 ML Model Studio":
    st.markdown("# 🤖 Aegis Clinical ML Model Studio")
    st.markdown("Transparency and analysis of the Scikit-Learn Random Forest diagnostic models trained on clinical cohort distributions.")
    
    with st.spinner("Calculating ML Studio statistics..."):
        metrics = model.get_model_metrics()
        
    col_m1, col_m2, col_m3 = st.columns(3)
    
    with col_m1:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #0e7490;">
            <div class="metric-card-title">Diabetes Model Accuracy</div>
            <div class="metric-card-value">{metrics['diabetes_acc']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #ec4899;">
            <div class="metric-card-title">Anemia Model Accuracy</div>
            <div class="metric-card-value">{metrics['anemia_acc']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #f59e0b;">
            <div class="metric-card-title">Cardio Model Accuracy</div>
            <div class="metric-card-value">{metrics['cardio_acc']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    st.markdown("### 📊 Model Feature Importance Profile")
    st.markdown("See which biological factors (Fasting Glucose, Haemoglobin, Total Cholesterol, and Age) contribute most heavily to our model's diagnostic classification.")
    
    # Feature Importances Plotting
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    features = metrics['features']
    
    # Diabetes
    sns.barplot(x=metrics['importances']['diabetes'], y=features, palette="mako", ax=axes[0])
    axes[0].set_title("Diabetes Classifier", fontsize=9, fontweight="semibold")
    axes[0].set_xlabel("Relative Importance")
    
    # Anemia
    sns.barplot(x=metrics['importances']['anemia'], y=features, palette="pink", ax=axes[1])
    axes[1].set_title("Anemia Classifier", fontsize=9, fontweight="semibold")
    axes[1].set_xlabel("Relative Importance")
    
    # Cardio
    sns.barplot(x=metrics['importances']['cardio'], y=features, palette="flare", ax=axes[2])
    axes[2].set_title("Cardio Classifier", fontsize=9, fontweight="semibold")
    axes[2].set_xlabel("Relative Importance")
    
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    st.markdown("### 🔄 Re-Train ML Engine")
    st.markdown("If you modify models or wish to refresh the cached Scikit-Learn weights using a freshly generated synthetic cohort, you can trigger re-training here.")
    
    if st.button("⚡ Retrain & Cache Models Now"):
        with st.spinner("Re-generating synthetic clinical cohorts and training new Random Forests..."):
            res = model.train_and_cache_models()
        st.success(f"Models successfully trained and updated! New Accuracies: Diabetes: {res['diabetes_acc']*100:.1f}%, Cardio: {res['cardio_acc']*100:.1f}%, Anemia: {res['anemia_acc']*100:.1f}%")
        st.rerun()
