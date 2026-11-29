
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Page config
st.set_page_config(
    page_title='Loan Default Prediction',
    page_icon=':money_with_wings:',
    layout='wide'
)

# Load the trained model and features
@st.cache_resource
def load_model_and_features():
    model = joblib.load('loan_default_model.pkl')
    model_columns = joblib.load('model_columns.pkl')
    return model, model_columns

try:
    model, model_columns = load_model_and_features()
except Exception as e:
    st.error(f"Error loading model or feature configuration: {e}")
    st.stop()

# App layout & header
st.markdown('<h1 style="text-align: center; color: #2C3E50;">Loan Default Prediction Dashboard</h1>', unsafe_allow_html=True)
st.markdown('---')

# Main Layout columns
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Customer Loan Details")
    st.write("Please fill in the details below to predict the likelihood of default:")
    
    # Feature input sliders & selection boxes (matching encoded features)
    age = st.slider('Age', 18, 100, 35)
    income = st.number_input('Income ($)', min_value=0, value=50000, step=1000)
    loan_amount = st.number_input('Loan Amount ($)', min_value=0, value=15000, step=1000)
    credit_score = st.slider('Credit Score', 300, 850, 650)
    months_employed = st.slider('Months Employed', 0, 120, 24)
    num_credit_lines = st.slider('Number of Credit Lines', 0, 15, 3)
    interest_rate = st.slider('Interest Rate (%)', 1.0, 30.0, 5.0, step=0.1)
    loan_term = st.slider('Loan Term (months)', 1, 360, 36)
    dti_ratio = st.slider('DTI Ratio', 0.0, 1.0, 0.3, step=0.01)

    # Categoricals
    education = st.selectbox('Education Level', ['High School', "Master's", 'PhD', 'Bachelor's'])
    employment_type = st.selectbox('Employment Type', ['Unemployed', 'Part-time', 'Self-employed', 'Full-time'])
    marital_status = st.selectbox('Marital Status', ['Married', 'Single', 'Divorced'])
    loan_purpose = st.selectbox('Loan Purpose', ['Business', 'Education', 'Home', 'Other', 'Auto'])
    has_mortgage = st.radio('Has Mortgage?', ['Yes', 'No'])
    has_dependents = st.radio('Has Dependents?', ['Yes', 'No'])
    has_cosigner = st.radio('Has Co-Signer?', ['Yes', 'No'])

with col2:
    st.subheader("Prediction Output")
    
    # Generate input dict mapping to original feature list
    input_data = {
        'Age': age,
        'Income': income,
        'LoanAmount': loan_amount,
        'CreditScore': credit_score,
        'MonthsEmployed': months_employed,
        'NumCreditLines': num_credit_lines,
        'InterestRate': interest_rate,
        'LoanTerm': loan_term,
        'DTIRatio': dti_ratio,
        'Education_High School': 1 if education == 'High School' else 0,
        "Education_Master's": 1 if education == "Master's" else 0,
        'Education_PhD': 1 if education == 'PhD' else 0,
        'EmploymentType_Part-time': 1 if employment_type == 'Part-time' else 0,
        'EmploymentType_Self-employed': 1 if employment_type == 'Self-employed' else 0,
        'EmploymentType_Unemployed': 1 if employment_type == 'Unemployed' else 0,
        'MaritalStatus_Married': 1 if marital_status == 'Married' else 0,
        'MaritalStatus_Single': 1 if marital_status == 'Single' else 0,
        'HasMortgage_Yes': 1 if has_mortgage == 'Yes' else 0,
        'HasDependents_Yes': 1 if has_dependents == 'Yes' else 0,
        'LoanPurpose_Business': 1 if loan_purpose == 'Business' else 0,
        'LoanPurpose_Education': 1 if loan_purpose == 'Education' else 0,
        'LoanPurpose_Home': 1 if loan_purpose == 'Home' else 0,
        'LoanPurpose_Other': 1 if loan_purpose == 'Other' else 0,
        'HasCoSigner_Yes': 1 if has_cosigner == 'Yes' else 0
    }
    
    # Align columns to exact format training features had
    input_df = pd.DataFrame([input_data])
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    if st.button('Predict Default risk'):
        prediction = model.predict(input_df)[0]
        
        try:
            probability = model.predict_proba(input_df)[0][1]
        except:
            probability = None

        st.write('---')
        if prediction == 1:
            st.error("⚠️ HIGH RISK: The model predicts this applicant is likely to DEFAULT.")
        else:
            st.success("✅ APPROVED: The model predicts low likelihood of default.")

        if probability is not None:
            st.metric(label="Estimated Default Probability", value=f"{probability*100:.2f}%")
