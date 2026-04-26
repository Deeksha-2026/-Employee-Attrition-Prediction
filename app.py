import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Employee Attrition Prediction", page_icon="👥", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #f0f4f8; color: #1a202c; }
    h1, h2, h3 { color: #2d3748; }
    .stButton>button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; border: none; border-radius: 8px;
        padding: 10px 24px; font-weight: bold;
    }
    div[data-testid="metric-container"] {
        background: white; border-radius: 10px; padding: 10px;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def generate_attrition_data(n=1000):
    np.random.seed(42)
    data = {
        'Age': np.random.randint(22, 60, n),
        'YearsAtCompany': np.random.randint(0, 30, n),
        'MonthlyIncome': np.random.randint(2000, 20000, n),
        'DistanceFromHome': np.random.randint(1, 30, n),
        'NumCompaniesWorked': np.random.randint(0, 10, n),
        'PercentSalaryHike': np.random.randint(10, 25, n),
        'TotalWorkingYears': np.random.randint(0, 35, n),
        'TrainingTimesLastYear': np.random.randint(0, 7, n),
        'YearsInCurrentRole': np.random.randint(0, 18, n),
        'YearsSinceLastPromotion': np.random.randint(0, 15, n),
        'Department': np.random.choice(['Sales', 'R&D', 'HR'], n, p=[0.3, 0.55, 0.15]),
        'JobRole': np.random.choice(['Manager', 'Executive', 'Developer', 'Analyst', 'Associate'], n),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n),
        'OverTime': np.random.choice(['Yes', 'No'], n, p=[0.28, 0.72]),
        'JobSatisfaction': np.random.randint(1, 5, n),
        'WorkLifeBalance': np.random.randint(1, 5, n),
        'EnvironmentSatisfaction': np.random.randint(1, 5, n),
        'JobInvolvement': np.random.randint(1, 5, n),
        'PerformanceRating': np.random.randint(3, 5, n),
        'StockOptionLevel': np.random.randint(0, 4, n),
        'BusinessTravel': np.random.choice(['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'], n),
    }
    df = pd.DataFrame(data)
    attrition_prob = (
        (df['OverTime'] == 'Yes').astype(float) * 0.25 +
        (df['JobSatisfaction'] < 2).astype(float) * 0.2 +
        (df['YearsAtCompany'] < 3).astype(float) * 0.15 +
        (df['WorkLifeBalance'] < 2).astype(float) * 0.15 +
        (df['MaritalStatus'] == 'Single').astype(float) * 0.1 +
        (df['MonthlyIncome'] < 4000).astype(float) * 0.1 +
        (df['BusinessTravel'] == 'Travel_Frequently').astype(float) * 0.1 +
        np.random.uniform(0, 0.15, n)
    )
    df['Attrition'] = (attrition_prob > 0.5).astype(int)
    return df

@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    df_enc = df.copy()
    cat_cols = ['Department', 'JobRole', 'MaritalStatus', 'OverTime', 'BusinessTravel']
    for col in cat_cols:
        df_enc[col] = le.fit_transform(df_enc[col])
    X = df_enc.drop('Attrition', axis=1)
    y = df_enc['Attrition']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    model = RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced')
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'cm': confusion_matrix(y_test, y_pred),
        'fpr': roc_curve(y_test, y_prob)[0],
        'tpr': roc_curve(y_test, y_prob)[1],
        'feature_names': X.columns.tolist(),
        'importances': model.feature_importances_,
    }
    return model, scaler, X.columns.tolist(), metrics

def encode_inputs(vals):
    dept_map = {'HR': 0, 'R&D': 1, 'Sales': 2}
    role_map = {'Analyst': 0, 'Associate': 1, 'Developer': 2, 'Executive': 3, 'Manager': 4}
    marital_map = {'Divorced': 0, 'Married': 1, 'Single': 2}
    ot_map = {'No': 0, 'Yes': 1}
    travel_map = {'Non-Travel': 0, 'Travel_Frequently': 1, 'Travel_Rarely': 2}
    return [
        vals['age'], vals['years_at'], vals['income'], vals['distance'],
        vals['num_companies'], vals['salary_hike'], vals['total_years'],
        vals['training'], vals['years_role'], vals['years_promo'],
        dept_map[vals['dept']], role_map[vals['role']], marital_map[vals['marital']],
        ot_map[vals['overtime']], vals['job_sat'], vals['wlb'], vals['env_sat'],
        vals['job_inv'], vals['perf'], vals['stock'], travel_map[vals['travel']]
    ]

def main():
    st.title("👥 Employee Attrition Prediction")
    st.markdown("*Identify at-risk employees and retain top talent with Machine Learning*")

    df = generate_attrition_data()
    model, scaler, feature_names, metrics = train_model(df)

    tab1, tab2, tab3 = st.tabs(["🔮 Predict Risk", "📊 Model Performance", "📈 Workforce Insights"])

    with tab1:
        st.subheader("Employee Profile")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", 22, 60, 32)
            years_at = st.slider("Years at Company", 0, 30, 5)
            income = st.number_input("Monthly Income ($)", 2000, 20000, 6000, step=500)
            distance = st.slider("Distance from Home (km)", 1, 30, 10)
            num_companies = st.slider("No. of Companies Worked", 0, 10, 2)
            salary_hike = st.slider("Salary Hike (%)", 10, 25, 15)
            travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
        with col2:
            total_years = st.slider("Total Working Years", 0, 35, 8)
            training = st.slider("Training Times (Last Year)", 0, 6, 3)
            years_role = st.slider("Years in Current Role", 0, 18, 3)
            years_promo = st.slider("Years Since Last Promotion", 0, 15, 2)
            dept = st.selectbox("Department", ["R&D", "Sales", "HR"])
            role = st.selectbox("Job Role", ["Manager", "Executive", "Developer", "Analyst", "Associate"])
        with col3:
            marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
            overtime = st.selectbox("Overtime", ["No", "Yes"])
            job_sat = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
            wlb = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
            env_sat = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
            job_inv = st.slider("Job Involvement (1-4)", 1, 4, 3)
            perf = st.selectbox("Performance Rating", [3, 4])
            stock = st.slider("Stock Option Level", 0, 3, 1)

        if st.button("🔍 Predict Attrition Risk"):
            input_vals = dict(age=age, years_at=years_at, income=income, distance=distance,
                              num_companies=num_companies, salary_hike=salary_hike,
                              total_years=total_years, training=training, years_role=years_role,
                              years_promo=years_promo, dept=dept, role=role, marital=marital,
                              overtime=overtime, job_sat=job_sat, wlb=wlb, env_sat=env_sat,
                              job_inv=job_inv, perf=perf, stock=stock, travel=travel)
            encoded = encode_inputs(input_vals)
            input_sc = scaler.transform([encoded])
            pred = model.predict(input_sc)[0]
            prob = model.predict_proba(input_sc)[0][1]

            col_a, col_b = st.columns(2)
            with col_a:
                risk_level = "🔴 HIGH RISK" if prob > 0.6 else "🟡 MEDIUM RISK" if prob > 0.35 else "🟢 LOW RISK"
                if pred == 1:
                    st.error(f"**{risk_level}** — {prob*100:.1f}% attrition probability")
                    recs = []
                    if overtime == "Yes": recs.append("• Reduce overtime workload")
                    if job_sat < 3: recs.append("• Improve job satisfaction")
                    if wlb < 3: recs.append("• Improve work-life balance")
                    if income < 5000: recs.append("• Consider salary review")
                    if years_promo > 5: recs.append("• Evaluate promotion opportunity")
                    if recs:
                        st.markdown("**Recommended HR Actions:**\n" + "\n".join(recs))
                else:
                    st.success(f"**{risk_level}** — {prob*100:.1f}% attrition probability")
                    st.markdown("**Employee Status:**\n• Likely to stay\n• Strong retention indicators\n• Consider growth opportunities")
            with col_b:
                fig, ax = plt.subplots(figsize=(4, 3), facecolor='#f0f4f8')
                ax.set_facecolor('#f0f4f8')
                colors = ['#667eea', '#e53e3e'] if pred == 1 else ['#667eea', '#e53e3e']
                bars = ax.bar(['Stay', 'Leave'], [1 - prob, prob], color=['#48bb78', '#e53e3e'], width=0.5)
                ax.set_ylim(0, 1)
                ax.set_ylabel('Probability', color='#2d3748')
                ax.tick_params(colors='#2d3748')
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_title('Attrition Probability', color='#2d3748')
                st.pyplot(fig)
                plt.close()

    with tab2:
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
        col2.metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}")
        col3.metric("Model", "Random Forest")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5, 4), facecolor='#f0f4f8')
            ax.set_facecolor('#f0f4f8')
            sns.heatmap(metrics['cm'], annot=True, fmt='d', cmap='Purples',
                        xticklabels=['Stay', 'Leave'],
                        yticklabels=['Stay', 'Leave'], ax=ax)
            ax.set_title('Confusion Matrix', color='#2d3748')
            st.pyplot(fig)
            plt.close()
        with col_b:
            st.subheader("ROC Curve")
            fig, ax = plt.subplots(figsize=(5, 4), facecolor='#f0f4f8')
            ax.set_facecolor('#f0f4f8')
            ax.plot(metrics['fpr'], metrics['tpr'], color='#667eea', lw=2,
                    label=f"AUC = {metrics['roc_auc']:.3f}")
            ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
            ax.set_xlabel('False Positive Rate', color='#2d3748')
            ax.set_ylabel('True Positive Rate', color='#2d3748')
            ax.set_title('ROC Curve', color='#2d3748')
            ax.legend()
            for spine in ax.spines.values():
                spine.set_color('#e2e8f0')
            st.pyplot(fig)
            plt.close()

        st.subheader("Top Feature Importances")
        fig, ax = plt.subplots(figsize=(10, 4), facecolor='#f0f4f8')
        ax.set_facecolor('#f0f4f8')
        idx = np.argsort(metrics['importances'])[-15:]
        ax.barh(np.array(metrics['feature_names'])[idx], metrics['importances'][idx],
                color='#667eea', edgecolor='none')
        ax.set_xlabel('Importance', color='#2d3748')
        ax.set_title('Feature Importances', color='#2d3748')
        ax.tick_params(colors='#2d3748')
        for spine in ax.spines.values():
            spine.set_color('#e2e8f0')
        st.pyplot(fig)
        plt.close()

    with tab3:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Employees", len(df))
        col2.metric("Attrition Count", int(df['Attrition'].sum()))
        col3.metric("Attrition Rate", f"{df['Attrition'].mean()*100:.1f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(5, 3), facecolor='#f0f4f8')
            ax.set_facecolor('#f0f4f8')
            df.groupby('Department')['Attrition'].mean().mul(100).plot(
                kind='bar', ax=ax, color=['#667eea', '#764ba2', '#a78bfa'], edgecolor='none')
            ax.set_title('Attrition Rate by Department (%)', color='#2d3748')
            ax.set_xlabel('')
            ax.set_ylabel('%')
            ax.tick_params(colors='#2d3748', rotation=15)
            for spine in ax.spines.values():
                spine.set_color('#e2e8f0')
            st.pyplot(fig)
            plt.close()
        with col_b:
            fig, ax = plt.subplots(figsize=(5, 3), facecolor='#f0f4f8')
            ax.set_facecolor('#f0f4f8')
            df.groupby('OverTime')['Attrition'].mean().mul(100).plot(
                kind='bar', ax=ax, color=['#48bb78', '#e53e3e'], edgecolor='none')
            ax.set_title('Attrition Rate by Overtime (%)', color='#2d3748')
            ax.set_xlabel('')
            ax.set_ylabel('%')
            ax.tick_params(colors='#2d3748', rotation=0)
            for spine in ax.spines.values():
                spine.set_color('#e2e8f0')
            st.pyplot(fig)
            plt.close()
        st.dataframe(df.head(20), use_container_width=True)

if __name__ == "__main__":
    main()
