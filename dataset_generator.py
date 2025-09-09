# dataset_generator.py
import numpy as np
import pandas as pd

def generate_synthetic(n=2000, seed=42):
    np.random.seed(seed)
    age = np.random.randint(18, 85, n)
    sex = np.random.choice(['M','F'], n, p=[0.5,0.5])
    bmi = np.round(np.random.normal(27, 5, n),1)
    standing_hours = np.random.choice([0,1,2,4,8,10], n, p=[0.1,0.15,0.25,0.25,0.15,0.1])
    pregnancy_history = np.where(sex=='F', np.random.binomial(1, 0.45, n), 0)
    family_history = np.random.binomial(1, 0.25, n)
    smoking = np.random.binomial(1, 0.2, n)
    symptom_severity = np.random.randint(0,6,n)  # 0-5 scale
    ceap = np.random.choice([0,1,2,3,4,5,6], n, p=[0.2,0.25,0.25,0.15,0.08,0.04,0.03])
    ultrasound_reflux = np.random.binomial(1, 0.3, n)

    # simplistic rule to set target: combine severity, reflux, CEAP, age, BMI, pregnancy, standing
    risk_score = (symptom_severity * 2 + ultrasound_reflux*3 + (ceap>=2).astype(int)*3 +
                  (age>60).astype(int)*1 + (bmi>30).astype(int)*1 + pregnancy_history*1 + (standing_hours>=8).astype(int)*1)
    needs_treatment = (risk_score >= 5).astype(int)

    df = pd.DataFrame({
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'standing_hours': standing_hours,
        'pregnancy_history': pregnancy_history,
        'family_history': family_history,
        'smoking': smoking,
        'symptom_severity': symptom_severity,
        'ceap': ceap,
        'ultrasound_reflux': ultrasound_reflux,
        'needs_treatment': needs_treatment
    })
    return df

if __name__ == "__main__":
    df = generate_synthetic(2000)
    df.to_csv('varicose_dataset.csv', index=False)
    print("Saved varicose_dataset.csv with", len(df), "rows.")
