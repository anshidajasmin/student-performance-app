import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Sample training data
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7],
    'Attendance': [60, 70, 75, 80, 85, 90, 95],
    'Previous_Marks': [30, 40, 50, 60, 70, 80, 90],
    'Sleep_Hours': [4, 5, 6, 7, 6, 7, 8],
    'Pass': [0, 0, 0, 1, 1, 1, 1]
}
df = pd.DataFrame(data)

# Train model
X = df[['Hours_Studied', 'Attendance', 'Previous_Marks', 'Sleep_Hours']]
y = df['Pass']
model = LogisticRegression()
model.fit(X, y)

# Web app
st.title("🎓 Student Performance Predictor")
st.write("Enter student details to predict if they will pass or fail.")

hours = st.number_input("Hours Studied per Day", 0, 10)
attendance = st.slider("Attendance (%)", 0, 100, 75)
marks = st.number_input("Previous Marks (%)", 0, 100)
sleep = st.number_input("Sleep Hours", 0, 12)

if st.button("Predict"):
    result = model.predict([[hours, attendance, marks, sleep]])
    if result[0] == 1:
        st.success("✅ The student is likely to PASS!")
    else:
        st.error("❌ The student may FAIL.")
