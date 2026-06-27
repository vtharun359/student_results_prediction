import numpy as np
import pandas as pd
np.random.seed(42)
n = 500
hours_study = np.random.randint(1, 13, n)
attendance = np.random.randint(40, 101, n)
previous_marks = np.random.randint(30, 101, n)
assignments_done = np.random.randint(0, 11, n)
sleep_hours = np.random.randint(4, 11, n)
score = (
    hours_study * 3.5 +
    attendance * 0.3 +
    previous_marks * 0.4 +
    assignments_done * 2 -
    sleep_hours * 0.5
)
result = (score >= score.mean()).astype(int)
df = pd.DataFrame({
    "Hours_Study": hours_study,
    "Attendance": attendance,
    "Previous_Marks": previous_marks,
    "Assignments_Done": assignments_done,
    "Sleep_Hours": sleep_hours,
    "Result": result
})
df.to_csv("student_data.csv", index=False)
print("Dataset Created Successfully")
print(df.head())
