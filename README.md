# Dataset

Place `heart.csv` in this folder (it is git-ignored on purpose).

**Source:** *Heart Failure Prediction Dataset* on Kaggle (fedesoriano), which combines five public
heart disease datasets (Cleveland, Hungarian, Switzerland, Long Beach VA, Stalog). 918 rows, 11 features,
target column `HeartDisease`.
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

| Column | Description |
|---|---|
| Age | Age in years |
| Sex | M / F |
| ChestPainType | TA (typical angina), ATA (atypical angina), NAP (non-anginal pain), ASY (asymptomatic) |
| RestingBP | Resting blood pressure (mm Hg) |
| Cholesterol | Serum cholesterol (mg/dl); `0` means not recorded |
| FastingBS | 1 if fasting blood sugar > 120 mg/dl, else 0 |
| RestingECG | Normal, ST (ST-T abnormality), LVH (left ventricular hypertrophy) |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Y / N |
| Oldpeak | ST depression induced by exercise |
| ST_Slope | Up, Flat, Down |
| HeartDisease | Target: 1 = heart disease, 0 = normal |
