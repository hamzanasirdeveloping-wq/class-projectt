# Student Performance Prediction API

A beginner-friendly Flask API that predicts `final_Score` from student features, saves the trained model with joblib, and creates a SHAP summary plot.

## Dataset
Place your CSV in this folder as `student_report_detailed.csv` (recommended) or `student_report.csv`.

Required columns:
`final_Score`, `study_hour`, `age`, `Medu`, `Fedu`, `studytime`, `failures`, `absences`, `G1`, `G2`.

Rows with a blank `final_Score` are excluded from training. Missing feature values are imputed using the median. The supplied sample is very small, so predictions are demonstrations, not reliable academic assessments.

## Run locally (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py train_model.py
py app.py
```
The API runs at `http://127.0.0.1:5000`.

## Test with Postman
- Method: `POST`
- URL: `http://127.0.0.1:5000/predict`
- Headers: `Content-Type: application/json`
- Body: raw → JSON

```json
{
  "study_hour": 7,
  "age": 16,
  "Medu": 3,
  "Fedu": 2,
  "studytime": 2,
  "failures": 0,
  "absences": 2,
  "G1": 13,
  "G2": 14
}
```
The response contains `predicted_final_score`. The exact result depends on the trained model and dataset.

## SHAP
After training, open `shap_summary.png`. The script also prints the three features with the largest mean absolute SHAP values. Those are the top global influences for this fitted model, not proof of causation.

## GitHub
Create an empty GitHub repository, then from this folder run:
```powershell
git init
git add .
git commit -m "Build student performance prediction API"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the remote URL with your repository's actual URL. Do not commit private data or credentials.

## Render
1. Push the project to GitHub.
2. In Render, create a new **Web Service** and connect the repository.
3. Render can use `render.yaml`; otherwise set build command to `pip install -r requirements.txt && python train_model.py` and start command to `gunicorn app:app`.
4. Deploy. Copy the service's public `https://...onrender.com` URL.
5. Test `POST https://YOUR-RENDER-URL/predict` in Postman with the same JSON body.

The public URL is assigned by Render after deployment; it cannot be known in advance.
