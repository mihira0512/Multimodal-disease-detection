# Multimodal Disease Prediction (symptoms + OCR of medical documents)

A Flask web app that predicts the most likely disease from symptoms, which can be entered two ways:
- **Symptom checklist:** pick from 132 symptoms (searchable).
- **Document upload:** upload a prescription, lab note or report (image or PDF). The app extracts the text with **EasyOCR / Tesseract** and matches it against the symptom list.

A **Random Forest** model returns the top 3 likely conditions with confidence scores.

![Python](https://img.shields.io/badge/Python-Flask-000000?logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![OCR](https://img.shields.io/badge/OCR-EasyOCR%20%7C%20Tesseract-blue)

> ⚠️ Educational project only. Not a medical device, and not a substitute for professional diagnosis.

## Results

| Split | Accuracy | Macro-F1 |
|---|---|---|
| Validation (hold-out from Training.csv) | 1.000 | 1.000 |
| **Test set (Testing.csv, 42 cases)** | **0.976** | **0.984** |

From `disease-prediction.ipynb`: Random Forest, `n_estimators=100`, chosen with `GridSearchCV`.

**Caveat:** the training data has only 304 unique symptom patterns among its 4,920 rows. That's why validation accuracy is perfect, and why the 42-case test set is the honest number. Real patient data would be much harder.

![Confusion matrix (validation)](docs/confusion_matrix_validation.png)

## How it works

1. **Data:** 41 diseases and 132 binary symptom columns (`Training.csv`, `Testing.csv`).
2. **Model:** a Random Forest trained in `disease-prediction.ipynb`, saved as `disease_model.pkl`, with `label_encoder.pkl` and `symptom_names.pkl`. If the pickles are missing, `app.py` retrains from `Training.csv`.
3. **Input:**
   - Checklist: selected symptoms become a 132-length binary vector.
   - Upload (`POST /upload`): image or PDF, then OCR (EasyOCR, Tesseract; `pdf2image` for PDFs), then text-to-symptom matching.
4. **Prediction** (`POST /predict`): returns the top 3 diseases with probabilities.

## Run locally

```bash
git clone https://github.com/mihira0512/Multimodal-disease-detection.git
cd Multimodal-disease-detection
pip install -r requirements.txt     # OCR also needs the tesseract and poppler system packages
python app.py                       # http://localhost:5000
```

## Tech stack

Python · Flask · scikit-learn · pandas · NumPy · EasyOCR · pytesseract · pdf2image · OpenCV · HTML/CSS/JavaScript

## Related paper

"Multimodal AI for Early Disease Detection," *International Research Journal of Modernization in Engineering Technology and Science (IRJMETS)*, Vol. 7, Issue 12, Dec 2025. DOI: [10.56726/IRJMETS88035](https://doi.org/10.56726/IRJMETS88035).

## Credits

The symptom–disease dataset is the public [Kaggle "Disease Prediction Using Machine Learning"](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning) dataset.

**Author:** Mihira Puja · [LinkedIn](https://www.linkedin.com/in/mihira051214) · [GitHub](https://github.com/mihira0512)
