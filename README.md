# Industrial Effluent Quality Classifier (Sevenwings Landmark #1)

## 📌 Project Overview
This project is an end-to-end Machine Learning system designed to monitor industrial water discharge in real-time. By combining my background in **Industrial Chemistry** with **Production-Grade ML Engineering**, I built a system that validates sensor data (pH, TDS, Turbidity) via a Pydantic Shield before classifying its safety status.

## 🚀 Technical Stack
- **Model:** Random Forest Classifier (Tuned for high-precision safety)
- **API Framework:** FastAPI
- **Data Validation:** Pydantic (Enterprise Data Contract)
- **Containerization:** Docker & Docker Compose
- **Metrics:** ROC AUC: 0.84 | Class 1 Precision: 0.97

## 🧪 Chemical Safety Logic
The system implements a "Pydantic Shield" to ensure data integrity:
- **pH Level:** Validated between 0-14. Alerts triggered for discharge outside 6.5 - 8.5 range.
- **Electrical Conductivity & TDS:** Monitored for variance that suggests industrial leakage.

## 📈 Performance Analysis
Initial baseline testing with Logistic Regression showed linear limitations (AUC 0.58). Shifting to a **Random Forest** captured non-linear chemical "sweet spots," resulting in a **0.84 ROC AUC**. 

**Safety Note:** The model is optimized for **Precision (0.97)**. When the system flags water as 'Safe', it is correct 97% of the time, drastically reducing the risk of environmental contamination.

## 🛠️ Installation & Deployment
1. Clone the repo.
2. Run `docker-compose up --build`.
3. Access the API at `http://localhost:8000/docs` to test sensor inputs.
