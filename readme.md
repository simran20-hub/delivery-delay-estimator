# 🚚 Delivery Delay Prediction System

A simple Machine Learning project that predicts:
- Whether a delivery will be delayed or not
- Estimated profit per order

Built using **Scikit-learn** and deployed with **Streamlit**.

---

## 📌 Features

- Binary classification: Delay (Yes/No)
- Regression model: Predicts profit per order
- Interactive UI using Streamlit
- Easy-to-use input form

---

## 📂 Project Structure
project/
│
├── train.py # Model training script
├── model_clean.pkl # Trained model file
├── streamlit_app.py # Streamlit app
├── requirements.txt # Dependencies



---

## ⚙️ Installation

```bash
pip install -r requirements.txt

## ▶️ Run the App
```bash
streamlit run streamlit_app.py

## 🧠 Model Details
Classifier: Random Forest (Delay prediction)
Regressor: Random Forest (Profit prediction)
Input features include shipping days, weather, location, and order details


## ⚠️ Note
The “Estimated Value” shown is profit per order, not delay time.
Can be extended to predict delay in days for better real-world usage.

## 📈 Future Improvements
Predict delay duration (in days)
Add model explainability (SHAP)
Improve UI/UX
