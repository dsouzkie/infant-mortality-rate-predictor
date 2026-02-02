# 📊 Infant Mortality Rate Forecasting Dashboard

## 🧠 Project Overview
This project is an interactive data science dashboard that forecasts **Infant Mortality Rate (IMR)** for Indian States and Union Territories over the next **10 years** using **Facebook Prophet**.

The model incorporates key socio-economic indicators:
- Fertility
- Education
- Nutrition

In addition to IMR forecasting, the dashboard predicts future trends for these parameters and generates **policy-oriented recommendations** aimed at reducing infant mortality.

---

## 🚀 Features
- 10-year IMR forecasting using Prophet
- Interactive line and bar charts (Dash + Plotly)
- State/UT-wise analysis
- Tabular display of forecasted values
- Automated recommendations based on weakest parameter
- Fully interactive Dash web application

---

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Facebook Prophet
- Dash (Plotly)
- Jupyter Notebook

---

## 📂 Project Structure
```
imr-forecast-dashboard/
├── app.py
├── notebook.ipynb
├── data/
│   └── DDG.xlsx
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 📊 Dataset Information
- Source: Publicly available government datasets
- Sheets included:
  - Infant Mortality Rate (2011–2018)
  - Fertility
  - Education
  - Nutrition
- Level: State / Union Territory

---

## ⚙️ How to Run

### Step 1: Clone the Repository
```
git clone https://github.com/your-username/imr-forecast-dashboard.git
cd imr-forecast-dashboard
```

### Step 2: Install Dependencies
```
pip install -r requirements.txt
```

### Step 3: Run the Application
```
python app.py
```

### Step 4: Open in Browser
```
http://127.0.0.1:8061
```

---

## 📈 Model Methodology
- Time-series forecasting using Prophet
- IMR forecast enhanced using:
  - Fertility
  - Education
  - Nutrition as regressors
- Log transformation for numerical stability
- Independent forecasting of socio-economic parameters
- Recommendation generation using normalized performance scores

---

## 🧩 Output
- Future IMR projections (10 years)
- Forecasted fertility, education, and nutrition trends
- Preventive policy recommendations:
  - Enhance fertility control measures
  - Increase education initiatives
  - Boost nutritional support programs

---

## 🎯 Use Cases
- Public health analytics
- Policy formulation and evaluation
- Academic research
- Data science portfolio project

---

## 🔮 Future Enhancements
- Confidence intervals for forecasts
- Online deployment (Render / HuggingFace Spaces)
- Additional health and socio-economic indicators
- Automated data updates

---

## 👤 Author
**Christy Dsouza**  
B.Tech CSE (AI & ML)  
Christ University, Bangalore

---

## 📜 License
This project is licensed under the **MIT License**.
