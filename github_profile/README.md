# 👋 Hi, I'm Armando Sánchez Cendejas

**Sports Data Scientist & ML Engineer** • Football Analytics • End-to-End ML Pipelines • Production MLOps

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/armando-sanchez-cendejas)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:armando.sanchez.cendejas@gmail.com)
[![Portfolio](https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=githubpages&logoColor=white)](https://scangdl.github.io)
[![CV](https://img.shields.io/badge/CV-4285F4?style=for-the-badge&logo=googledocs&logoColor=white)](https://scangdl.github.io/cv_armando_sanchez.html)

---

## 🏆 **Proyecto Estrella: Liga MX Data Pipeline**

[![Repo](https://img.shields.io/badge/GitHub-scangdl%2Fliga--mx--data--pipeline-181717?style=flat-square&logo=github)](https://github.com/scangdl/liga-mx-data-pipeline)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)]()
[![XGBoost](https://img.shields.io/badge/XGBoost-EC5824?style=flat-square&logo=xgboost&logoColor=white)]()
[![LightGBM](https://img.shields.io/badge/LightGBM-00A3E0?style=flat-square&logo=lightgbm&logoColor=white)]()
[![MLOps](https://img.shields.io/badge/MLOps-Production-4B32C3?style=flat-square&logo=mlflow&logoColor=white)]()

**Pipeline autónomo end-to-end para analytics y paper trading en Liga MX** — en producción desde 2023.

| Métrica | Valor |
|---------|-------|
| **AUC Ensemble BTTS** | `0.679` |
| **Brier Score (calibrado)** | `0.236` |
| **Reliability (Platt)** | `0.038` |
| **Features ingenieradas** | `84` |
| **Partidos históricos** | `4,853` (2012–2026) |
| **Cron jobs autónomos** | `5` |
| **Cobertura tests** | `82%` |

### 🔧 **Arquitectura**
```
football-data.co.uk + ESPN + The Odds API
        ↓
   ETL + Versionado (symlink + manifest)
        ↓
   Feature Engineering (84 features: Elo, Poisson λ, EWMA, H2H, SOS, congestión, odds implícitas)
        ↓
   Ensemble Models: BTTS (XGB+LR+Platt) | Over2.5 (XGB) | 1X2 (XGB multiclase)
        ↓
   Paper Trading (Kelly 25%, edge>4%, cap5%) + Decay Detection (semanal) + Backtest (mensual)
        ↓
   Alertas: Telegram Bot + Twilio WhatsApp
```

### 🎯 **Highlights**
- ✅ **Walk-forward validation** (nunca random split) + **Blind backtest** con sellado SHA-256
- ✅ **Config-driven**: YAML + .env, `src/` layout, `pyproject.toml`, editable install, CLI Typer
- ✅ **CI/CD**: pytest + ruff + mypy + coverage ≥82% en GitHub Actions
- ✅ **MLOps real**: MLflow tracking, Evidently data drift, pandera schema validation, structlog JSON logging

---

## 🚀 **Otros Proyectos**

| Proyecto | Descripción | Stack |
|----------|-------------|-------|
| **[Blind Backtest Framework](https://github.com/scangdl/blind-backtest)** | Rolling backtest 5 jornadas con sellado criptográfico SHA-256 anti-leakage | Python, pandas, scipy |
| **[Kelly Optimizer](https://github.com/scangdl/kelly-optimizer)** | Stake fraccional Kelly multi-mercado (1X2, O/U, BTTS, Asian) + Monte Carlo risk of ruin | Python, NumPy, SciPy |

---

## 🛠️ **Tech Stack**

### 🤖 Machine Learning
`XGBoost` `LightGBM` `scikit-learn` `Optuna` `Ensemble Learning` `Platt Calibration` `Walk-Forward Validation` `Feature Engineering` `SHAP` `Time Series`

### 🔧 MLOps & Pipeline
`GitHub Actions` `cron/Hermes` `Docker` `MLflow` `Evidently` `pandera` `structlog` `Data Versioning` `Model Monitoring` `Decay Detection`

### 📊 Data Engineering
`pandas` `NumPy` `SQL/PostgreSQL` `Parquet` `REST APIs` `ETL/ELT` `Data Versioning` `Schema Validation` `Web Scraping`

### ⚽ Sports Analytics
`Elo Ratings` `Poisson Modeling` `EWMA Attack/Defense` `H2H Analysis` `Kelly Criterion` `Paper Trading` `Odds Modeling` `Market Efficiency` `Risk Management`

### 💻 Backend & Tools
`Python 3.10+` `Typer CLI` `Pydantic` `requests/tenacity` `APScheduler` `Rich/plotly` `pytest/ruff/mypy` `MkDocs` `Linux/WSL`

---

## 📜 **Certificaciones Google Career Certificates (2026)**

| Certificado | Cursos | Verificación |
|-------------|--------|--------------|
| **Google Data Analytics Professional Certificate** | 8 | [Verify](https://coursera.org/verify/professional-cert/1OUHZZB3S0SB) |
| **Google Cybersecurity Professional Certificate** | 9 | [Verify](https://coursera.org/verify/professional-cert/M67QSQIEKPUW) |
| **Google AI Essentials** | 5 | [Verify](https://coursera.org/verify/specialization/ZIKPY29ITK81) |

---

## 📊 **GitHub Stats**

![GitHub Stats](https://github-readme-stats.vercel.app/api?username=scangdl&show_icons=true&theme=tokyonight&hide_border=true&count_private=true)
![Top Langs](https://github-readme-stats.vercel.app/api/top-langs/?username=scangdl&layout=compact&theme=tokyonight&hide_border=true)

---

## 🎯 **Currently**

- 🔧 Operating Liga MX Pipeline (5 cron jobs, autonomous)
- 📈 Tracking paper trading PnL vs model predictions
- 🧪 Experimenting with LightGBM + Optuna for Over 2.5
- 📚 Learning: Advanced MLOps patterns, causal inference in sports

---

## 💬 **Let's Connect**

Open to: **Full-time • Contract • Consulting** | **Sports Data Science • ML Engineering • Quant Research**

> *"Data without domain knowledge is noise. Domain knowledge without data is opinion. Together they're insight."*

**📫 Reach me:** `armando.sanchez.cendejas@gmail.com` | [LinkedIn](https://linkedin.com/in/armando-sanchez-cendejas)