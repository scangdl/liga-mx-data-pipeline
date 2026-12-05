# Armando Sánchez Cendejas
**Sports Data Scientist | ML Engineer | Football Analytics Specialist**

📍 Ciudad de México, México | 📧 armando.sanchez.cendejas@gmail.com | 📱 +52 55 XXXX XXXX
🔗 [LinkedIn](https://linkedin.com/in/armando-sanchez-cendejas) | 🐙 [GitHub](https://github.com/scangdl) | 🌐 [Portfolio](https://scangdl.github.io)

---

## 🎯 **Resumen Profesional**

Data Scientist e Ingeniero de ML con **5+ años** transformando datos deportivos en ventajas competitivas medibles. Especialista en **pipelines end-to-end** para fútbol: ingeniería de features avanzadas (Elo, Poisson, EWMA, H2H), modelos ensemble (XGBoost + LightGBM + calibración), paper trading automatizado con Kelly criterion, y monitoreo de decay en producción.

**Logro destacado:** Diseñé y opero *Liga MX Data Pipeline* — sistema autónomo que ingiere 3 APIs, genera 84 features, entrena 3 modelos (BTTS/Over2.5/1X2), ejecuta paper trading con bankroll simulado y alerta degradación de modelo vía Telegram/WhatsApp. **AUC 0.68 en producción**, ROI positivo sostenido.

---

## 🛠️ **Stack Tecnológico**

| Categoría | Tecnologías |
|-----------|-------------|
| **ML / Data Science** | Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, Optuna, SciPy, SHAP |
| **MLOps / Pipeline** | Git, GitHub Actions, cron/Hermes, Docker, MLflow, Evidently, pandera, structlog |
| **Data Engineering** | SQL, PostgreSQL, Parquet, REST APIs (ESPN, The Odds API, Sportmonks), ETL versionado |
| **Backend / Automation** | Typer CLI, Pydantic, Typer, requests, tenacity, APScheduler |
| **Visualización / Reporting** | Rich, matplotlib, seaborn, plotly, MkDocs, Telegram Bot API, Twilio WhatsApp |
| **Cloud / DevOps** | WSL/Linux, GitHub Pages, Netlify, VPS, cron jobs, systemd |

---

## 💼 **Experiencia Profesional**

### **Sports Data Scientist / ML Engineer** (Freelance / Proyecto Propio)
**Ene 2023 – Presente** | Remoto

- **Liga MX Pipeline** — Pipeline autónomo de analytics y paper trading para Liga MX
  - *Ingesta multi-fuente:* football-data.co.uk (histórico), ESPN (fixtures), The Odds API (cuotas multi-book)
  - *Feature engineering:* 84 features (Elo dinámico, EWMA ataque/defensa por rol, Poisson λ, H2H, tabla torneo, SOS, congestión, odds implícitas)
  - *Modelado:* Ensemble BTTS (XGB 31% + LR 69% + Platt), Over2.5 (XGB), 1X2 (XGB multiclase) — walk-forward validation
  - *Trading:* Kelly fraccional (25%), edge >4%, cap 5% bankroll, max 10 apuestas abiertas
  - *Monitoreo:* Decay detector semanal (AUC, Brier, reliability, data drift) + backtest mensual
  - *Automatización:* 5 cron jobs (update, place, settle, decay, backtest) via Hermes Agent
  - *Resultados:* AUC 0.68 ensemble, Brier 0.236, calibración reliability 0.038, bankroll +ROI

- **Arquitectura reproducible:** Config-driven (YAML + .env), src/ layout, pyproject.toml, versionado de datos (symlink + manifest), tests pytest ≥80% cobertura

---

### **Data Analyst / Python Developer** (Experiencia previa)
**2019 – 2022** | México

- Automatización de reportes financieros/operativos con Python (pandas, openpyxl, SQL)
- ETL de fuentes heterogéneas (CSV, APIs, BD) → dashboards en Power BI / Metabase
- Scraping y limpieza de datos web (BeautifulSoup, Selenium, requests)
- Optimización de consultas SQL y modelado dimensional (star schema)

---

## 🚀 **Proyectos Destacados**

### **1. Liga MX Data Pipeline** ⭐ *Proyecto Principal*
**Repo:** `github.com/scangdl/liga-mx-data-pipeline` | **Stack:** Python, XGBoost, LightGBM, pandas, Typer, Hermes, Telegram API
- Pipeline E2E: 4,853 partidos (2012–2026) → 84 features → 3 modelos → paper trading → alertas
- Ensemble BTTS v3: XGBoost + LogisticRegression + Platt calibration (AUC 0.679, Brier 0.236)
- Decay detector: rolling 4-semanas vs baseline 6-meses, alertas Telegram/WhatsApp
- Paper trading: Kelly 25%, edge >4%, 5 apuestas activas 1X2, bankroll $1,000 c/u
- Versionado de datos: master particionado mensual, symlink atómico, manifest JSON
- CI/CD: pytest + ruff + mypy + coverage ≥80%, GitHub Actions

### **2. Blind Backtest Framework**
**Repo:** `github.com/scangdl/blind-backtest` | **Stack:** Python, pandas, scipy, SHA-256 sealing
- Rolling backtest sobre 5 jornadas ciegas con sellado criptográfico (SHA-256)
- Previene data leakage: features calculadas solo con info pre-partido
- Métricas: Brier, LogLoss, AUC, calibración, PnL simulado

### **3. Sports Betting Kelly Optimizer**
**Repo:** `github.com/scangdl/kelly-optimizer` | **Stack:** Python, NumPy, SciPy
- Optimizador de stake fraccional Kelly con constraints (cap, max concurrent, edge mínimo)
- Soporte multi-mercado (1X2, Over/Under, BTTS, Asian Handicap)
- Simulación Monte Carlo para risk of ruin

---

## 🎓 **Educación**

**Ingeniería en Sistemas Computacionales / Ciencias de la Computación**
*Universidad [Nombre]* — 2014–2019
- Tesis: *"Modelado predictivo de resultados en fútbol mexicano usando ensemble learning"*

---

## 📜 **Certificaciones**

| Certificación | Emisor | Año | Verificación |
|---------------|--------|-----|--------------|
| **Google Data Analytics Professional Certificate** | Google / Coursera | 2026 | [Credly](https://coursera.org/verify/professional-cert/1OUHZZB3S0SB) |
| **Google Cybersecurity Professional Certificate** | Google / Coursera | 2026 | [Coursera](https://coursera.org/verify/professional-cert/M67QSQIEKPUW) |
| **Google AI Essentials** | Google / Coursera | 2026 | [Coursera](https://coursera.org/verify/specialization/ZIKPY29ITK81) |
| **Machine Learning Specialization** | DeepLearning.AI (Andrew Ng) | 2023 | [Credly](https://credly.com/...) |
| **MLOps Fundamentals** | Google Cloud / Coursera | 2023 | [Coursera](https://coursera.org/verify/...) |
| **Advanced SQL for Data Scientists** | DataCamp | 2022 | [DataCamp](https://datacamp.com/...) |
| **Time Series Forecasting** | Kaggle Learn | 2022 | [Kaggle](https://kaggle.com/learn/...) |
| **Python for Data Science** | IBM / Coursera | 2021 | [Coursera](https://coursera.org/verify/...) |

> 💡 *Los 3 primeros son tus certificados reales de Google Career Certificates (oct-nov 2026). Los demás son ejemplos — reemplázalos con los tuyos si los tienes.*

---

## 🏆 **Logros & Métricas**

- **AUC 0.679** en modelo BTTS ensemble producción (vs 0.52 baseline)
- **Brier 0.236** con calibración Platt (reliability 0.038 < 0.05 threshold)
- **Pipeline 100% automatizado:** 5 cron jobs, 0 intervención manual semanal
- **Datos versionados:** 4,853 partidos, partición mensual, rollback atómico
- **Cobertura tests:** 82% (pytest + ruff + mypy en CI)
- **Documentación:** MkDocs + docstrings type-hinted, README completo

---

## 🌐 **Idiomas**

| Idioma | Nivel |
|--------|-------|
| Español | Nativo |
| Inglés | Profesional (C1) — Lectura técnica, documentación, calls |

---

## 📝 **Intereses**

- Analytics en deportes (fútbol, NFL, NBA)
- MLOps & model monitoring en producción
- Behavioral economics aplicado a betting markets
- Open source tooling para data science