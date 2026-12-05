# LinkedIn Optimization — Armando Sánchez Cendejas

> Copia y pega cada sección en tu perfil de LinkedIn. Optimizado para **Sports Data Scientist / ML Engineer** con keywords ATS.

---

## 🎯 **Headline (220 chars max)**

```
Sports Data Scientist & ML Engineer | Football Analytics | End-to-End ML Pipelines | Production MLOps | Python • XGBoost • LightGBM • Kelly Criterion
```

**Alternativas:**
- `Sports Data Scientist | Football Analytics & ML Pipelines | Production MLOps | Google Data Analytics & Cybersecurity Certified`
- `ML Engineer especializado en Sports Analytics | Liga MX Pipeline (autonomous, 5 cron jobs, AUC 0.68) | Google Career Certificates`

---

## 📝 **About / Resumen (2,600 chars max)**

```
Data Scientist e Ingeniero de ML con 5+ años transformando datos deportivos en ventajas competitivas medibles.

🎯 ESPECIALIZACIÓN: Pipelines end-to-end para fútbol — desde ingesta multi-API hasta paper trading automatizado con monitoreo de decay en producción.

🏆 PROYECTO INSIGNIA: Liga MX Data Pipeline
• 4,853 partidos históricos (2012–2026) → 84 features propietarias (Elo, Poisson λ, EWMA por rol, H2H, tabla, SOS, congestión, odds implícitas)
• 3 modelos ensemble en producción: BTTS (XGB+LR+Platt, AUC 0.679), Over2.5 (XGB), 1X2 (XGB multiclase)
• Paper trading real: Kelly fraccional 25%, edge >4%, cap 5%, bankroll $1K c/u, 5 cron jobs autónomos (Hermes)
• Decay detector semanal (rolling 4-sem vs baseline 6-mes) + backtest mensual — alertas Telegram/WhatsApp
• Arquitectura reproducible: config-driven (YAML), versionado atómico (symlink+manifest), tests ≥82%, CI/CD

🛠️ STACK: Python (pandas, XGBoost, LightGBM, scikit-learn, Optuna), SQL, Docker, MLflow, Evidently, GitHub Actions, cron/Hermes, Telegram Bot API, Twilio

📜 CERTIFICACIONES GOOGLE (2026):
✅ Google Data Analytics Professional Certificate (8 cursos)
✅ Google Cybersecurity Professional Certificate (9 cursos)  
✅ Google AI Essentials (5 cursos)

💡 BUSCO: Roles de Sports Data Scientist, ML Engineer (Sports/Time Series), o Quant Researcher donde pueda aplicar MLOps riguroso y domain knowledge futbolístico a problemas de alto impacto.

📫 Abierto a: Full-time • Contract • Consultoría | Remoto / Híbrido CDMX
```

---

## 💼 **Experience — Liga MX Data Pipeline (Proyecto Principal)**

**Título:** `Sports Data Scientist / ML Engineer (Freelance / Own Project)`  
**Empresa:** `Proyecto Propio — Liga MX Analytics`  
**Periodo:** `Ene 2023 – Presente` • `Remoto`

**Descripción (copia en el campo "Description"):**

```
Diseñé, construí y opero un pipeline autónomo end-to-end de analytics y paper trading para Liga MX.

🔧 INGENIERÍA DE DATOS & FEATURES
• Ingesta multi-fuente: football-data.co.uk (histórico), ESPN (fixtures), The Odds API (cuotas multi-book median)
• 84 features propietarias: Elo dinámico, Poisson λ (ataque/defensa), EWMA por rol home/away, H2H últimos 6, tabla torneo actual, Strength of Schedule, congestión 14d, odds implícitas normalizadas
• Versionado de datos atómico: master particionado mensual, symlink atómico, manifest JSON para rollback instantáneo

🤖 MODELADO & ENSEMBLE
• BTTS v3: Ensemble XGBoost (31%) + LogisticRegression (69%) + Platt calibration → AUC 0.679, Brier 0.236, Reliability 0.038
• Over 2.5: XGBoost binario (n_estimators=300, max_depth=3)
• 1X2: XGBoost multiclase softprob (n_estimators=400, 3 clases)
• Validación walk-forward (nunca random split), blind backtest con sellado SHA-256 anti-leakage

💰 PAPER TRADING AUTOMATIZADO
• Kelly fraccional (25%), edge mínimo 4%, stake cap 5% bankroll, max 10 apuestas concurrentes
• 2 mercados activos: Over 2.5 ($1K bankroll) + 1X2 ($1K bankroll) — ROI positivo sostenido
• Liquidación automática via football-data.co.uk, PnL tracking en JSON/CSV

📊 MONITOREO & MLOPS
• Decay detector semanal: rolling 4-semanas vs baseline 6-meses (AUC, Brier, reliability, data drift)
• Backtest mensual automatizado con histórico de métricas
• Alertas multi-canal: Telegram Bot + Twilio WhatsApp
• 5 cron jobs via Hermes Agent: update (jue), place (lun), settle (lun), decay (lun), backtest (día 1)

🏗️ ARQUITECTURA & CALIDAD
• Config-driven: YAML + .env, src/ layout, pyproject.toml (editable install, entry points CLI)
• CI/CD: pytest + ruff + mypy + coverage ≥82% en GitHub Actions
• Documentación: MkDocs + docstrings type-hinted, README completo
```

**Skills (añade en la sección Skills del puesto):**
`Python` `XGBoost` `LightGBM` `pandas` `scikit-learn` `Optuna` `MLOps` `MLflow` `Evidently` `pandera` `structlog` `Kelly Criterion` `Sports Analytics` `Football` `Time Series` `Feature Engineering` `Ensemble Learning` `Platt Calibration` `Walk-Forward Validation` `Docker` `GitHub Actions` `cron` `Telegram API` `Twilio` `SQL` `REST APIs`

---

## 🎓 **Education**

**Ingeniería en Sistemas Computacionales / Ciencias de la Computación**  
`Universidad [Nombre]` • `2014 – 2019`  
*Tesis: "Modelado predictivo de resultados en fútbol mexicano usando ensemble learning"*

---

## 📜 **Licenses & Certifications** (añade cada una)

| Nombre | Emisor | Fecha | Credential ID / URL |
|--------|--------|-------|---------------------|
| Google Data Analytics Professional Certificate | Google / Coursera | Oct 2026 | `1OUHZZB3S0SB` • `coursera.org/verify/professional-cert/1OUHZZB3S0SB` |
| Google Cybersecurity Professional Certificate | Google / Coursera | Oct 2026 | `M67QSQIEKPUW` • `coursera.org/verify/professional-cert/M67QSQIEKPUW` |
| Google AI Essentials | Google / Coursera | Nov 2026 | `ZIKPY29ITK81` • `coursera.org/verify/specialization/ZIKPY29ITK81` |

> **Tip:** En LinkedIn, usa "Add license" → pega el nombre exacto, emisor "Google", y la URL de verificación. LinkedIn la validará automáticamente.

---

## 🛠️ **Skills (Top 30 para ATS)**

**Hard Skills (prioritarios):**
`Python` `XGBoost` `LightGBM` `scikit-learn` `pandas` `NumPy` `Optuna` `MLOps` `MLflow` `Evidently` `pandera` `Docker` `GitHub Actions` `SQL` `PostgreSQL` `REST APIs` `Feature Engineering` `Ensemble Learning` `Walk-Forward Validation` `Platt Calibration` `Time Series Forecasting` `Kelly Criterion` `Sports Analytics` `Football Data` `Poisson Modeling` `Elo Ratings` `SHAP` `structlog` `Typer` `Pydantic`

**Soft Skills:**
`Problem Solving` `Autonomous Work` `Technical Communication` `Domain Knowledge (Football)` `Continuous Learning`

---

## 🌍 **Languages**

`Spanish` — Native  
`English` — Professional Working Proficiency (C1)

---

## 📌 **Featured (pinea en tu perfil)**

1. **🐙 GitHub Repo:** `https://github.com/scangdl/liga-mx-data-pipeline` — "Liga MX Pipeline: Autonomous ML pipeline with 5 cron jobs, ensemble models, paper trading"
2. **📄 CV Web:** `https://scangdl.github.io/cv_armando_sanchez.html` — "Interactive CV with metrics, projects, stack"
3. **📊 Portfolio:** `https://scangdl.github.io/portfolio_index.html` — "Projects, methodology, skills grid"
4. **📜 Certificado Google Data Analytics:** `https://coursera.org/verify/professional-cert/1OUHZZB3S0SB`

---

## 💡 **Keywords para SEO LinkedIn** (incluye en About, Headline, Skills)

`Sports Data Scientist` `Football Analytics` `ML Engineer` `MLOps` `XGBoost` `LightGBM` `Python` `Kelly Criterion` `Paper Trading` `Model Monitoring` `Decay Detection` `Walk-Forward Validation` `Feature Engineering` `Ensemble Learning` `Time Series` `Poisson Distribution` `Elo Ratings` `Google Career Certificates` `Coursera` `Data Analytics` `Cybersecurity` `AI Essentials`