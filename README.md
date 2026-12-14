# Liga MX Data Pipeline

Plataforma de análisis deportivo, aprendizaje automático y **paper trading** para la Liga MX. Integra datos históricos, próximos partidos y cuotas; genera características; entrena modelos; sella predicciones y evalúa su comportamiento fuera de muestra.

> **Estado del proyecto: investigación / beta.** El pipeline está construido, pero las métricas recientes no demuestran una ventaja predictiva consistente. No debe utilizarse como sistema de apuestas con dinero real ni como promesa de rentabilidad.

## Qué problema resuelve

El objetivo no es solamente predecir resultados. El proyecto busca medir, de forma reproducible y auditable, si una estrategia resiste datos que el modelo no vio durante el entrenamiento:

- Consolidar fuentes públicas sin duplicar partidos.
- Construir variables usando solamente información disponible antes de cada encuentro.
- Predecir BTTS, Over 2.5 y 1X2.
- Registrar predicciones antes de los partidos y proteger su integridad con SHA-256.
- Simular apuestas sin dinero real y liquidarlas con marcadores posteriores.
- Detectar degradación, deriva y cambios de calibración antes de confiar en el modelo.

## Arquitectura

```text
football-data / ESPN / Odds API / fuentes históricas
                         │
                         ▼
              Dataset maestro versionado
                         │
                         ▼
          StateBuilder + ingeniería de características
                         │
             ┌───────────┼───────────┐
             ▼           ▼           ▼
           BTTS        Over 2.5       1X2
             │           │            │
             └───────────┼────────────┘
                         ▼
          Predicciones + manifiestos SHA-256
                         │
             ┌───────────┼────────────┐
             ▼           ▼            ▼
        Paper trading   Backtests    Decay detector
             │           │            │
             └───────────┴────────────┘
                         ▼
             Métricas, alertas y auditoría
```

La inferencia de producción y los monitores deben reutilizar el mismo `StateBuilder` y los mismos métodos `predict_proba()` de los modelos. Duplicar la lógica de características o del ensemble puede producir métricas que no representan al modelo real.

## Datos y características

Fuentes principales:

- **football-data.co.uk**: resultados históricos y cuotas.
- **ESPN**: calendario y próximos fixtures.
- **Odds API**: snapshots de cuotas.
- Datos históricos complementarios desde 2012.
- Conectores opcionales para API-Football y Sportmonks.

El `StateBuilder` construye, entre otras, las siguientes variables:

- Elo, diferencia Elo y ventaja de local.
- Forma reciente, goles a favor/en contra y EWMA.
- Descanso y congestión de calendario.
- Posición, puntos por partido y fuerza del calendario.
- Head-to-head.
- Lambdas de Poisson.
- Probabilidades implícitas de las cuotas.
- Características xG estacionales para 2023–2025, disponibles pero no habilitadas como variables principales por su cobertura limitada.

Los datos maestros se versionan por fecha en `data/liga_mx_master_vYYYY-MM-DD.parquet`. El archivo `data/master_versions.json` conserva filas, columnas, rango temporal y número de partidos jugados.

## Modelos

### BTTS — ambos equipos anotan

`BTTSModel` utiliza un ensemble compuesto por:

- XGBoost.
- Regresión logística.
- LightGBM.
- Modelo Benter Poisson con ajuste Dixon-Coles.

Incluye ponderación del ensemble, calibración Platt condicional y una ventana configurable de temporadas recientes. Los pesos activos deben leerse del bundle guardado, no de valores históricos documentados.

### Over 2.5 goles

`Over25Model` utiliza XGBoost e incluye imputación, escalado, lista de variables y métricas dentro del artefacto guardado.

### 1X2

`OneXTwoModel` utiliza XGBoost multicategoría para local, empate y visitante. El bundle conserva el mapa de clases y los componentes necesarios para reproducir la inferencia.

## Validación y paper trading

El protocolo incluye:

- Particiones temporales para reducir fuga de información.
- Evaluación walk-forward.
- Blind tests con reentrenamiento por corte.
- Sellado de predicciones antes de evaluar resultados.
- Archivo inmutable en `predictions/sealed/` con CSV y manifiesto.
- Backtests mensuales y detección de degradación.
- Seguimiento de CLV cuando existen cuotas de cierre válidas.

Reglas configuradas actualmente para temporada regular:

- Bankroll inicial simulado: 1,000.
- Kelly fraccional: 25%.
- Edge mínimo: 4%.
- Stake máximo: 5% del bankroll.
- Máximo de posiciones abiertas: 10.

La Liguilla utiliza scripts, archivos y bankroll separados. Los modelos no están entrenados específicamente con datos de playoffs.

## Instalación

Requisitos: Python 3.10 o superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

Completa solamente las credenciales de las fuentes y notificaciones que vayas a utilizar. Nunca publiques `.env`.

En WSL o entornos CPU, el entorno probado utiliza XGBoost 2.0.3:

```bash
pip install xgboost==2.0.3 --only-binary :all:
```

LightGBM puede requerir la biblioteca del sistema `libgomp1` en Linux.

## Uso con la CLI mantenida

Todas las operaciones principales pueden ejecutarse usando el paquete instalado:

```bash
# Descargar fuentes, reconstruir maestro y regenerar características
python -m liga_mx.cli.commands update

# Entrenar los tres modelos
python -m liga_mx.cli.commands train --model all

# Generar y sellar predicciones
python -m liga_mx.cli.commands predict --market btts
python -m liga_mx.cli.commands predict --market over25
python -m liga_mx.cli.commands predict --market 1x2

# Colocar y liquidar paper trades
python -m liga_mx.cli.commands trade place_all
python -m liga_mx.cli.commands trade settle_all

# Monitorización
python -m liga_mx.cli.commands decay
python -m liga_mx.cli.commands backtest
```

También se instalan comandos de consola equivalentes: `liga_mx_update`, `liga_mx_train`, `liga_mx_predict`, `liga_mx_trade`, `liga_mx_decay` y `liga_mx_backtest`.

### Blind tests y evaluación histórica

```bash
python blind_test.py
python scripts/backtest_historico.py --help
python scripts/walkforward_backtest.py
```

### Liguilla

```bash
python predict_liguilla.py
python paper_trade_liguilla.py place
python paper_trade_liguilla.py settle
python paper_trade_liguilla.py status
```

Los scripts históricos de la raíz se conservan por compatibilidad. Para operación y mantenimiento se prioriza `src/liga_mx/` y su CLI.

## Estructura del repositorio

```text
liga-mx-data-pipeline/
├── config.yaml                 # Configuración central
├── pyproject.toml              # Paquete, dependencias y calidad
├── src/liga_mx/
│   ├── cli/                    # CLI Typer
│   ├── config.py               # Carga de configuración y rutas
│   ├── data/                   # Fuentes, maestro y normalización
│   ├── features/               # StateBuilder
│   ├── models/                 # BTTS, Benter, Over25 y 1X2
│   ├── trading/                # Paper trading y cuotas
│   ├── monitoring/             # Backtests y degradación
│   ├── notifications/          # Alertas externas
│   ├── prediction.py           # Inferencia de fixtures
│   └── sealing.py              # Sellado y verificación SHA-256
├── data/                       # Maestro, features, cuotas y modelos
├── predictions/                # Predicciones, trades y reportes
├── scripts/                    # Backtests y wrappers operativos
└── tests/                      # Pruebas automatizadas
```

## Estado actual

Instantánea de los artefactos al **2026-12-10**:

- Maestro: **4,865 partidos**, 45 columnas, con registros desde 2012 hasta 2026.
- Tabla de características: **90 columnas**.
- Bundles actuales: **35 variables de entrada** por modelo.
- BTTS: `v3_improved`.
- Over 2.5: `v1`.
- 1X2: `v1`.
- Paper trading 1X2: 7 apuestas liquidadas en el CSV actual.
- Paper trading Over 2.5: todavía sin apuestas liquidadas en el CSV actual.

### Lectura honesta de las métricas

- BTTS bundle: AUC de holdout aproximado de **0.475**.
- Último backtest mensual BTTS: AUC aproximado de **0.357** y Brier de **0.282**.
- Over 2.5 bundle: AUC aproximado de **0.544**.
- 1X2 bundle: accuracy aproximado de **0.503**.

Las ventanas y tareas son distintas, por lo que estas métricas no son directamente comparables. En conjunto, muestran que todavía no existe evidencia suficiente de una ventaja estable. La muestra de apuestas liquidadas tampoco permite afirmar rentabilidad.

La salud actual debe consultarse en los artefactos, no en este documento:

- `predictions/monthly_backtest_history.csv`
- `predictions/decay_snapshots.csv`
- `data/models/*.pkl`
- `predictions/sealed/`

## Calidad y pruebas

```bash
pytest
ruff check src tests
```

El proyecto incluye pruebas para configuración, construcción del maestro, características, entrenamiento, inferencia, sellado, paper trading, fuentes y monitores. Una ejecución correcta del proceso operativo debe comprobar también que los artefactos esperados existen, son recientes y tienen manifiestos válidos.

## Automatización

La operación puede dividirse en cinco flujos:

1. Actualización de datos y predicciones.
2. Colocación de paper trades.
3. Liquidación con resultados.
4. Detección de degradación.
5. Backtest mensual.

n8n u otro orquestador puede coordinar estos flujos, credenciales, reintentos y alertas. La ingesta, las características, los modelos y el trading deben permanecer en el paquete Python: no conviene reimplementarlos como nodos independientes.

## Próximos pasos recomendados

- Mantener el sistema en paper trading hasta obtener evidencia fuera de muestra consistente.
- Estabilizar frescura de datos y horarios de liquidación.
- Incorporar un registro central de ejecuciones y artefactos.
- Añadir promoción champion/challenger con bloqueo automático si el modelo empeora.
- Mejorar cobertura de xG y cuotas de cierre.
- Construir un dashboard para fixtures, predicciones, CLV, bankroll y salud del modelo.

## Licencia y autor

MIT.

Autor: **Armando Sánchez Cendejas** — Zapopan, Jalisco.

Datos públicos deportivos; sin datos personales de terceros.
