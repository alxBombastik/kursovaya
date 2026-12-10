# Анализ тональности exit-интервью для выявления причин увольнений

Курсовая работа по дисциплине «Проектирование интеллектуальных систем» (тема №86).

## О проекте

Проект представляет собой ML-систему для автоматической классификации текстов exit-интервью (заключительных собеседований при увольнении) по пяти причинам увольнения:

1. `зарплата` — недовольство оплатой труда.
2. `коллектив` — конфликты, атмосфера в команде.
3. `руководство` — стиль управления, отсутствие поддержки.
4. `развитие` — отсутствие карьерного роста и обучения.
5. `условия_труда` — переработки, график, удаленка.

**Вход:** текст интервью на русском языке.
**Выход:** метка класса + вероятность.

**Основная метрика:** F1-macro (целевое значение ≥ 0.75).

## Стек технологий

- **Язык:** Python 3.10+
- **Данные и EDA:** `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Baseline:** `scikit-learn` (TF-IDF + LogisticRegression)
- **Основная модель:** `torch`, `transformers` (fine-tuning `cointegrated/rubert-tiny2`), `datasets`
- **Оценка:** `sklearn.metrics` (F1-macro, confusion matrix)
- **Доп. этапы (развертывание):** `fastapi`, `uvicorn`, `streamlit`, `joblib`, `Docker`
- **Генерация синтетики:** LLM (LM Bionic / Ollama)

## Структура проекта

```text
exit-interview-sentiment/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/              # сырые синтетические данные (CSV)
│   └── processed/        # train/val/test после сплита
├── notebooks/
│   └── 01_eda.ipynb      # разведочный анализ данных
├── src/
│   ├── generate_data.py  # генерация синтетики через LLM
│   ├── baseline.py       # TF-IDF + LogisticRegression
│   ├── train.py          # fine-tuning RuBERT
│   └── evaluate.py       # финальная оценка и confusion matrix
├── models/               # чекпоинты моделей (не коммитятся)
├── reports/              # метрики, графики
├── api/                  # FastAPI (эндпоинты /predict, /health)
├── app/                  # Streamlit UI
├── docker/               # Dockerfile, docker-compose.yml
├── logs/                 # логирование
└── docs/                 # документация по этапам