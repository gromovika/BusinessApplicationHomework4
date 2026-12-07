# BusinessApplicationHomework4
ДЗ 4 по курсу Бизнес-применение ИИ, магистратура УРФУ

# Credit Model Monitoring

Пайплайн мониторинга модели кредитного скоринга на датасете `credit-g`:
CatBoost → имитация дрейфа → обнаружение дрейфа Evidently → оценка fairness → экспорт F1 в Prometheus → алерты.

## Стек

- **Модель:** CatBoost (бинарная классификация, нативная поддержка категориальных признаков)
- **Данные:** `sklearn.datasets.fetch_openml("credit-g")`
- **Дрейф:** Evidently (`DataDriftPreset`)
- **Fairness:** Fairlearn (`demographic_parity_difference`, `equalized_odds_difference`)
- **Метрики:** `prometheus_client`
- **Управление зависимостями:** Poetry
- **Линтеры/форматтеры:** Ruff, Mypy, Pre-commit
- **Тесты:** Pytest

## Требования

- Python 3.11–3.12 (CatBoost и Evidently не имеют стабильных колёс под 3.13)
- Poetry ≥ 1.8
- Git

## Установка

```bash
# 1. Клонировать репозиторий
git clone <repo-url>
cd credit-model-monitoring

# 2. Установить зависимости (включая dev-группу)
poetry install

# 3. Активировать виртуальное окружение Poetry
poetry shell

# 4. Настроить переменные окружения
cp .env.example .env
# при необходимости отредактируйте .env (например, PROMETHEUS_PORT)

# 5. Установить git-хуки pre-commit
poetry run pre-commit install
