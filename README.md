# Credit Monitoring Pipeline

ML-мониторинг для датасета `credit-g`: CatBoost → Evidently → Fairlearn → Prometheus → Alertmanager.

Ссылка на презентацию с демонстрацией работы приложения: [Презентация](https://docs.google.com/presentation/d/1cuDWbpFNqYtH-20e_s8hd0hvWagQ-rGqQkEdHRm3FSM/edit?usp=sharing)

## Запуск в GitHub Codespaces

### Запуск приложения:

`poetry run python -m src.pipeline`

`prometheus --config.file=prometheus.yml --web.listen-address=0.0.0.0:9090`

`alertmanager --config.file=alertmanager.yml --web.listen-address=0.0.0.0:9093`