# UNIGRAM ML Dashboard

Dashboard em padrão Power BI da UNIgram para consumir uma API de Machine Learning com dados do LinkedIn (Kaggle).

## Arquivos Principais
- `ml-dashboard.html`: interface do dashboard
- `ml-dashboard.js`: lógica de integração com a API e gráficos
- `ml_server.py`: API FastAPI de exemplo
- `requirements.txt`: dependências Python
- `test_api.py`: script de teste dos endpoints
- `power bi.html`: referência visual

## Como Conectar a API
1. Instale as dependências: `pip install -r requirements.txt`
2. Inicie a API: `uvicorn ml_server:app --reload --port 8000`
3. Abra `ml-dashboard.html` no navegador
4. No dashboard, confirme o status “API Conectada”
5. Se necessário, ajuste o campo `URL da API`

## Endpoints Esperados
- `GET /health`
- `GET /ml/classification/metrics`
- `GET /ml/regression/metrics`
- `GET /ml/clustering/metrics`
- `GET /ml/recommendation/metrics`
- `POST /ml/classification/predict`
- `POST /ml/regression/predict`
- `POST /ml/recommendation/predict`

## Dicas Rápidas
- Abra `http://localhost:8000/docs` para testar endpoints no Swagger.
- O dashboard funciona em modo demo quando a API não estiver disponível.
- Ajuste o dataset e as métricas reais em `ml_server.py`.

## Estrutura de Dados (Exemplos)
Classificação:
```json
{ "prediction": true, "confidence": 0.92 }
```
Regressão:
```json
{ "prediction": 7.3 }
```
Recomendação:
```json
{ "recommendations": [ { "id": "JOB001", "similarity": 0.95 } ] }
```
