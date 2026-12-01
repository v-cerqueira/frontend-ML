# UNIgram ML Dashboard

Protótipo de dashboard para visualizar métricas e consumir uma API de Machine Learning com Python e FastAPI.

**Área:** dados, APIs e integração de interfaces.

## Estado da demonstração

A API atual usa métricas de exemplo e respostas simuladas. O carregamento de modelos treinados está comentado em `ml_server.py`; os números exibidos não representam avaliação de modelos reais. Sem modelos carregados, o endpoint de saúde informa `degraded`.

## Tecnologias e arquivos

| Arquivo | Responsabilidade |
| --- | --- |
| `ml-dashboard.html` | Interface do dashboard |
| `ml-dashboard.js` | Integração com API e gráficos |
| `ml_server.py` | API FastAPI e respostas de demonstração |
| `requirements.txt` | Dependências Python |
| `test_api.py` | Script de verificação da API |
| `power bi.html` | Referência visual |

## Execução local

Crie e ative um ambiente virtual Python. Na raiz do projeto:

```bash
pip install -r requirements.txt
uvicorn ml_server:app --reload --port 8000
```

Abra `ml-dashboard.html` no navegador e configure a URL da API como `http://localhost:8000`. A documentação interativa fica em `http://localhost:8000/docs`.

## Endpoints

- `GET /health` e `GET /ml/status`
- `GET /ml/{classification,regression,clustering,recommendation}/metrics`
- `POST /ml/{classification,regression,recommendation}/predict`

## Próximas melhorias

- Carregar pipelines treinados e documentar a origem e o tratamento do dataset.
- Validar o contrato das métricas: o modelo de resposta exige `accuracy`, mas os retornos de regressão, clusterização e recomendação não fornecem esse campo.
- Registrar avaliação reproduzível e separar visualmente resultados simulados de resultados reais.

As instruções foram revisadas a partir dos arquivos; a aplicação não foi executada nesta revisão de documentação.

[Explorar outros projetos](https://github.com/v-cerqueira/vcerqueira/blob/main/PORTFOLIO.md)
