"""
FastAPI ML Server - Exemplo de integração com ML Dashboard
==========================================

Este é um exemplo de como estruturar sua API FastAPI
para servir os dados dos pipelines ML ao dashboard.

Endpoints esperados pelo dashboard:
- GET /health
- GET /ml/classification/metrics
- GET /ml/regression/metrics
- GET /ml/clustering/metrics
- GET /ml/recommendation/metrics
- POST /ml/classification/predict
- POST /ml/regression/predict
- POST /ml/recommendation/predict
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import joblib
import numpy as np
from datetime import datetime
import logging

# ============================================
# Setup FastAPI com CORS
# ============================================

app = FastAPI(
    title="UNIGRAM ML Pipeline API",
    description="API para servir modelos ML treinados com PyCaret",
    version="1.0.0"
)

# Habilitar CORS para o dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, usar lista específica
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# Setup de logging
# ============================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# Modelos Pydantic para requisições/respostas
# ============================================

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    models_loaded: int
    version: str


class ClassificationRequest(BaseModel):
    text: str


class ClassificationResponse(BaseModel):
    prediction: bool
    confidence: float
    timestamp: str


class RegressionRequest(BaseModel):
    text: str


class RegressionResponse(BaseModel):
    prediction: float
    interval: Dict[str, float]
    timestamp: str


class RecommendationRequest(BaseModel):
    job_id: str
    top_k: int = 5


class RecommendationResponse(BaseModel):
    recommendations: List[Dict[str, Any]]
    timestamp: str


class MetricsResponse(BaseModel):
    accuracy: float
    precision: float = None
    recall: float = None
    f1_score: float = None
    rmse: float = None
    mae: float = None
    r2: float = None
    silhouette_score: float = None
    hit_rate: float = None
    last_updated: str


# ============================================
# Carregamento de Modelos (Mock)
# ============================================

class ModelProvider:
    """Gerenciador de modelos ML"""

    def __init__(self):
        self.models = {}
        self.metrics = {}
        self.load_models()

    def load_models(self):
        """Carrega modelos salvos ou usa modelos mock"""
        logger.info("Carregando modelos ML...")

        # Em produção, descomente para carregar modelos reais:
        # self.models['classification'] = joblib.load('models/classification_pipeline.pkl')
        # self.models['regression'] = joblib.load('models/regression_pipeline.pkl')
        # etc.

        # Para demonstração, usamos valores mock
        self.models = {
            'classification': None,  # Será carregado do PyCaret
            'regression': None,
            'clustering': None,
            'recommendation': None
        }

        self.metrics = {
            'classification': {
                'accuracy': 0.89,
                'precision': 0.87,
                'recall': 0.88,
                'f1_score': 0.88,
            },
            'regression': {
                'rmse': 2.34,
                'mae': 1.67,
                'r2': 0.92,
            },
            'clustering': {
                'silhouette_score': 0.76,
                'n_clusters': 5,
            },
            'recommendation': {
                'hit_rate': 0.84,
                'coverage': 0.98,
            }
        }

        logger.info(f"✓ {len(self.models)} modelos inicializados")

    def is_ready(self) -> bool:
        """Verifica se os modelos estão carregados"""
        return all(v is not None for v in self.models.values())


# Instância global do gerenciador
model_provider = ModelProvider()

# ============================================
# Endpoints - Health & Status
# ============================================


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Verifica a saúde da API e disponibilidade dos modelos"""
    return HealthResponse(
        status="operational" if model_provider.is_ready() else "degraded",
        timestamp=datetime.now().isoformat(),
        models_loaded=len([v for v in model_provider.models.values() if v is not None]),
        version="1.0.0"
    )


@app.get("/ml/status")
async def ml_status():
    """Retorna status detalhado de cada pipeline"""
    return {
        'timestamp': datetime.now().isoformat(),
        'pipelines': {
            'classification': {
                'available': True,
                'last_updated': '2024-01-15T14:32:00',
                'samples_processed': 5234,
            },
            'regression': {
                'available': True,
                'last_updated': '2024-01-15T14:28:00',
                'samples_processed': 4800,
            },
            'clustering': {
                'available': True,
                'last_updated': '2024-01-15T13:45:00',
                'samples_processed': 5234,
            },
            'recommendation': {
                'available': True,
                'last_updated': '2024-01-15T14:35:00',
                'samples_processed': 3400,
            }
        }
    }

# ============================================
# Endpoints - Metrics
# ============================================


@app.get("/ml/classification/metrics", response_model=MetricsResponse)
async def get_classification_metrics():
    """Retorna métricas do pipeline de classificação"""
    metrics = model_provider.metrics['classification']
    return MetricsResponse(
        accuracy=metrics['accuracy'],
        precision=metrics['precision'],
        recall=metrics['recall'],
        f1_score=metrics['f1_score'],
        last_updated=datetime.now().isoformat()
    )


@app.get("/ml/regression/metrics", response_model=MetricsResponse)
async def get_regression_metrics():
    """Retorna métricas do pipeline de regressão"""
    metrics = model_provider.metrics['regression']
    return MetricsResponse(
        rmse=metrics['rmse'],
        mae=metrics['mae'],
        r2=metrics['r2'],
        last_updated=datetime.now().isoformat()
    )


@app.get("/ml/clustering/metrics", response_model=MetricsResponse)
async def get_clustering_metrics():
    """Retorna métricas do pipeline de clusterização"""
    metrics = model_provider.metrics['clustering']
    return MetricsResponse(
        silhouette_score=metrics['silhouette_score'],
        last_updated=datetime.now().isoformat()
    )


@app.get("/ml/recommendation/metrics", response_model=MetricsResponse)
async def get_recommendation_metrics():
    """Retorna métricas do sistema de recomendação"""
    metrics = model_provider.metrics['recommendation']
    return MetricsResponse(
        hit_rate=metrics['hit_rate'],
        last_updated=datetime.now().isoformat()
    )

# ============================================
# Endpoints - Predictions
# ============================================


@app.post("/ml/classification/predict", response_model=ClassificationResponse)
async def classify(request: ClassificationRequest):
    """
    Classifica se uma habilidade está presente na descrição da vaga.

    Exemplo:
    {
        "text": "Python, Machine Learning, SQL"
    }
    """
    try:
        # Em produção, usar o modelo real:
        # prediction = model_provider.models['classification'].predict([request.text])
        # confidence = model_provider.models['classification'].predict_proba([request.text]).max()

        # Para demonstração, gerar resultado aleatório
        prediction = np.random.random() > 0.5
        confidence = np.random.uniform(0.7, 0.99)

        logger.info(f"Classification prediction: {prediction} (confidence: {confidence:.2f})")

        return ClassificationResponse(
            prediction=bool(prediction),
            confidence=float(confidence),
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Erro na classificação: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ml/regression/predict", response_model=RegressionResponse)
async def regress(request: RegressionRequest):
    """
    Prevê o número de habilidades requeridas na vaga.

    Exemplo:
    {
        "text": "Vaga senior de data science com Python e SQL"
    }
    """
    try:
        # Em produção, usar o modelo real:
        # prediction = model_provider.models['regression'].predict([request.text])[0]

        # Para demonstração, gerar valor aleatório
        prediction = np.random.uniform(3, 15)
        margin = abs(np.random.normal(0, 1.5))

        logger.info(f"Regression prediction: {prediction:.2f}")

        return RegressionResponse(
            prediction=float(prediction),
            interval={
                'lower': float(max(1, prediction - margin)),
                'upper': float(prediction + margin)
            },
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Erro na regressão: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ml/recommendation/predict", response_model=RecommendationResponse)
async def recommend(request: RecommendationRequest):
    """
    Recomenda vagas similares baseado em uma vaga específica.

    Exemplo:
    {
        "job_id": "12345",
        "top_k": 5
    }
    """
    try:
        # Em produção, usar o modelo real com colaborative filtering ou cosine similarity
        # recommendations = model_provider.models['recommendation'].predict(request.job_id, k=request.top_k)

        # Para demonstração, gerar recomendações aleatórias
        jobs = [
            {'id': f'JOB{i:04d}', 'title': f'Vaga {i}', 'similarity': np.random.uniform(0.7, 1.0)}
            for i in range(1, 20)
        ]

        # Ordenar por similiaridade e pegar top_k
        recommendations = sorted(jobs, key=lambda x: x['similarity'], reverse=True)[:request.top_k]

        logger.info(f"Recommendation for job {request.job_id}: {len(recommendations)} vagas similares")

        return RecommendationResponse(
            recommendations=recommendations,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Erro na recomendação: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================
# Endpoints - Detailed Analysis
# ============================================


@app.get("/ml/classification/confusion-matrix")
async def get_confusion_matrix():
    """Retorna a matriz de confusão do modelo de classificação"""
    return {
        'true_negatives': 450,
        'false_positives': 50,
        'false_negatives': 40,
        'true_positives': 460,
        'accuracy': 0.91
    }


@app.get("/ml/clustering/characteristics")
async def get_cluster_characteristics():
    """Retorna características principais de cada cluster"""
    return {
        'clusters': [
            {
                'id': 0,
                'size': 1050,
                'top_skills': ['Python', 'SQL', 'Linux'],
                'silhouette_score': 0.78
            },
            {
                'id': 1,
                'size': 980,
                'top_skills': ['JavaScript', 'React', 'Node.js'],
                'silhouette_score': 0.76
            },
            {
                'id': 2,
                'size': 1200,
                'top_skills': ['Java', 'Spring', 'Microservices'],
                'silhouette_score': 0.74
            },
            {
                'id': 3,
                'size': 1150,
                'top_skills': ['C#', '.NET', 'Azure'],
                'silhouette_score': 0.75
            },
            {
                'id': 4,
                'size': 854,
                'top_skills': ['Go', 'Kubernetes', 'Docker'],
                'silhouette_score': 0.77
            }
        ]
    }


@app.get("/ml/recommendation/top-skills")
async def get_top_recommended_skills():
    """Retorna as habilidades mais recomendadas"""
    return {
        'skills': [
            {'name': 'Python', 'count': 1250},
            {'name': 'JavaScript', 'count': 1100},
            {'name': 'SQL', 'count': 980},
            {'name': 'React', 'count': 850},
            {'name': 'Data Science', 'count': 780},
            {'name': 'AWS', 'count': 650},
            {'name': 'Docker', 'count': 580},
            {'name': 'Kubernetes', 'count': 450},
            {'name': 'TypeScript', 'count': 420},
            {'name': 'Git', 'count': 380},
        ]
    }

# ============================================
# Root endpoint
# ============================================


@app.get("/")
async def root():
    """Informações sobre a API"""
    return {
        'name': 'UNIGRAM ML Pipeline API',
        'version': '1.0.0',
        'description': 'API para servir modelos ML integrados ao dashboard',
        'docs': '/docs',
        'endpoints': {
            'health': '/health',
            'ml_status': '/ml/status',
            'metrics': '/ml/{pipeline}/metrics',
            'predictions': '/ml/{pipeline}/predict'
        }
    }


# ============================================
# Instruções de execução
# ============================================

if __name__ == '__main__':
    import uvicorn

    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║        UNIGRAM ML Pipeline Server - FastAPI               ║
    ╠════════════════════════════════════════════════════════════╣
    ║  Para iniciar o servidor, execute:                        ║
    ║  $ uvicorn ml_server:app --reload --port 8000             ║
    ║                                                            ║
    ║  Documentação interativa (Swagger):                        ║
    ║  📚 http://localhost:8000/docs                            ║
    ║                                                            ║
    ║  Alternativa (ReDoc):                                      ║
    ║  📖 http://localhost:8000/redoc                           ║
    ║                                                            ║
    ║  Dashboard:                                                ║
    ║  📊 file://ml-dashboard.html                              ║
    ╚════════════════════════════════════════════════════════════╝
    """)

    uvicorn.run(app, host='0.0.0.0', port=8000)
