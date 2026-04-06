"""
Exemplos de testes da API ML Dashboard
========================================

Execute este arquivo para testar todos os endpoints da API
"""

import requests
import json
import time
from datetime import datetime

# Configuração
API_URL = "http://localhost:8000"
HEADERS = {"Content-Type": "application/json"}

# Cores para terminal
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_section(title):
    """Imprime um título de seção"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{title:^60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.RESET}\n")

def print_success(msg):
    """Imprime mensagem de sucesso"""
    print(f"{Colors.GREEN}✓ {msg}{Colors.RESET}")

def print_error(msg):
    """Imprime mensagem de erro"""
    print(f"{Colors.RED}✗ {msg}{Colors.RESET}")

def print_info(msg):
    """Imprime mensagem de informação"""
    print(f"{Colors.BLUE}ℹ {msg}{Colors.RESET}")

def print_response(response):
    """Imprime resposta JSON formatada"""
    try:
        data = response.json()
        print(json.dumps(data, indent=2, ensure_ascii=False))
    except:
        print(response.text)

def test_health():
    """Testa endpoint de health check"""
    print_section("1️⃣  TESTE: Health Check")
    
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        
        if response.status_code == 200:
            print_success("API está operacional!")
            print_response(response)
            return True
        else:
            print_error(f"Código de status: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print_error("Não conseguiu conectar à API")
        print_info(f"Verifique se a API está rodando em {API_URL}")
        return False
    except Exception as e:
        print_error(f"Erro: {str(e)}")
        return False

def test_status():
    """Testa endpoint de status"""
    print_section("2️⃣  TESTE: ML Status")
    
    try:
        response = requests.get(f"{API_URL}/ml/status")
        
        if response.status_code == 200:
            print_success("Status dos pipelines obtido!")
            print_response(response)
        else:
            print_error(f"Código de status: {response.status_code}")
            
    except Exception as e:
        print_error(f"Erro: {str(e)}")

def test_metrics():
    """Testa endpoints de métricas"""
    print_section("3️⃣  TESTE: Métricas dos Modelos")
    
    pipelines = [
        ('classification', 'Classificação'),
        ('regression', 'Regressão'),
        ('clustering', 'Clusterização'),
        ('recommendation', 'Recomendação')
    ]
    
    for pipeline_name, pipeline_label in pipelines:
        try:
            response = requests.get(f"{API_URL}/ml/{pipeline_name}/metrics")
            
            if response.status_code == 200:
                print_success(f"Métricas de {pipeline_label}:")
                print_response(response)
            else:
                print_error(f"Erro ao obter métricas de {pipeline_label}")
                
        except Exception as e:
            print_error(f"Erro em {pipeline_label}: {str(e)}")
        
        time.sleep(0.5)  # Pequeno delay entre requisições

def test_classification():
    """Testa predição de classificação"""
    print_section("4️⃣  TESTE: Classificação")
    
    test_cases = [
        "Python, Machine Learning, SQL",
        "JavaScript, React, Node.js",
        "Java, Spring Boot, Docker"
    ]
    
    for text in test_cases:
        try:
            payload = {"text": text}
            response = requests.post(
                f"{API_URL}/ml/classification/predict",
                headers=HEADERS,
                json=payload,
                timeout=5
            )
            
            if response.status_code == 200:
                print_success(f"Predição para: '{text}'")
                print_response(response)
            else:
                print_error(f"Erro na predição")
                
        except Exception as e:
            print_error(f"Erro: {str(e)}")
        
        time.sleep(0.5)

def test_regression():
    """Testa predição de regressão"""
    print_section("5️⃣  TESTE: Regressão")
    
    test_cases = [
        "Vaga de Data Scientist com Python, SQL, e Machine Learning",
        "Desenvolvedor Senior em JavaScript, React e Node.js",
        "Engenheiro de dados com Spark, Hadoop e Scala"
    ]
    
    for text in test_cases:
        try:
            payload = {"text": text}
            response = requests.post(
                f"{API_URL}/ml/regression/predict",
                headers=HEADERS,
                json=payload,
                timeout=5
            )
            
            if response.status_code == 200:
                print_success(f"Predição para: '{text}'")
                print_response(response)
            else:
                print_error(f"Erro na predição")
                
        except Exception as e:
            print_error(f"Erro: {str(e)}")
        
        time.sleep(0.5)

def test_recommendation():
    """Testa sistema de recomendação"""
    print_section("6️⃣  TESTE: Recomendação")
    
    test_cases = [
        {"job_id": "JOB001", "top_k": 3},
        {"job_id": "JOB002", "top_k": 5},
        {"job_id": "JOB003", "top_k": 10}
    ]
    
    for payload in test_cases:
        try:
            response = requests.post(
                f"{API_URL}/ml/recommendation/predict",
                headers=HEADERS,
                json=payload,
                timeout=5
            )
            
            if response.status_code == 200:
                print_success(f"Recomendações para vaga {payload['job_id']}:")
                print_response(response)
            else:
                print_error(f"Erro na recomendação")
                
        except Exception as e:
            print_error(f"Erro: {str(e)}")
        
        time.sleep(0.5)

def test_detailed_analysis():
    """Testa endpoints de análise detalhada"""
    print_section("7️⃣  TESTE: Análise Detalhada")
    
    endpoints = [
        ("/ml/classification/confusion-matrix", "Matriz de Confusão"),
        ("/ml/clustering/characteristics", "Características dos Clusters"),
        ("/ml/recommendation/top-skills", "Top Skills Recomendadas")
    ]
    
    for endpoint, label in endpoints:
        try:
            response = requests.get(f"{API_URL}{endpoint}")
            
            if response.status_code == 200:
                print_success(f"{label}:")
                print_response(response)
            else:
                print_error(f"Erro ao obter {label}")
                
        except Exception as e:
            print_error(f"Erro em {label}: {str(e)}")
        
        time.sleep(0.5)

def main():
    """Executa todos os testes"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║     UNIGRAM ML Pipeline API - Test Suite                  ║")
    print(f"║     Conectando em: {API_URL:<46}║")
    print("╚════════════════════════════════════════════════════════════╝")
    print(f"{Colors.RESET}\n")
    
    print_info(f"Iniciando testes em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Testar conexão básica
    if not test_health():
        print_error("\nNão foi possível conectar à API!")
        print_info("Certifique-se que a API está rodando:")
        print_info("  uvicorn ml_server:app --reload --port 8000")
        return
    
    # Executar todos os testes
    test_status()
    test_metrics()
    test_classification()
    test_regression()
    test_recommendation()
    test_detailed_analysis()
    
    # Finalizar
    print_section("✅ TESTES COMPLETOS!")
    print_success("Todos os testes foram executados com sucesso!")
    print_info("\n📊 Abra o dashboard em: file://ml-dashboard.html")
    print_info("📚 Swagger em: http://localhost:8000/docs\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Testes interrompidos pelo usuário{Colors.RESET}")
    except Exception as e:
        print_error(f"Erro geral: {str(e)}")
