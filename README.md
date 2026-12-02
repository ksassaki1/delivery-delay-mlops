# Delivery Delay MLOps

**Se a equipe consegue revisar 50 pedidos por dia, que percentual dos atrasos ela captura com o ranking do modelo?**

Projeto para estimar, na confirmação de cada pedido, a probabilidade de entrega após o prazo prometido. O fluxo roda em CPU com ferramentas gratuitas. Os dados sintéticos, os artefatos e o banco SQLite ficam na máquina local.

## Resultado do backtest simulado

Em junho de 2025, o **XGBoost capturou 862 de 1.997 atrasos (43,16%)** com 50 revisões por dia. Foram **67 atrasos a mais** que a regra de menor folga, com o mesmo orçamento de 1.500 revisões em 30 dias. O teste incluiu 8.134 pedidos.

| Método | Recall@50 na validação | Atrasos capturados no teste | Recall@50 no teste | Precisão@50 no teste |
| --- | ---: | ---: | ---: | ---: |
| Regra de menor folga | 32,24% | 795 | 39,81% | 53,00% |
| Regressão logística | 33,50% | 866 | 43,37% | 57,73% |
| XGBoost | **34,10%** | 862 | 43,16% | 57,47% |

O batch usa o XGBoost por ter capturado mais atrasos na validação. Em junho, a regressão logística capturou quatro atrasos a mais que o XGBoost. Os resultados medem a identificação de atrasos no cenário simulado.

## Como rodar

Use Python 3.12 e um OpenJDK 17. Configure `JAVA_HOME` para o diretório do JDK. [Instalação do PySpark](https://spark.apache.org/docs/latest/api/python/getting_started/install.html) · [OpenJDK 17 para Windows](https://learn.microsoft.com/en-us/java/openjdk/download-major-urls#openjdk-17-lts)

No Windows, execute os comandos em PowerShell e ajuste o caminho do JDK.

```powershell
$env:JAVA_HOME = 'C:\caminho\para\jdk-17'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\python.exe -m delivery_delay pipeline
.\.venv\Scripts\python.exe -m pytest -q
```

No Linux, configure `JAVA_HOME` antes de criar o ambiente virtual.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m delivery_delay pipeline
python -m pytest -q
```

O comando `pipeline` executa `generate`, `build-features`, `train` e `score`. Cada etapa também pode ser chamada isoladamente. O padrão gera 50 mil confirmações entre 1º de janeiro e 30 de junho de 2025, com semente 42, e exporta a fila de 30 de junho. Use `--work-dir outro-diretorio` antes do subcomando para gravar em outro local.

### Lista diária e MLflow

Gere a lista de uma data e inicie o MLflow com o Python do ambiente virtual. Se abriu uma nova sessão do PowerShell, configure `JAVA_HOME` novamente antes do batch.

```powershell
.\.venv\Scripts\python.exe -m delivery_delay score --date 2025-06-30
.\.venv\Scripts\python.exe -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///run/mlflow.db
```

No Linux, execute os mesmos comandos com `python` após ativar `.venv`.

Abra `http://127.0.0.1:5000` e selecione o experimento `delivery-delay`. Ele reúne os hiperparâmetros, os modelos com pré-processamento, as métricas e os gráficos SHAP. O SQLite guarda os metadados e `run/mlartifacts/` contém os arquivos das execuções. [MLflow com SQLite local](https://www.mlflow.org/docs/latest/ml/tracking/tutorials/local-database/)

| Arquivo em `run/` | Conteúdo |
| --- | --- |
| `orders.parquet` | Confirmações, prazos prometidos e entregas simuladas |
| `features.parquet` | Features na confirmação e rótulos para treino e avaliação |
| `backtest.json` | Métricas agregadas, datas dos cortes e modelo escolhido |
| `backtest_daily.csv` | Pedidos, revisões e atrasos capturados por dia, método e recorte |
| `model.json` | Modelo selecionado, identificador da execução e data de disponibilidade |
| `priorities_YYYY-MM-DD.csv` | Até 50 pedidos por risco decrescente, com probabilidade e principal contribuição SHAP |

O batch reúne as confirmações de um dia em `America/Sao_Paulo` e calcula o risco de cada pedido com base no instante da sua confirmação. Os horários no CSV estão em UTC. Em caso de empate, o pedido confirmado primeiro tem prioridade e o identificador resolve empates restantes. Para usar um novo Parquet, passe `--orders-file <caminho>` com os pedidos do dia e seu histórico. Use IDs únicos, timestamps em microssegundos com fuso UTC e `delivered_at` nulo para entregas pendentes. [Esquema do gerador](src/delivery_delay/data.py)

## Como o backtest funciona

1. O gerador introduz sazonalidade semanal, promoções, incidentes por transportadora e choques aleatórios no tempo de entrega. O rótulo indica se `delivered_at > promised_at` e fica disponível no instante da entrega.
2. [Spark SQL](src/delivery_delay/point_in_time.sql) calcula volume nas 24 horas anteriores e taxas de atraso por rota e transportadora nos 30 dias anteriores. As janelas contam eventos estritamente anteriores à confirmação. O cálculo usa uma taxa inicial fixa de 20% com peso de dez entregas para suavizar históricos pequenos. O PyArrow faz a leitura e a gravação do Parquet local e o PySpark executa a consulta.
3. O treino usa confirmações de 1º de janeiro a 20 de abril. A validação usa 1º a 21 de maio. A janela de dez dias antes de cada corte deixa os rótulos amadurecerem. Os pedidos dessas janelas continuam contribuindo ao histórico quando seus eventos se tornam observáveis.
4. A validação de maio escolhe entre regressão logística e XGBoost em CPU pelo `Recall@50`, com average precision como desempate. Os dois modelos são avaliados em junho com os parâmetros ajustados no treino. A regra de referência prioriza a menor diferença entre as horas prometidas desde a confirmação e as horas planejadas para a rota e modalidade.

O `Recall@50` é a soma dos atrasos encontrados nas listas diárias dividida pelo total de atrasos do mesmo período. A `Precisão@50` divide os atrasos encontrados pelo número de pedidos revisados. Se houver menos de 50 pedidos num dia, todos entram na lista.

Na amostra do teste, a folga no prazo foi a feature com maior contribuição SHAP média em magnitude para os dois modelos. No XGBoost, a taxa histórica da transportadora ficou em segundo lugar. Consulte `shap/importance.csv` e `shap/summary.png` nas execuções do MLflow. No CSV diário, `shap_log_odds` é a contribuição de maior magnitude para cada pedido. Valores positivos elevam o risco previsto e valores negativos o reduzem. [Escala dos valores SHAP](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

## Testes

O [workflow de CI](.github/workflows/ci.yml) roda os testes com Python 3.12 e Java 17 em Ubuntu. A suíte inclui uma execução ponta a ponta com 4.200 pedidos e verifica janelas temporais, cálculo de captura e geração do CSV. Runners padrão do GitHub Actions são gratuitos em repositórios públicos. [Cobrança e uso do GitHub Actions](https://docs.github.com/en/actions/concepts/billing-and-usage)
