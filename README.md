# Análise Preditiva de Churn

Projeto de Ciência de Dados para prever a probabilidade de cancelamento (churn) de clientes de uma empresa de telecomunicações, a partir de dados históricos de clientes.

## Contexto de Negócio

Reter um cliente existente custa significativamente menos do que adquirir um novo. Antecipar quais clientes têm maior probabilidade de cancelar permite que a empresa atue preventivamente (ofertas, contato proativo, ajuste de plano) antes da perda efetiva do cliente.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle/IBM) — 7.043 registros de clientes, com informações demográficas, serviços contratados e dados de cobrança.

## Metodologia

O projeto seguiu as seguintes etapas:

1. **Visão Geral dos Dados** — checagem de tipos, duplicados, valores ausentes e inconsistências de formatação.
2. **Verificação do Balanceamento da Target** — base desbalanceada (~73% não cancelaram, ~27% cancelaram).
3. **Análise Exploratória (EDA)** — investigação de padrões numéricos e categóricos em relação ao churn.
4. **Tratamento e Limpeza de Dados** — correção de tipos, encoding binário e one-hot encoding.
5. **Balanceamento de Classes** — tratado via `scale_pos_weight` no XGBoost, em vez de oversampling (SMOTE).
6. **Feature Engineering** — remoção de multicolinearidade e criação da feature `TotalServices`.
7. **Separação em Treino e Teste** — split estratificado (80/20).
8. **Modelagem** — Regressão Logística (baseline) e XGBoost.
9. **Avaliação do Modelo** — comparação via precision, recall, F1-score e ROC-AUC.

## Principais Insights (EDA)

A base está desbalanceada: aproximadamente 73% dos clientes não cancelaram e 27% cancelaram.

![Distribuição de Churn](images/distribuicao-churn.png)

- Clientes com **tenure baixo** (poucos meses de casa) cancelam com muito mais frequência — mediana de 10 meses entre quem cancela, contra 38 entre quem não cancela.

![Tenure por Churn](images/tenureporchurn.png)

- **Contrato mensal** (Month-to-month) tem taxa de churn de ~45%, muito acima de contratos de 1 ano (~11%) e 2 anos (~3%).

![Taxa de Churn por Contrato](images/churnporcontract.png)

- Clientes que pagam via **Electronic check** têm taxa de churn de ~45%, bem acima dos demais métodos (15-19%).

![Taxa de Churn por Método de Pagamento](images/chrunporpaymentmethod.png)

- Clientes com internet **Fiber optic** cancelam mais (~42%) que DSL (~19%) ou sem internet (~7%), possivelmente pelo custo mais alto do plano.
- **Mensalidades mais altas** também estão associadas a maior cancelamento.

**Perfil de maior risco de churn**: cliente novo, com contrato mensal, mensalidade alta, pagando por Electronic check e com internet Fiber optic.

## Decisão sobre a Métrica

O foco da avaliação está no **recall da classe Churn=1**, não na acurácia geral. Do ponto de vista de negócio, o custo de não identificar um cliente que vai cancelar (falso negativo) é maior do que o custo de agir preventivamente sobre um cliente que não cancelaria (falso positivo) — perder um cliente é mais caro do que oferecer uma ação de retenção desnecessária.

## Resultados

| Modelo | Precision (Churn) | Recall (Churn) | F1-score (Churn) | ROC-AUC |
|---|---|---|---|---|
| Regressão Logística | 0.64 | 0.55 | 0.59 | 0.84 |
| XGBoost | 0.53 | 0.68 | 0.60 | 0.82 |

A Regressão Logística apresentou maior ROC-AUC, indicando melhor separação geral entre as classes. Já o XGBoost obteve recall superior (0.68 vs 0.55), identificando mais clientes que de fato cancelariam, ao custo de mais falsos positivos.

![Matriz de Confusão](images/matrixconfusao.png)

**Modelo recomendado: XGBoost**, por estar mais alinhado ao objetivo de negócio (maximizar a identificação de clientes em risco), mesmo com AUC ligeiramente menor.

## Stack Utilizada

- Python (pandas, numpy)
- Visualização: matplotlib, seaborn
- Modelagem: scikit-learn, XGBoost