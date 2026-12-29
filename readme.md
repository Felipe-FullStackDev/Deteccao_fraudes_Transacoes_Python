# Detecção de Fraudes em Transações com Cartão de Crédito

## Sobre o projeto

Este projeto foi desenvolvido como parte de um desafio de Machine Learning da DIO.

O objetivo é analisar transações realizadas com cartões de crédito e desenvolver modelos capazes de identificar possíveis fraudes.

Durante o desenvolvimento, trabalhei com Python, análise de dados e algoritmos de classificação para comparar o desempenho de diferentes modelos na identificação de transações fraudulentas.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP

## Base de dados

Foi utilizada a base `creditcard.csv`, que contém informações sobre transações com cartão de crédito, incluindo uma coluna chamada `Class`, responsável por indicar se uma transação é normal ou fraudulenta.

- `0`: Transação normal.
- `1`: Transação fraudulenta.

A base apresenta um grande desbalanceamento entre as classes, já que as fraudes representam uma pequena parcela das transações.

Fonte: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

## Etapas do projeto

### 1. Exploração dos dados

- Leitura da base com Pandas.
- Análise das dimensões e informações das colunas.
- Verificação de valores ausentes.
- Análise da distribuição das classes.

### 2. Pré-processamento

- Transformação logarítmica da coluna `Amount`.
- Separação dos dados em treinamento e teste.
- Utilização de divisão estratificada para manter a proporção das classes.

### 3. Treinamento dos modelos

Foram utilizados três algoritmos:

- Regressão Logística.
- Random Forest.
- XGBoost.

Também foi utilizado o parâmetro `class_weight="balanced"` na Regressão Logística e no Random Forest, além de `scale_pos_weight` no XGBoost, para lidar com o desbalanceamento dos dados.

### 4. Avaliação

Os modelos foram avaliados utilizando:

- Precision.
- Recall.
- F1-Score.
- ROC-AUC.
- Average Precision.
- Matriz de confusão.

Também foram geradas curvas ROC e Precision-Recall para comparar os resultados.

### 5. Ajuste dos modelos

Foi realizado um GridSearchCV no Random Forest para buscar melhores parâmetros, utilizando o Recall como critério de avaliação.

Também foi testado um threshold de 0.30 no XGBoost, comparando sua classificação com o limiar padrão de 0.50.

### 6. Interpretabilidade

Foi utilizada a importância das variáveis do Random Forest e a biblioteca SHAP para entender quais atributos mais influenciam as previsões do modelo.

## Como executar

Primeiro, clone o repositório:

```bash
git clone URL_DO_SEU_REPOSITORIO
```

Entre na pasta do projeto:

```bash
cd Deteccao-de-Fraudes
```

Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

Coloque o arquivo `creditcard.csv` dentro da pasta `data`.

Execute o projeto:

```bash
python src/main.py
```

## Estrutura do projeto

```text
Deteccao-de-Fraudes/
│
├── data/
│   └── creditcard.csv
│
├── src/
│   ├── main.py
│   ├── exploracao.py
│   ├── preprocessamento.py
│   ├── treinamento.py
│   ├── avaliacao.py
│   └── interpretabilidade.py
│
├── requirements.txt
└── README.md
```

## Aprendizados

Com esse projeto, pratiquei algumas etapas importantes de um processo de Machine Learning, desde a exploração e preparação dos dados até o treinamento e avaliação dos modelos.

Também pude trabalhar com o problema de desbalanceamento de classes, entender melhor a importância do Recall na identificação de fraudes e conhecer ferramentas de interpretabilidade como SHAP.

O desenvolvimento foi feito por etapas, buscando compreender o funcionamento dos algoritmos e comparar os resultados obtidos.

---

**Projeto desenvolvido como parte dos estudos de Ciência da Computação e do desafio de Machine Learning da DIO.**