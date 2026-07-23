# 🎵 Previsão de Popularidade de Músicas no Spotify

Projeto desenvolvido durante o desafio **#7DaysOfCode - Machine Learning** (Alura), com o objetivo de construir um modelo de classificação capaz de prever se uma música será **popular** ou **não popular**, com base em suas características musicais (dançabilidade, energia, gênero, duração, entre outras).

## 🎯 Objetivo

Entender quais características de uma música estão relacionadas à sua popularidade no Spotify pode apoiar decisões de marketing e promoção musical — por exemplo, ajudando a priorizar investimento em faixas com maior potencial de sucesso.

Para isso, o problema foi tratado como uma **tarefa de classificação binária**: prever se uma música tem popularidade **acima de 50** (escala de 0 a 100, conforme a documentação da API do Spotify).

## 🗂️ Dataset

- Base de dados com **114.000 músicas** do Spotify, contendo atributos como `danceability`, `energy`, `loudness`, `tempo`, `track_genre`, `explicit`, entre outros.
- Coluna alvo criada a partir do corte de popularidade: `popularity_bin` (1 = popular, 0 = não popular).

## 🛠️ Etapas do Projeto

### Dia 1 — Coleta de dados e Análise Exploratória
Exploração inicial do dataset: tipos de dados, estatísticas descritivas, valores ausentes e correlação entre variáveis (destaque para a forte correlação entre `loudness` e `energy`).

### Dia 2 — Pré-processamento e definição do alvo
- Remoção de **450 linhas duplicadas** e **1 linha com dados inválidos/ausentes**.
- Definição do ponto de corte de popularidade (**>50**), escolhido para equilibrar melhor as classes (24% populares / 76% não populares), evitando o desbalanceamento extremo de um corte em 70 (apenas ~4% popular).
- Criação da variável binária alvo com `numpy.select()`.

### Dia 3 — Divisão dos dados
- Separação em treino/teste (80/20) com `train_test_split` e `stratify`, preservando a proporção das classes.
- Aplicação de `StratifiedKFold` (5 folds) para gerar divisões de treino/validação de forma estratificada.
- Definição do conjunto de features (X), excluindo identificadores (`track_id`, `artists`, `album_name`, `track_name`) e a própria `popularity` numérica, para evitar **data leakage**.

### Dia 4 — Modelo baseline
- Modelo de **Regressão Logística** como baseline, com pré-processamento incluindo `StandardScaler` (evitar problemas de convergência) e `One-Hot Encoding` no `track_genre`.
- Resultado: acurácia ~79%, mas **recall da classe "popular" de apenas ~31%** — diagnóstico de **alto viés** (o modelo linear é simples demais para capturar os padrões do problema).

### Dia 5 — Validação do modelo
- Matriz de confusão e métricas (acurácia, precisão, recall, F1-score).
- Definição do **recall como métrica prioritária** para o contexto de negócio: deixar de identificar uma música que seria popular (falso negativo) tende a ser mais custoso do que investir em uma que não decola (falso positivo).

### Dia 6 — Balanceamento de classes e otimização
- Comparação de 3 técnicas de reamostragem (aplicadas apenas no treino, nunca na validação):

| Técnica | Acurácia | Precisão | Recall | F1-Score |
|---|---|---|---|---|
| Sem reamostragem (baseline) | 0.79 | 0.63 | 0.31 | 0.42 |
| Random UnderSampling | 0.71 | 0.44 | 0.77 | 0.57 |
| Random OverSampling | 0.71 | 0.45 | 0.78 | 0.57 |
| SMOTE | 0.75 | 0.49 | 0.67 | 0.56 |

- **Random UnderSampling** foi escolhido (bom recall + treino mais rápido).
- Busca de hiperparâmetros com `RandomizedSearchCV` (otimizando para recall): melhor combinação encontrada foi `C=10`, `penalty='l1'`, `solver='liblinear'`.

### Dia 7 — Teste final e serialização
- Avaliação final no conjunto de teste (nunca visto pelo modelo): **recall ~0.77**, F1-score ~0.56.
- Modelo, scaler e metadados do pipeline salvos com `joblib` para reuso futuro.

## 📊 Resultado Final

| Métrica | Valor (conjunto de teste) |
|---|---|
| Acurácia | ~0.71 |
| Precisão | ~0.44 |
| **Recall** | **~0.77** |
| F1-Score | ~0.56 |

O modelo final prioriza **recall** — captura a maioria das músicas realmente populares, ao custo de uma precisão menor (mais falsos positivos), decisão alinhada ao objetivo de negócio definido no Dia 5.

## 🧠 Principais aprendizados

- **Data leakage é sutil e fácil de cometer** — desde manter uma coluna que originou o próprio alvo, até calcular estatísticas de normalização olhando para dados de validação/teste.
- **Acurácia isolada pode mascarar problemas reais** em datasets desbalanceados — um modelo "chutador" já acertaria ~76% sem aprender nada.
- **Diagnosticar viés vs. variância antes de otimizar hiperparâmetros evita esforço desperdiçado**: ajustar `C`, `penalty` etc. dificilmente resolve um problema estrutural de underfitting em um modelo linear.
- **A escolha da métrica de avaliação deve vir do problema de negócio**, não da conveniência estatística — aqui, recall foi priorizado porque o custo de um falso negativo (perder uma música popular) é maior que o de um falso positivo.
- **Reamostragem é uma ferramenta com trade-offs, não uma solução mágica** — melhorar o recall custou precisão e acurácia; a escolha da técnica depende do que se está disposto(a) a sacrificar.

## 🚀 Como reproduzir

```bash
pip install pandas numpy scikit-learn imbalanced-learn seaborn matplotlib joblib
```

Execute os notebooks na ordem (Dia 1 → Dia 7), ou o notebook único, se preferir consolidar as etapas.

## 🧰 Tecnologias utilizadas

- Python · Pandas · NumPy
- Scikit-Learn (modelagem, métricas, validação cruzada, busca de hiperparâmetros)
- Imbalanced-learn (reamostragem)
- Seaborn · Matplotlib (visualização)
- Joblib (serialização do modelo)

---

*Projeto desenvolvido como parte do desafio #7DaysOfCode - Machine Learning, da Alura.*
