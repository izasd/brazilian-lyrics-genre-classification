# Registro de Treinamento

Este documento registra as etapas experimentais do sistema de classificacao de generos musicais a partir de letras. A ideia e manter um historico dos dados usados, configuracoes de treino, metricas e observacoes relevantes para o desenvolvimento do TCC.

## Base de Dados Principal

Arquivo bruto:

```text
data/raw/letras_generos_balanceado_sem_funk.csv
```

Arquivo processado:

```text
data/processed/letras_processadas_balanceado_sem_funk.csv
```

Configuracao da base:

| Item | Valor |
| --- | ---: |
| Total de letras | 13.320 |
| Total de generos | 9 |
| Letras por genero | 1.480 |
| Genero usado como limite de balanceamento | samba |
| Generos removidos | axe, funk carioca, pagode, trilha sonora |
| Colunas usadas no treinamento | lyrics, genre |

Distribuicao final:

| Genero | Quantidade |
| --- | ---: |
| forro | 1.480 |
| gospel/religioso | 1.480 |
| mpb | 1.480 |
| pop | 1.480 |
| rap | 1.480 |
| rock | 1.480 |
| romantico | 1.480 |
| samba | 1.480 |
| sertanejo | 1.480 |

Observacao metodologica: o nome do artista, titulo da musica, informacoes emocionais e demais metadados foram removidos da entrada do modelo para reduzir vieses. O modelo recebe apenas a letra da musica (`lyrics`). O genero (`genre`) e usado como rotulo durante o treinamento supervisionado e como referencia para avaliacao.

## Execucao 01 - Baseline TF-IDF

Data da execucao: 2026-06-02.

Objetivo: estabelecer uma linha de base inicial com modelos classicos de aprendizado de maquina usando representacao TF-IDF das letras.

Comandos executados:

```bash
python -m src.data
python -m src.train_baseline --classifier logreg --no-cv
python -m src.train_baseline --classifier linearsvc --no-cv
python -m src.train_baseline --classifier nb --no-cv
python -m src.lexical_analysis
```

Pre-processamento aplicado:

| Etapa | Resultado |
| --- | ---: |
| Linhas lidas | 13.320 |
| Linhas gravadas | 13.320 |
| Letras removidas por valores nulos | 0 |
| Letras removidas por tamanho minimo | 0 |
| Duplicatas removidas nesta etapa | 0 |

Divisao dos dados:

| Conjunto | Quantidade |
| --- | ---: |
| Treino | 10.656 |
| Teste | 2.664 |

Configuracao comum dos baselines:

| Parametro | Valor |
| --- | --- |
| Representacao textual | TF-IDF |
| N-gramas | unigramas e bigramas |
| `min_df` | 2 |
| `max_df` | 0.95 |
| `max_features` | 50.000 |
| `sublinear_tf` | True |
| Separacao treino/teste | estratificada |
| `test_size` | 0.2 |
| `random_state` | 42 |
| Validacao cruzada | nao executada nesta rodada |

Resultados gerais:

| Modelo | Acuracia | Precisao macro | Revocacao macro | F1 macro | F1 weighted |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 0.2842 | 0.2733 | 0.2842 | 0.2744 | 0.2744 |
| TF-IDF + Naive Bayes | 0.2797 | 0.2712 | 0.2797 | 0.2649 | 0.2649 |
| TF-IDF + LinearSVC | 0.2545 | 0.2483 | 0.2545 | 0.2508 | 0.2508 |

Melhor modelo da rodada:

```text
baseline_tfidf_logreg
```

Metricas por genero do melhor modelo:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.2635 | 0.3784 | 0.3107 | 296 |
| gospel/religioso | 0.2491 | 0.2466 | 0.2479 | 296 |
| mpb | 0.2000 | 0.1520 | 0.1727 | 296 |
| pop | 0.2103 | 0.1520 | 0.1765 | 296 |
| rap | 0.3277 | 0.4595 | 0.3826 | 296 |
| rock | 0.2909 | 0.2703 | 0.2802 | 296 |
| romantico | 0.1487 | 0.0980 | 0.1181 | 296 |
| samba | 0.4120 | 0.3716 | 0.3908 | 296 |
| sertanejo | 0.3577 | 0.4291 | 0.3902 | 296 |

Artefatos gerados localmente:

| Tipo | Caminho |
| --- | --- |
| Modelo Logistic Regression | `models/baseline_tfidf_logreg.joblib` |
| Modelo LinearSVC | `models/baseline_tfidf_linearsvc.joblib` |
| Modelo Naive Bayes | `models/baseline_tfidf_nb.joblib` |
| Comparacao de modelos | `results/metrics/comparacao_modelos.csv` |
| Metricas do melhor baseline | `results/metrics/baseline_tfidf_logreg_metrics.json` |
| Matriz de confusao | `results/figures/confusion_matrix_baseline_tfidf_logreg.png` |
| Analise lexical | `results/analysis/top_tfidf_terms_by_genre.csv` |
| Distribuicao de classes | `results/figures/class_distribution.png` |

Observacoes iniciais:

- O melhor resultado inicial foi obtido com Logistic Regression.
- O desempenho ainda e baixo, o que indica que a classificacao por letras e uma tarefa dificil com os recursos atuais.
- As classes `samba`, `sertanejo` e `rap` tiveram os melhores F1-scores na rodada inicial.
- As classes `romantico`, `mpb` e `pop` tiveram os menores F1-scores, possivelmente por sobreposicao tematica e vocabulario menos distintivo.
- Como a base esta balanceada, `accuracy` e `F1 macro` sao metricas especialmente relevantes para comparar os modelos.

## Execucao 02 - Variacoes do TF-IDF

Data da execucao: 2026-06-03.

Objetivo: testar variacoes da representacao TF-IDF antes de avancar para modelos neurais. A avaliacao manteve a mesma base balanceada, separacao treino/teste estratificada, `test_size=0.2` e `random_state=42`.

Alteracao implementada no codigo:

- `src.train_baseline` passou a aceitar parametros de configuracao do TF-IDF pela linha de comando.
- Cada experimento pode receber `--experiment-name`, evitando sobrescrever modelos e metricas anteriores.
- As metricas passaram a registrar a configuracao do vetorizador em `vectorizer_config`.

Comandos principais executados:

```bash
python -m src.train_baseline --classifier logreg --experiment-name word_1_2 --no-cv
python -m src.train_baseline --classifier logreg --experiment-name word_1_1 --ngram-min 1 --ngram-max 1 --no-cv
python -m src.train_baseline --classifier logreg --experiment-name word_1_3 --ngram-min 1 --ngram-max 3 --no-cv
python -m src.train_baseline --classifier logreg --experiment-name word_1_2_100k --ngram-min 1 --ngram-max 2 --max-features 100000 --no-cv
python -m src.train_baseline --classifier logreg --experiment-name word_1_2_min_df_5 --ngram-min 1 --ngram-max 2 --min-df 5 --no-cv
python -m src.train_baseline --classifier logreg --experiment-name char_wb_3_5_100k --analyzer char_wb --ngram-min 3 --ngram-max 5 --max-features 100000 --no-cv
python -m src.train_baseline --classifier linearsvc --experiment-name char_wb_3_5_100k --analyzer char_wb --ngram-min 3 --ngram-max 5 --max-features 100000 --no-cv
```

Resultados da rodada:

| Modelo | Configuracao TF-IDF | Acuracia | Precisao macro | Revocacao macro | F1 macro | F1 weighted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `char_wb`, 3-5, 100k features | 0.2827 | 0.2750 | 0.2827 | 0.2762 | 0.2762 |
| Logistic Regression | palavras, 1-2, 50k features | 0.2842 | 0.2733 | 0.2842 | 0.2744 | 0.2744 |
| Logistic Regression | palavras, 1-2, `min_df=5` | 0.2823 | 0.2722 | 0.2823 | 0.2723 | 0.2723 |
| Logistic Regression | palavras, 1-1, 50k features | 0.2789 | 0.2713 | 0.2789 | 0.2717 | 0.2717 |
| Logistic Regression | palavras, 1-3, 50k features | 0.2800 | 0.2689 | 0.2800 | 0.2703 | 0.2703 |
| Logistic Regression | palavras, 1-2, 100k features | 0.2812 | 0.2676 | 0.2812 | 0.2690 | 0.2690 |
| LinearSVC | `char_wb`, 3-5, 100k features | 0.2594 | 0.2554 | 0.2594 | 0.2564 | 0.2564 |

Melhor modelo por F1 macro:

```text
baseline_tfidf_logreg_char_wb_3_5_100k
```

Metricas por genero do melhor modelo da rodada:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.2695 | 0.3615 | 0.3088 | 296 |
| gospel/religioso | 0.2676 | 0.2703 | 0.2689 | 296 |
| mpb | 0.2035 | 0.1588 | 0.1784 | 296 |
| pop | 0.2041 | 0.1689 | 0.1848 | 296 |
| rap | 0.3187 | 0.3919 | 0.3515 | 296 |
| rock | 0.2756 | 0.2635 | 0.2694 | 296 |
| romantico | 0.1480 | 0.1115 | 0.1272 | 296 |
| samba | 0.4225 | 0.3682 | 0.3935 | 296 |
| sertanejo | 0.3654 | 0.4493 | 0.4030 | 296 |

Observacoes da rodada:

- O uso de n-gramas de caracteres (`char_wb` 3-5) produziu o melhor F1 macro ate o momento, embora com acuracia levemente menor que o baseline de palavras 1-2.
- O aumento de `max_features` para 100.000 em palavras nao melhorou o desempenho.
- Usar apenas unigramas reduziu levemente o resultado, indicando que bigramas contribuem para o baseline.
- A inclusao de trigramas de palavras nao trouxe ganho, possivelmente por aumentar a esparsidade.
- `LinearSVC` com `char_wb` ficou abaixo da regressao logistica nesta configuracao.
- A melhoria ainda e pequena; antes de conclusoes definitivas, a proxima rodada deve usar validacao cruzada nos dois melhores modelos.

## Execucao 03 - Validacao Cruzada dos Melhores Baselines

Data da execucao: 2026-06-08.

Objetivo: verificar se a pequena vantagem observada para os n-gramas de caracteres se mantinha em diferentes divisoes dos dados.

Protocolo:

| Item | Valor |
| --- | --- |
| Metodo | validacao cruzada estratificada |
| Numero de folds | 5 |
| Dados usados nos folds | conjunto de treino, com 10.656 letras |
| Conjunto de teste externo | 2.664 letras |
| Classificador | Logistic Regression |
| `random_state` | 42 |

Comandos executados:

```bash
python -m src.train_baseline --classifier logreg --experiment-name word_1_2_cv5 --ngram-min 1 --ngram-max 2 --folds 5
python -m src.train_baseline --classifier logreg --experiment-name char_wb_3_5_100k_cv5 --analyzer char_wb --ngram-min 3 --ngram-max 5 --max-features 100000 --folds 5
```

Resultados da validacao cruzada:

| Modelo | Acuracia media | Desvio da acuracia | F1 macro medio | Desvio do F1 macro |
| --- | ---: | ---: | ---: | ---: |
| Palavras 1-2, 50k features | 0.2778 | 0.0072 | 0.2668 | 0.0094 |
| `char_wb` 3-5, 100k features | 0.2735 | 0.0062 | 0.2657 | 0.0071 |

Resultados no conjunto de teste externo:

| Modelo | Acuracia | F1 macro |
| --- | ---: | ---: |
| Palavras 1-2, 50k features | 0.2842 | 0.2744 |
| `char_wb` 3-5, 100k features | 0.2827 | 0.2762 |

Conclusoes:

- A representacao por caracteres apresentou o maior F1 macro no conjunto de teste externo, mas essa vantagem nao se repetiu na media dos cinco folds.
- O modelo baseado em palavras obteve a maior acuracia media e o maior F1 macro medio na validacao cruzada.
- As diferencas entre os dois modelos sao pequenas, inferiores a 0.005 nas medias da validacao cruzada.
- O desvio baixo indica que ambos os modelos tiveram comportamento relativamente estavel entre os folds.
- Por apresentar melhor desempenho medio, menor dimensionalidade e interpretacao mais direta dos termos, o TF-IDF de palavras 1-2 permanece como baseline principal.
- O modelo por caracteres continua relevante como fonte complementar de atributos em um experimento combinado.

## Execucao 04 - Combinacao de Palavras e Caracteres

Data da execucao: 2026-06-08.

Objetivo: verificar se a combinacao das duas representacoes TF-IDF complementares melhoraria a classificacao.

Arquitetura do pipeline:

| Componente | Configuracao |
| --- | --- |
| Atributos de palavras | TF-IDF, n-gramas 1-2, 50.000 features |
| Atributos de caracteres | TF-IDF `char_wb`, n-gramas 3-5, 100.000 features |
| Combinacao | `FeatureUnion` |
| Classificador | Logistic Regression |
| Total maximo de atributos | 150.000 |

Alteracao implementada:

- O script `src.train_baseline` passou a aceitar `--feature-set word-char`.
- O modelo combinado e salvo como um pipeline unico, podendo ser usado diretamente por `src.predict`.
- O JSON de metricas registra separadamente as configuracoes de palavras e caracteres.

Comandos executados:

```bash
python -m src.train_baseline --classifier logreg --feature-set word-char --experiment-name word_char --no-cv
python -m src.train_baseline --classifier logreg --feature-set word-char --experiment-name word_char_cv5 --folds 5
```

Resultado no conjunto de teste externo:

| Modelo | Acuracia | F1 macro |
| --- | ---: | ---: |
| Palavras + caracteres | 0.2860 | 0.2805 |
| Palavras 1-2 | 0.2842 | 0.2744 |
| Caracteres 3-5 | 0.2827 | 0.2762 |

Resultado da validacao cruzada:

| Modelo | Acuracia media | Desvio da acuracia | F1 macro medio | Desvio do F1 macro |
| --- | ---: | ---: | ---: | ---: |
| Palavras 1-2 | 0.2778 | 0.0072 | 0.2668 | 0.0094 |
| Caracteres 3-5 | 0.2735 | 0.0062 | 0.2657 | 0.0071 |
| Palavras + caracteres | 0.2705 | 0.0068 | 0.2637 | 0.0075 |

Metricas por genero do modelo combinado no teste externo:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.2857 | 0.3716 | 0.3231 | 296 |
| gospel/religioso | 0.2475 | 0.2466 | 0.2470 | 296 |
| mpb | 0.2095 | 0.1791 | 0.1931 | 296 |
| pop | 0.2177 | 0.1824 | 0.1985 | 296 |
| rap | 0.3389 | 0.4088 | 0.3706 | 296 |
| rock | 0.2918 | 0.2770 | 0.2842 | 296 |
| romantico | 0.1593 | 0.1216 | 0.1379 | 296 |
| samba | 0.4051 | 0.3750 | 0.3895 | 296 |
| sertanejo | 0.3536 | 0.4122 | 0.3807 | 296 |

Conclusoes:

- O modelo combinado atingiu a maior acuracia e o maior F1 macro no conjunto de teste externo.
- A melhoria no teste nao se confirmou na validacao cruzada, na qual o modelo combinado obteve as menores medias entre os tres finalistas.
- A uniao direta aumenta a dimensionalidade e pode adicionar atributos redundantes, favorecendo uma divisao especifica sem melhorar a generalizacao.
- O TF-IDF de palavras 1-2 continua sendo o baseline principal por apresentar a melhor media na validacao cruzada.
- O modelo combinado deve ser tratado como experimento complementar, e nao como substituto definitivo do baseline.

## Execucao 05 - Analise dos Pares de Generos Confundidos

Data da execucao: 2026-06-08.

Objetivo: identificar os erros mais frequentes do baseline principal e avaliar quais generos apresentam maior sobreposicao quando apenas a letra e usada como entrada.

Modelo analisado:

```text
baseline_tfidf_logreg_word_1_2_cv5
```

Protocolo:

| Item | Valor |
| --- | ---: |
| Exemplos no conjunto de teste | 2.664 |
| Predicoes corretas | 757 |
| Predicoes incorretas | 1.907 |
| Acuracia | 0.2842 |
| Exemplos por genero | 296 |
| `random_state` | 42 |

Comando executado:

```bash
python -m src.error_analysis --model baseline_tfidf_logreg_word_1_2_cv5
```

Principais pares de generos confundidos:

| Posicao | Par de generos | Erros no par | Percentual de todos os erros |
| ---: | --- | ---: | ---: |
| 1 | rap e rock | 132 | 6.92% |
| 2 | forro e sertanejo | 117 | 6.14% |
| 3 | forro e gospel/religioso | 112 | 5.87% |
| 4 | mpb e rap | 101 | 5.30% |
| 5 | forro e romantico | 86 | 4.51% |
| 6 | pop e rock | 78 | 4.09% |
| 7 | gospel/religioso e pop | 73 | 3.83% |
| 8 | romantico e sertanejo | 67 | 3.51% |
| 9 | mpb e rock | 66 | 3.46% |
| 10 | gospel/religioso e sertanejo | 63 | 3.30% |

Os cinco pares mais frequentes concentraram 548 erros, correspondendo a aproximadamente 28.74% de todas as classificacoes incorretas.

Principais confusoes direcionais:

| Genero real | Genero previsto | Quantidade | Percentual da classe real |
| --- | --- | ---: | ---: |
| gospel/religioso | forro | 75 | 25.34% |
| rock | rap | 74 | 25.00% |
| mpb | rap | 70 | 23.65% |
| forro | sertanejo | 64 | 21.62% |
| romantico | forro | 63 | 21.28% |
| rap | rock | 58 | 19.59% |
| sertanejo | forro | 53 | 17.91% |
| pop | gospel/religioso | 44 | 14.86% |
| mpb | rock | 43 | 14.53% |
| pop | rock | 41 | 13.85% |

Desempenho por classe, ordenado pela revocacao:

| Genero | Revocacao | Erros | Genero mais confundido |
| --- | ---: | ---: | --- |
| romantico | 0.0980 | 267 | forro |
| mpb | 0.1520 | 251 | rap |
| pop | 0.1520 | 251 | gospel/religioso |
| gospel/religioso | 0.2466 | 223 | forro |
| rock | 0.2703 | 216 | rap |
| samba | 0.3716 | 186 | forro |
| forro | 0.3784 | 184 | sertanejo |
| sertanejo | 0.4291 | 169 | forro |
| rap | 0.4595 | 160 | rock |

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Confusoes direcionais | `results/analysis/confusoes_direcionais_baseline_tfidf_logreg_word_1_2_cv5.csv` |
| Pares consolidados | `results/analysis/pares_confundidos_baseline_tfidf_logreg_word_1_2_cv5.csv` |
| Resumo por genero | `results/analysis/resumo_erros_por_genero_baseline_tfidf_logreg_word_1_2_cv5.csv` |
| Relatorio JSON | `results/analysis/relatorio_erros_baseline_tfidf_logreg_word_1_2_cv5.json` |
| Matriz normalizada | `results/figures/confusion_matrix_normalized_baseline_tfidf_logreg_word_1_2_cv5.png` |

Interpretacao:

- A confusao entre rap e rock ocorre nos dois sentidos e representa o maior bloco de erros do modelo.
- Forro aparece em tres dos cinco pares mais confundidos, sendo frequentemente associado a sertanejo, gospel/religioso e romantico.
- MPB e pop apresentaram baixa revocacao e distribuicao dos erros entre diversas classes, indicando pouca separacao lexical com a representacao atual.
- O genero romantico foi o mais dificil de reconhecer, com apenas 9.80% de revocacao e forte tendencia de classificacao como forro ou sertanejo.
- Como hipotese, parte dessas confusoes decorre do compartilhamento de temas e vocabulario entre as letras, como amor, religiosidade e experiencias cotidianas.
- O sistema nao recebe atributos sonoros, ritmicos ou instrumentais, que poderiam distinguir generos cujas letras possuem conteudo lexical semelhante.
- Esses resultados justificam a comparacao com modelos neurais e, em trabalhos futuros, com abordagens multimodais que combinem letra e audio.

## Execucao 06 - Primeira CNN Textual

Data da execucao: 2026-06-09.

Objetivo: comparar o baseline TF-IDF com um primeiro modelo neural convolucional treinado diretamente sobre sequencias de palavras.

Backend:

- A implementacao inicial em TensorFlow foi substituida por PyTorch porque o ambiente do projeto utiliza Python 3.14, para o qual nao havia distribuicao TensorFlow disponivel no indice do `pip`.
- Foi utilizado PyTorch 2.12.0 em CPU, pois o computador nao possui GPU CUDA.
- A mesma implementacao PyTorch foi preparada para a futura LSTM, evitando manter dois backends neurais diferentes.

Arquitetura:

| Componente | Configuracao |
| --- | --- |
| Vocabulario maximo | 30.000 palavras |
| Tamanho real do vocabulario | 30.000 palavras |
| Comprimento maximo | 300 tokens |
| Embedding | 128 dimensoes, treinavel |
| Convolucoes | tamanhos 3, 4 e 5 |
| Filtros por convolucao | 96 |
| Agregacao | max pooling global |
| Dropout | 0.5 |
| Saida | 9 classes com logits |
| Otimizador | AdamW |
| Taxa de aprendizado | 0.001 |
| Funcao de perda | entropia cruzada |

Protocolo:

| Item | Valor |
| --- | ---: |
| Treino | 9.590 |
| Validacao | 1.066 |
| Teste | 2.664 |
| Batch size | 128 |
| Epocas solicitadas | 8 |
| Epocas executadas | 8 |
| Paciencia do early stopping | 2 |
| Dispositivo | CPU |
| Tempo de treinamento | 399.4 segundos |
| Melhor perda de validacao | 1.9925 |

Comando executado:

```bash
python -m src.train_cnn --epochs 8 --batch-size 128 --max-words 30000 --max-len 300 --embedding-dim 128 --hidden-dim 96 --dropout 0.5 --learning-rate 0.001 --patience 2 --device cpu
```

Resultados:

| Modelo | Acuracia | Precisao macro | Revocacao macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| CNN PyTorch | 0.2294 | 0.2364 | 0.2294 | 0.1959 |
| TF-IDF palavras 1-2 | 0.2842 | 0.2733 | 0.2842 | 0.2744 |
| TF-IDF palavras + caracteres | 0.2860 | 0.2788 | 0.2860 | 0.2805 |

Metricas por genero da CNN:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.1716 | 0.5439 | 0.2609 | 296 |
| gospel/religioso | 0.2195 | 0.0912 | 0.1289 | 296 |
| mpb | 0.2000 | 0.0304 | 0.0528 | 296 |
| pop | 0.2500 | 0.0946 | 0.1373 | 296 |
| rap | 0.2857 | 0.4459 | 0.3483 | 296 |
| rock | 0.2355 | 0.2196 | 0.2273 | 296 |
| romantico | 0.2273 | 0.0169 | 0.0314 | 296 |
| samba | 0.2548 | 0.3108 | 0.2801 | 296 |
| sertanejo | 0.2831 | 0.3108 | 0.2963 | 296 |

Distribuicao das previsoes:

| Genero previsto | Quantidade | Percentual |
| --- | ---: | ---: |
| forro | 938 | 35.21% |
| rap | 462 | 17.34% |
| samba | 361 | 13.55% |
| sertanejo | 325 | 12.20% |
| rock | 276 | 10.36% |
| gospel/religioso | 123 | 4.62% |
| pop | 112 | 4.20% |
| mpb | 45 | 1.69% |
| romantico | 22 | 0.83% |

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Pesos e configuracao | `models/cnn_pytorch.pt` |
| Vocabulario | `models/cnn_pytorch_vocabulary.json` |
| Rotulos | `models/cnn_pytorch_labels.json` |
| Metricas e historico | `results/metrics/cnn_pytorch_metrics.json` |
| Curvas de treinamento | `results/figures/training_history_cnn_pytorch.png` |
| Matriz de confusao | `results/figures/confusion_matrix_cnn_pytorch.png` |

Interpretacao:

- A CNN ficou abaixo dos modelos TF-IDF tanto em acuracia quanto em F1 macro.
- A perda de treino continuou diminuindo, enquanto a perda de validacao estabilizou proxima de 2.0, indicando inicio de sobreajuste.
- A acuracia de treino chegou a 39.09%, mas a melhor acuracia de validacao foi 24.95%.
- O modelo concentrou 35.21% das previsoes em forro, apesar de cada genero representar 11.11% do conjunto de teste.
- MPB e romantico foram raramente previstos, o que reduziu significativamente o F1 macro.
- O resultado indica que, nesta base e configuracao, a representacao esparsa TF-IDF generaliza melhor do que embeddings treinados do zero.
- Possiveis melhorias incluem embeddings pre-treinados em portugues, regularizacao adicional e ajuste da arquitetura; contudo, a comparacao inicial deve ser preservada como resultado experimental.

## Execucao 07 - Primeira LSTM Bidirecional

Data da execucao: 2026-06-09.

Objetivo: avaliar se uma arquitetura recorrente bidirecional, capaz de considerar a ordem das palavras nos dois sentidos, melhoraria a classificacao em relacao a CNN textual e aos baselines TF-IDF.

Alteracao implementada:

- A BiLSTM passou a usar `pack_padded_sequence` com o comprimento real de cada letra.
- Os tokens de preenchimento a direita deixaram de influenciar os estados finais usados pelo classificador.
- A interface permaneceu compativel com o modulo de predicao e com a CNN existente.

Arquitetura:

| Componente | Configuracao |
| --- | --- |
| Vocabulario maximo | 30.000 palavras |
| Tamanho real do vocabulario | 30.000 palavras |
| Comprimento maximo | 300 tokens |
| Embedding | 128 dimensoes, treinavel |
| Camada recorrente | LSTM bidirecional |
| Unidades por direcao | 96 |
| Representacao final | concatenacao dos estados finais das duas direcoes |
| Dropout | 0.5 |
| Saida | 9 classes com logits |
| Otimizador | AdamW |
| Taxa de aprendizado | 0.001 |
| Funcao de perda | entropia cruzada |

Protocolo:

| Item | Valor |
| --- | ---: |
| Treino | 9.590 |
| Validacao | 1.066 |
| Teste | 2.664 |
| Batch size | 128 |
| Epocas solicitadas | 8 |
| Epocas executadas | 7 |
| Paciencia do early stopping | 2 |
| Dispositivo | CPU |
| Tempo de treinamento | 1.717,0 segundos |
| Melhor perda de validacao | 2.0395 |

Comando executado:

```bash
python -m src.train_lstm --epochs 8 --batch-size 128 --max-words 30000 --max-len 300 --embedding-dim 128 --hidden-dim 96 --dropout 0.5 --learning-rate 0.001 --patience 2 --device cpu
```

Resultados:

| Modelo | Acuracia | Precisao macro | Revocacao macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| LSTM bidirecional PyTorch | 0.2083 | 0.2048 | 0.2083 | 0.2020 |
| CNN PyTorch | 0.2294 | 0.2364 | 0.2294 | 0.1959 |
| TF-IDF palavras 1-2 | 0.2842 | 0.2733 | 0.2842 | 0.2744 |
| TF-IDF palavras + caracteres | 0.2860 | 0.2788 | 0.2860 | 0.2805 |

Metricas por genero da LSTM bidirecional:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.1834 | 0.2095 | 0.1956 | 296 |
| gospel/religioso | 0.1888 | 0.1588 | 0.1725 | 296 |
| mpb | 0.2188 | 0.1182 | 0.1535 | 296 |
| pop | 0.1924 | 0.2230 | 0.2066 | 296 |
| rap | 0.2550 | 0.3446 | 0.2931 | 296 |
| rock | 0.2047 | 0.2365 | 0.2194 | 296 |
| romantico | 0.1656 | 0.0845 | 0.1119 | 296 |
| samba | 0.1930 | 0.2230 | 0.2069 | 296 |
| sertanejo | 0.2419 | 0.2770 | 0.2583 | 296 |

Distribuicao das previsoes:

| Genero previsto | Quantidade | Percentual |
| --- | ---: | ---: |
| rap | 400 | 15.02% |
| pop | 343 | 12.88% |
| rock | 342 | 12.84% |
| samba | 342 | 12.84% |
| sertanejo | 339 | 12.73% |
| forro | 338 | 12.69% |
| gospel/religioso | 249 | 9.35% |
| mpb | 160 | 6.01% |
| romantico | 151 | 5.67% |

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Pesos e configuracao | `models/lstm_pytorch.pt` |
| Vocabulario | `models/lstm_pytorch_vocabulary.json` |
| Rotulos | `models/lstm_pytorch_labels.json` |
| Metricas e historico | `results/metrics/lstm_pytorch_metrics.json` |
| Curvas de treinamento | `results/figures/training_history_lstm_pytorch.png` |
| Matriz de confusao | `results/figures/confusion_matrix_lstm_pytorch.png` |

Interpretacao:

- A LSTM bidirecional ficou abaixo da CNN em acuracia, mas obteve F1 macro ligeiramente maior.
- A distribuicao das previsoes foi consideravelmente mais equilibrada que a da CNN, reduzindo a concentracao excessiva em `forro`.
- `rap` apresentou o melhor F1 da LSTM, seguido por `sertanejo`; `romantico` permaneceu como a classe mais dificil.
- A perda de treino caiu continuamente, enquanto a perda de validacao parou de melhorar apos a quinta epoca. O treinamento foi encerrado na setima epoca e os pesos da quinta epoca foram restaurados.
- A BiLSTM exigiu aproximadamente 4,3 vezes o tempo de treinamento da CNN em CPU e nao superou os modelos TF-IDF.
- Os resultados reforcam que, para esta quantidade de dados, embeddings treinados do zero ainda generalizam pior que a representacao esparsa de palavras e caracteres.

## Execucao 08 - LSTM Bidirecional com GloVe em Portugues

Data da execucao: 2026-06-09.

Objetivo: verificar se embeddings pre-treinados em portugues melhorariam a BiLSTM, mantendo o restante do protocolo comparavel ao da Execucao 07.

Fonte dos embeddings:

| Item | Valor |
| --- | --- |
| Modelo | NILC GloVe 100d |
| Repositorio | `nilc-nlp/glove-100d` |
| Idioma | portugues brasileiro e europeu |
| Dimensoes | 100 |
| Licenca informada no repositorio | LGPL-3.0 |
| Ajuste durante o treino | habilitado |

Alteracoes implementadas:

- `src.train_lstm` passou a aceitar `--pretrained-embeddings nilc-glove-100d`.
- O pipeline baixa os vetores pelo Hugging Face Hub e carrega somente as linhas correspondentes ao vocabulario do experimento.
- As palavras sem vetor pre-treinado mantem a inicializacao aleatoria.
- O token de padding permanece com vetor zerado.
- As metricas registram fonte, cobertura e congelamento dos embeddings.
- `--experiment-name` permite preservar os artefatos da LSTM anterior.

Cobertura:

| Item | Valor |
| --- | ---: |
| Palavras elegiveis no vocabulario | 29.998 |
| Palavras encontradas no GloVe | 20.429 |
| Cobertura | 68,10% |

Protocolo:

| Item | Valor |
| --- | ---: |
| Treino | 9.590 |
| Validacao | 1.066 |
| Teste | 2.664 |
| Comprimento maximo | 300 tokens |
| Unidades da BiLSTM por direcao | 96 |
| Batch size | 128 |
| Dropout | 0.5 |
| Taxa de aprendizado | 0.001 |
| Epocas solicitadas | 8 |
| Epocas executadas | 7 |
| Paciencia do early stopping | 2 |
| Dispositivo | CPU |
| Tempo de treinamento | 1.731,9 segundos |
| Melhor perda de validacao | 1.9968 |

Comando executado:

```bash
python -m src.train_lstm --experiment-name lstm_pytorch_nilc_glove_100d --pretrained-embeddings nilc-glove-100d --epochs 8 --batch-size 128 --max-words 30000 --max-len 300 --embedding-dim 100 --hidden-dim 96 --dropout 0.5 --learning-rate 0.001 --patience 2 --device cpu
```

Resultados:

| Modelo | Acuracia | Precisao macro | Revocacao macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| LSTM + NILC GloVe 100d | 0.2297 | 0.2239 | 0.2297 | 0.2066 |
| LSTM com embedding aleatorio | 0.2083 | 0.2048 | 0.2083 | 0.2020 |
| CNN com embedding aleatorio | 0.2294 | 0.2364 | 0.2294 | 0.1959 |
| TF-IDF palavras 1-2 | 0.2842 | 0.2733 | 0.2842 | 0.2744 |
| TF-IDF palavras + caracteres | 0.2860 | 0.2788 | 0.2860 | 0.2805 |

Metricas por genero:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.2107 | 0.2534 | 0.2301 | 296 |
| gospel/religioso | 0.2353 | 0.1622 | 0.1920 | 296 |
| mpb | 0.2791 | 0.0405 | 0.0708 | 296 |
| pop | 0.1748 | 0.2534 | 0.2069 | 296 |
| rap | 0.2809 | 0.5068 | 0.3614 | 296 |
| rock | 0.2007 | 0.1993 | 0.2000 | 296 |
| romantico | 0.0941 | 0.0270 | 0.0420 | 296 |
| samba | 0.3018 | 0.2264 | 0.2587 | 296 |
| sertanejo | 0.2374 | 0.3986 | 0.2976 | 296 |

Distribuicao das previsoes:

| Genero previsto | Quantidade | Percentual |
| --- | ---: | ---: |
| rap | 534 | 20,05% |
| sertanejo | 497 | 18,66% |
| pop | 429 | 16,10% |
| forro | 356 | 13,36% |
| rock | 294 | 11,04% |
| samba | 222 | 8,33% |
| gospel/religioso | 204 | 7,66% |
| romantico | 85 | 3,19% |
| mpb | 43 | 1,61% |

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Pesos e configuracao | `models/lstm_pytorch_nilc_glove_100d.pt` |
| Vocabulario | `models/lstm_pytorch_nilc_glove_100d_vocabulary.json` |
| Rotulos | `models/lstm_pytorch_nilc_glove_100d_labels.json` |
| Metricas e historico | `results/metrics/lstm_pytorch_nilc_glove_100d_metrics.json` |
| Curvas de treinamento | `results/figures/training_history_lstm_pytorch_nilc_glove_100d.png` |
| Matriz de confusao | `results/figures/confusion_matrix_lstm_pytorch_nilc_glove_100d.png` |

Interpretacao:

- Os embeddings pre-treinados aumentaram a acuracia da BiLSTM em 0.0214 e o F1 macro em 0.0046.
- A nova BiLSTM igualou aproximadamente a acuracia da CNN e obteve F1 macro superior.
- `rap`, `sertanejo` e `samba` se beneficiaram da inicializacao pre-treinada.
- A distribuicao voltou a se concentrar em algumas classes; `mpb` e `romantico` foram raramente previstos e tiveram queda de F1.
- O tempo de treinamento permaneceu praticamente igual ao da LSTM com embeddings aleatorios.
- A cobertura de 68,10% foi suficiente para produzir ganho, mas o resultado continuou abaixo dos modelos TF-IDF.
- O experimento confirma que embeddings pre-treinados ajudam, mas nao resolvem a sobreposicao lexical entre os generos nem a baixa separacao das classes mais dificeis.

## Execucao 09 - Ajuste de Regularizacao da LSTM com GloVe

Data da execucao: 2026-06-09.

Objetivo: reduzir o sobreajuste observado nas LSTMs e selecionar os pesos de acordo com a metrica principal do projeto, o F1 macro.

Alteracoes implementadas:

- O historico passou a registrar F1 macro de validacao por epoca.
- O early stopping pode monitorar `valid_loss` ou `valid_f1_macro`.
- Foram adicionados parametros para `weight_decay`, label smoothing e clipping de gradiente.
- A leitura da tabela comparativa passou a aceitar arquivos UTF-8 com ou sem BOM.
- Os valores padrao anteriores foram preservados para manter compatibilidade com as execucoes existentes.

Configuracao ajustada:

| Componente | Execucao 08 | Execucao 09 |
| --- | ---: | ---: |
| Dimensoes do GloVe | 100 | 100 |
| Unidades por direcao | 96 | 64 |
| Dropout | 0.5 | 0.6 |
| `weight_decay` | 0.01 | 0.02 |
| Label smoothing | 0.0 | 0.05 |
| Clipping de gradiente | nao aplicado | 1.0 |
| Monitor do early stopping | perda de validacao | F1 macro de validacao |
| Paciencia | 2 | 3 |

Protocolo:

| Item | Valor |
| --- | ---: |
| Treino | 9.590 |
| Validacao | 1.066 |
| Teste | 2.664 |
| Vocabulario | 30.000 palavras |
| Cobertura do GloVe | 68,10% |
| Comprimento maximo | 300 tokens |
| Batch size | 128 |
| Taxa de aprendizado | 0.001 |
| Epocas solicitadas | 10 |
| Epocas executadas | 9 |
| Melhor epoca | 6 |
| Melhor F1 macro de validacao | 0.2143 |
| Dispositivo | CPU |
| Tempo de treinamento | 1.538,7 segundos |

Comando executado:

```bash
python -m src.train_lstm --experiment-name lstm_pytorch_nilc_glove_100d_tuned --pretrained-embeddings nilc-glove-100d --epochs 10 --batch-size 128 --max-words 30000 --max-len 300 --embedding-dim 100 --hidden-dim 64 --dropout 0.6 --learning-rate 0.001 --weight-decay 0.02 --label-smoothing 0.05 --gradient-clip 1.0 --monitor valid_f1_macro --patience 3 --device cpu
```

Resultados:

| Modelo | Acuracia | Precisao macro | Revocacao macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| LSTM + GloVe ajustada | 0.2264 | 0.2135 | 0.2264 | 0.2103 |
| LSTM + GloVe original | 0.2297 | 0.2239 | 0.2297 | 0.2066 |
| LSTM com embedding aleatorio | 0.2083 | 0.2048 | 0.2083 | 0.2020 |
| CNN com embedding aleatorio | 0.2294 | 0.2364 | 0.2294 | 0.1959 |
| TF-IDF palavras 1-2 | 0.2842 | 0.2733 | 0.2842 | 0.2744 |
| TF-IDF palavras + caracteres | 0.2860 | 0.2788 | 0.2860 | 0.2805 |

Metricas por genero:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.2283 | 0.2128 | 0.2203 | 296 |
| gospel/religioso | 0.2216 | 0.1453 | 0.1755 | 296 |
| mpb | 0.1867 | 0.1047 | 0.1342 | 296 |
| pop | 0.1825 | 0.1622 | 0.1717 | 296 |
| rap | 0.2982 | 0.3818 | 0.3348 | 296 |
| rock | 0.2185 | 0.2872 | 0.2482 | 296 |
| romantico | 0.1111 | 0.0304 | 0.0477 | 296 |
| samba | 0.2101 | 0.4088 | 0.2775 | 296 |
| sertanejo | 0.2647 | 0.3041 | 0.2830 | 296 |

Distribuicao das previsoes:

| Genero previsto | Quantidade | Percentual |
| --- | ---: | ---: |
| samba | 576 | 21,62% |
| rock | 389 | 14,60% |
| rap | 379 | 14,23% |
| sertanejo | 340 | 12,76% |
| forro | 276 | 10,36% |
| pop | 263 | 9,87% |
| gospel/religioso | 194 | 7,28% |
| mpb | 166 | 6,23% |
| romantico | 81 | 3,04% |

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Pesos e configuracao | `models/lstm_pytorch_nilc_glove_100d_tuned.pt` |
| Vocabulario | `models/lstm_pytorch_nilc_glove_100d_tuned_vocabulary.json` |
| Rotulos | `models/lstm_pytorch_nilc_glove_100d_tuned_labels.json` |
| Metricas e historico | `results/metrics/lstm_pytorch_nilc_glove_100d_tuned_metrics.json` |
| Curvas de treinamento | `results/figures/training_history_lstm_pytorch_nilc_glove_100d_tuned.png` |
| Matriz de confusao | `results/figures/confusion_matrix_lstm_pytorch_nilc_glove_100d_tuned.png` |

Interpretacao:

- A configuracao ajustada atingiu o melhor F1 macro entre os modelos neurais, com ganho de 0.0037 sobre a LSTM GloVe original.
- A acuracia caiu 0.0034, mostrando que a melhoria ocorreu principalmente pelo maior equilibrio entre as classes.
- O F1 de `mpb` aumentou de 0.0708 para 0.1342 e o de `rock` de 0.2000 para 0.2482.
- `rap` perdeu parte do desempenho, mas permaneceu como a classe de maior F1.
- `romantico` continuou com baixa revocacao, indicando que regularizacao e reducao da arquitetura nao resolvem sua sobreposicao lexical.
- As previsoes ficaram menos concentradas em `rap`, `sertanejo` e `pop`, mas passaram a favorecer `samba`.
- O modelo ajustado ainda ficou abaixo dos baselines TF-IDF; novos ajustes incrementais na mesma arquitetura tem retorno provavelmente limitado.

## Execucao 10 - BERTimbau com Encoder Congelado

Data da execucao: 2026-06-09.

Objetivo: avaliar representacoes contextuais pre-treinadas em portugues usando BERTimbau, com uma configuracao compativel com o ambiente de 16 GB de RAM e sem GPU CUDA.

Modelo:

| Item | Valor |
| --- | --- |
| Checkpoint | `neuralmind/bert-base-portuguese-cased` |
| Arquitetura | BERT Base |
| Camadas do encoder | 12 |
| Parametros totais carregados | 108.930.057 |
| Parametros treinaveis | 6.921 |
| Estrategia | encoder congelado e classificador linear treinavel |
| Biblioteca | Transformers 5.10.2 |
| Backend | PyTorch 2.12.0 CPU |

Alteracoes implementadas:

- `src.train_bertimbau` deixou de ser um placeholder e passou a executar treinamento e avaliacao completos.
- Foram adicionados divisao estratificada, early stopping por F1 macro, acumulacao de gradiente, warmup, clipping e congelamento parcial ou total do encoder.
- Para o encoder totalmente congelado, o script pode calcular os vetores contextuais uma unica vez com `--cache-frozen-features`.
- O classificador e treinado sobre os vetores `[CLS]` armazenados em memoria, evitando repetir o BERT a cada epoca.
- `src.predict` passou a carregar e usar modelos Transformers salvos como diretorios Hugging Face.
- As dependencias opcionais foram registradas em `requirements-transformer.txt`.

Protocolo:

| Item | Valor |
| --- | ---: |
| Treino | 9.590 |
| Validacao | 1.066 |
| Teste | 2.664 |
| Comprimento maximo | 128 subwords |
| Batch do encoder | 64 |
| Batch do classificador | 256 |
| Taxa de aprendizado | 0.001 |
| `weight_decay` | 0.01 |
| Warmup | 10% |
| Clipping de gradiente | 1.0 |
| Epocas solicitadas | 20 |
| Epocas executadas | 14 |
| Melhor epoca | 10 |
| Melhor F1 macro de validacao | 0.2246 |
| Paciencia | 4 |
| Tempo de extracao dos vetores | 1.417,1 segundos |
| Tempo total | 1.419,9 segundos |
| Dispositivo | CPU |

Comando executado:

```bash
python -m src.train_bertimbau --experiment-name bertimbau_base_frozen --epochs 20 --batch-size 64 --classifier-batch-size 256 --max-len 128 --learning-rate 0.001 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --trainable-encoder-layers 0 --cache-frozen-features --patience 4 --device cpu
```

Resultados:

| Modelo | Acuracia | Precisao macro | Revocacao macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| BERTimbau com encoder congelado | 0.2301 | 0.2189 | 0.2301 | 0.2151 |
| LSTM + GloVe ajustada | 0.2264 | 0.2135 | 0.2264 | 0.2103 |
| LSTM + GloVe original | 0.2297 | 0.2239 | 0.2297 | 0.2066 |
| CNN com embedding aleatorio | 0.2294 | 0.2364 | 0.2294 | 0.1959 |
| TF-IDF palavras 1-2 | 0.2842 | 0.2733 | 0.2842 | 0.2744 |
| TF-IDF palavras + caracteres | 0.2860 | 0.2788 | 0.2860 | 0.2805 |

Metricas por genero:

| Genero | Precisao | Revocacao | F1-score | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0.2220 | 0.3277 | 0.2647 | 296 |
| gospel/religioso | 0.2151 | 0.1926 | 0.2032 | 296 |
| mpb | 0.1458 | 0.0946 | 0.1148 | 296 |
| pop | 0.2029 | 0.1419 | 0.1670 | 296 |
| rap | 0.2807 | 0.4324 | 0.3404 | 296 |
| rock | 0.2257 | 0.2196 | 0.2226 | 296 |
| romantico | 0.1582 | 0.0845 | 0.1101 | 296 |
| samba | 0.2616 | 0.1520 | 0.1923 | 296 |
| sertanejo | 0.2577 | 0.4257 | 0.3210 | 296 |

Distribuicao das previsoes:

| Genero previsto | Quantidade | Percentual |
| --- | ---: | ---: |
| sertanejo | 489 | 18,36% |
| rap | 456 | 17,12% |
| forro | 437 | 16,40% |
| rock | 288 | 10,81% |
| gospel/religioso | 265 | 9,95% |
| pop | 207 | 7,77% |
| mpb | 192 | 7,21% |
| samba | 172 | 6,46% |
| romantico | 158 | 5,93% |

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Modelo e tokenizer | `models/bertimbau_base_frozen/` |
| Configuracao de inferencia | `models/bertimbau_base_frozen/training_config.json` |
| Metricas e historico | `results/metrics/bertimbau_base_frozen_metrics.json` |
| Curvas de treinamento | `results/figures/training_history_bertimbau_base_frozen.png` |
| Matriz de confusao | `results/figures/confusion_matrix_bertimbau_base_frozen.png` |

Interpretacao:

- O BERTimbau congelado atingiu o melhor F1 macro entre os modelos neurais, superando a LSTM GloVe ajustada em 0.0048.
- O ganho confirma que representacoes contextuais em portugues ajudam mesmo sem atualizar o encoder.
- `rap` e `sertanejo` apresentaram os melhores F1-scores, enquanto `mpb` e `romantico` permaneceram entre as classes mais dificeis.
- O classificador concentrou previsoes em `sertanejo`, `rap` e `forro`, mas manteve distribuicao menos extrema que a primeira CNN.
- Quase todo o custo computacional ocorreu na unica passagem de extracao dos vetores; as 14 epocas do classificador consumiram menos de tres segundos adicionais.
- O modelo ocupa aproximadamente 436 MB, muito mais que as LSTMs, e ainda ficou abaixo dos baselines TF-IDF.
- Um fine-tuning parcial ou completo do encoder pode melhorar o resultado, mas exigiria custo substancialmente maior em CPU.

## Execucao 11 - Consolidacao Final dos Modelos

Data da execucao: 2026-06-09.

Objetivo: comparar as principais familias de modelos em desempenho, tempo de treinamento, tamanho para inferencia e estabilidade experimental.

Alteracoes implementadas:

- O baseline passou a registrar `training_seconds` e `model_size_bytes`.
- Os dois finalistas TF-IDF foram reproduzidos sem validacao cruzada para medir custo e tamanho no ambiente atual.
- A CNN foi reproduzida para restaurar seu artefato e medir o pacote completo de inferencia.
- O modulo `src.final_comparison` passou a gerar tabela, grafico e recomendacao final de forma automatizada.
- O tamanho dos modelos neurais inclui pesos, vocabulario e rotulos; o tamanho do BERTimbau inclui modelo, tokenizer e configuracoes.

Comandos executados:

```bash
python -m src.train_baseline --classifier logreg --experiment-name word_1_2_final --ngram-min 1 --ngram-max 2 --no-cv
python -m src.train_baseline --classifier logreg --feature-set word-char --experiment-name word_char_final --no-cv
python -m src.train_cnn --epochs 8 --batch-size 128 --max-words 30000 --max-len 300 --embedding-dim 128 --hidden-dim 96 --dropout 0.5 --learning-rate 0.001 --patience 2 --device cpu
python -m src.final_comparison
```

Comparacao consolidada:

| Modelo | Acuracia | F1 macro teste | F1 macro CV | Tempo | Tamanho |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF palavras + caracteres | 0.2860 | 0.2805 | 0.2637 | 49,1 s | 12,4 MB |
| TF-IDF palavras 1-2 | 0.2842 | 0.2744 | 0.2668 | 11,7 s | 5,3 MB |
| BERTimbau congelado | 0.2301 | 0.2151 | nao executada | 23,7 min | 416,2 MB |
| BiLSTM + GloVe ajustada | 0.2264 | 0.2103 | nao executada | 25,6 min | 12,4 MB |
| BiLSTM com embedding aleatorio | 0.2083 | 0.2020 | nao executada | 28,6 min | 16,0 MB |
| CNN reproduzida | 0.2305 | 0.1926 | nao executada | 3,7 min | 15,9 MB |

Observacao sobre a reproducao da CNN:

- A Execucao 06 havia obtido acuracia 0.2294, F1 macro 0.1959 e tempo de 399,4 segundos.
- A reproducao obteve acuracia 0.2305, F1 macro 0.1926 e tempo de 223,8 segundos.
- A pequena variacao e compatível com diferencas numericas e de execucao em CPU; a conclusao comparativa nao mudou.

Relacoes de custo:

- O BERTimbau levou aproximadamente 121 vezes o tempo do TF-IDF de palavras e ocupou 78 vezes mais espaco.
- A BiLSTM GloVe ajustada levou aproximadamente 131 vezes o tempo do TF-IDF de palavras.
- O TF-IDF combinado aumentou o F1 macro de teste em 0.0061 sobre o modelo de palavras, mas exigiu 4,2 vezes o tempo e 2,3 vezes o espaco.
- Todos os modelos neurais ficaram abaixo dos dois finalistas TF-IDF no conjunto de teste.

Decisao final:

```text
Modelo principal recomendado: TF-IDF de palavras 1-2 com Logistic Regression.
```

Justificativa:

- apresentou o maior F1 macro medio na validacao cruzada entre os finalistas;
- ficou apenas 0.0061 abaixo do melhor F1 no teste externo;
- foi o modelo mais rapido e o menor entre os comparados;
- oferece interpretabilidade direta dos termos e implantacao simples;
- apresentou melhor equilibrio entre generalizacao, custo e desempenho.

O modelo combinado de palavras e caracteres permanece como o melhor resultado pontual no teste externo. O BERTimbau congelado e o melhor modelo neural, mas seu custo e tamanho nao se justificam diante do desempenho inferior.

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Tabela final | `results/metrics/comparacao_final_modelos.csv` |
| Grafico final | `results/figures/comparacao_final_modelos.png` |
| Recomendacao estruturada | `results/analysis/recomendacao_modelo_final.json` |
| Modelo principal | `models/baseline_tfidf_logreg_word_1_2_final.joblib` |
| Melhor teste externo | `models/baseline_tfidf_logreg_word_char_final.joblib` |

## Execucao 12 - Operacionalizacao do Modelo Principal

Data da execucao: 2026-06-09.

Objetivo: tornar a recomendacao final o comportamento padrao do sistema, validar o checkpoint definitivo e documentar seu uso e suas limitacoes.

Alteracoes implementadas:

- `src.predict` passou a usar `--model best` por padrao.
- `src.error_analysis` passou a analisar `best` por padrao.
- Ambos consultam `results/analysis/recomendacao_modelo_final.json`, evitando nomes fixos de checkpoints antigos.
- Os exemplos do README passaram a funcionar com os artefatos realmente gerados.
- Foi criado `docs/model_card.md` com dados, metricas, usos pretendidos, limitacoes e consideracoes eticas.

Comandos validados:

```bash
python -m src.predict --text "Eu canto o amor e a saudade no meu coracao"
python -m src.error_analysis
```

Resultado da verificacao de reprodutibilidade:

| Item | Execucao 05 | Checkpoint final |
| --- | ---: | ---: |
| Exemplos de teste | 2.664 | 2.664 |
| Predicoes corretas | 757 | 757 |
| Erros | 1.907 | 1.907 |
| Acuracia | 0.2842 | 0.2842 |
| Principal par confundido | rap e rock | rap e rock |
| Erros no principal par | 132 | 132 |

Os dez principais pares confundidos foram reproduzidos exatamente, confirmando que o checkpoint final corresponde a configuracao escolhida nas etapas anteriores.

Artefatos gerados:

| Conteudo | Caminho |
| --- | --- |
| Model card | `docs/model_card.md` |
| Relatorio final de erros | `results/analysis/relatorio_erros_baseline_tfidf_logreg_word_1_2_final.json` |
| Pares confundidos | `results/analysis/pares_confundidos_baseline_tfidf_logreg_word_1_2_final.csv` |
| Resumo por genero | `results/analysis/resumo_erros_por_genero_baseline_tfidf_logreg_word_1_2_final.csv` |
| Matriz normalizada | `results/figures/confusion_matrix_normalized_baseline_tfidf_logreg_word_1_2_final.png` |

## Execucao 13 - Dataset Ampliado Kaggle/Vagalume

Data da execucao: 2026-06-15.

Objetivo: avaliar se uma quantidade maior de letras em portugues melhora a classificacao, preservando os nove generos do experimento principal e impedindo vazamento de informacoes entre artistas.

Fonte:

```text
Kaggle - Song lyrics from 79 musical genres
https://www.kaggle.com/datasets/neisse/scrapped-lyrics-from-6-genres
```

Preparacao implementada:

- uniao de `artists-data.csv` e `lyrics-data.csv` pelos campos `Link` e `ALink`;
- manutencao apenas das 157.393 letras marcadas com idioma `pt`;
- mapeamento conservador para os nove generos do projeto;
- unificacao de `Hip Hop` e `Rap` sob o rotulo `rap`;
- exclusao de artistas associados a mais de um genero-alvo;
- remocao de letras curtas, duplicatas e duplicatas com rotulos conflitantes;
- comparacao de hashes com a base anterior, sem sobreposicoes exatas encontradas;
- balanceamento pelo tamanho da classe `pop`;
- divisao de treino, validacao e teste por grupo de artista.

Auditoria:

| Item | Quantidade |
| --- | ---: |
| Letras totais na fonte | 379.931 |
| Letras marcadas como portugues | 157.393 |
| Artistas elegiveis | 2.161 |
| Artistas com generos-alvo ambiguos | 748 |
| Letras apos limpeza | 84.860 |
| Duplicatas do mesmo genero removidas | 1.354 |
| Duplicatas com generos conflitantes removidas | 259 |
| Sobreposicoes exatas com a base anterior | 0 |
| Grupos de artista | 1.281 |
| Grupos presentes em mais de uma divisao | 0 |

Distribuicao do dataset balanceado principal:

| Divisao | Letras por genero | Total |
| --- | ---: | ---: |
| Treino | 1.708 | 15.372 |
| Validacao | 366 | 3.294 |
| Teste | 366 | 3.294 |
| Total | 2.440 | 21.960 |

Comandos executados:

```bash
python -m src.prepare_kaggle_vagalume
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_balanceado.csv --classifier logreg --experiment-name kaggle_vagalume_pt_2440_cv5 --ngram-min 1 --ngram-max 2 --folds 5
python -m src.prepare_kaggle_vagalume --max-per-genre 1480 --balanced-output data/processed/kaggle_vagalume_pt_balanceado_1480.csv --report-output results/analysis/kaggle_vagalume_preparation_report_1480.json
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_balanceado_1480.csv --classifier logreg --experiment-name kaggle_vagalume_pt_1480_cv5 --ngram-min 1 --ngram-max 2 --folds 5
```

Comparacao interna do Kaggle:

| Letras por genero | Acuracia no teste | F1 macro no teste | F1 macro CV | Desvio do F1 CV |
| ---: | ---: | ---: | ---: | ---: |
| 1.480 | 0.4705 | 0.4710 | 0.5292 | 0.0116 |
| 2.440 | 0.5036 | 0.5037 | 0.5442 | 0.0156 |

O aumento de 1.480 para 2.440 letras por genero elevou o F1 macro de teste em 0.0327. Como os dois experimentos usam a mesma fonte, o mesmo mapeamento e a mesma separacao por artista, o resultado fornece evidencia de que a ampliacao dos dados contribuiu para o desempenho.

Desempenho por genero no conjunto com 2.440 letras por classe:

| Genero | Precisao | Revocacao | F1-score |
| --- | ---: | ---: | ---: |
| forro | 0.4099 | 0.3852 | 0.3972 |
| gospel/religioso | 0.8317 | 0.9180 | 0.8727 |
| mpb | 0.4054 | 0.4508 | 0.4269 |
| pop | 0.3429 | 0.3907 | 0.3653 |
| rap | 0.7054 | 0.7131 | 0.7092 |
| rock | 0.4693 | 0.4590 | 0.4641 |
| romantico | 0.2513 | 0.2678 | 0.2593 |
| samba | 0.6097 | 0.4481 | 0.5165 |
| sertanejo | 0.5463 | 0.5000 | 0.5221 |

Comparacao com o baseline da base anterior:

| Dataset | Letras por genero | Acuracia | F1 macro |
| --- | ---: | ---: | ---: |
| Base anterior | 1.480 | 0.2842 | 0.2744 |
| Kaggle/Vagalume | 2.440 | 0.5036 | 0.5037 |

A diferenca entre fontes nao deve ser interpretada apenas como efeito da quantidade. O dataset anterior possui outro processo de coleta e pre-processamento, enquanto o Kaggle atribui os generos no nivel do artista. A comparacao interna entre 1.480 e 2.440 exemplos e metodologicamente mais adequada para avaliar o efeito do aumento da base.

Limitacoes observadas:

- o genero e um metadado do artista, nao uma anotacao individual de cada musica;
- um artista pode produzir cancoes com caracteristicas de outros estilos;
- a marcacao de idioma fornecida pelo dataset pode conter erros ou letras bilingues;
- `pop` permaneceu como classe limitante, restringindo o balanceamento a 2.440 letras por genero;
- o alto desempenho de `gospel/religioso` indica forte separacao lexical, enquanto `romantico` e `pop` continuam mais dificeis.

## Execucao 14 - Auditoria e Consolidacao do Kaggle/Vagalume

Data da execucao: 2026-07-13.

Objetivo: auditar os sinais lexicais do experimento ampliado, remover artefatos de scraping, retreinar os baselines e decidir o papel metodologico dessa fonte no projeto.

Problema identificado:

- a analise de termos encontrou rodapes como `Enviado por`, acompanhados por nomes e localidades;
- havia 342 ocorrencias de `enviado por` na versao balanceada anterior, concentradas principalmente em `forro`;
- esses termos poderiam funcionar como atalhos indevidos para o classificador.

Correcao aplicada:

- remocao de rodapes proximos ao fim da letra, incluindo `enviado por`, `adicionado por`, `corrigido por`, `revisao por` e `traducao por`;
- remocao de separadores decorativos formados por asteriscos, tracos e caracteres semelhantes;
- nova deduplicacao e preparacao das versoes com 1.480 e 2.440 letras por genero;
- testes automatizados para a limpeza e para o uso do `split` de teste predefinido.

Auditoria apos a correcao:

| Item | Resultado |
| --- | ---: |
| Letras apos limpeza | 84.829 |
| Reducao apos limpeza e nova deduplicacao | 31 |
| Duplicatas do mesmo genero removidas | 1.371 |
| Duplicatas com generos conflitantes removidas | 266 |
| Grupos de artista | 1.281 |
| Grupos presentes em mais de uma divisao | 0 |
| Ocorrencias restantes de `enviado por` na base balanceada | 0 |

Resultados reproduzidos:

| Letras por genero | Acuracia no teste | F1 macro no teste | F1 macro CV | Desvio do F1 CV |
| ---: | ---: | ---: | ---: | ---: |
| 1.480 | 0.4785 | 0.4766 | 0.5263 | 0.0192 |
| 2.440 | 0.5067 | 0.5048 | 0.5387 | 0.0142 |

Na comparacao interna da mesma fonte, aumentar de 1.480 para 2.440 letras por genero elevou o F1 macro de teste em 0.0282. Essa e a comparacao apropriada para estimar o efeito do volume, pois preserva fonte, mapeamento e separacao por artista.

Desempenho por genero na versao com 2.440 letras por classe:

| Genero | Precisao | Revocacao | F1-score |
| --- | ---: | ---: | ---: |
| forro | 0.4376 | 0.5082 | 0.4703 |
| gospel/religioso | 0.8186 | 0.9126 | 0.8630 |
| mpb | 0.3990 | 0.4317 | 0.4147 |
| pop | 0.3498 | 0.4071 | 0.3763 |
| rap | 0.7008 | 0.7104 | 0.7056 |
| rock | 0.4749 | 0.4399 | 0.4567 |
| romantico | 0.2582 | 0.2377 | 0.2475 |
| samba | 0.5735 | 0.4372 | 0.4961 |
| sertanejo | 0.5559 | 0.4754 | 0.5125 |

Analise de erros:

- foram avaliados 3.294 exemplos do `split` de teste por artista;
- o modelo acertou 1.669 e errou 1.625 exemplos;
- os principais pares confundidos foram `mpb`/`samba` (105), `forro`/`pop` (101), `pop`/`romantico` (100), `mpb`/`romantico` (95) e `pop`/`rock` (93);
- termos discriminativos mostraram separacao lexical forte para `gospel/religioso` e `rap`, mas maior sobreposicao entre `romantico`, `pop`, `forro` e `rock`.

Decisao metodologica:

O Kaggle/Vagalume sera mantido como experimento ampliado complementar. Apesar do F1 macro superior, seus generos sao metadados do artista, nao rotulos revisados musica a musica. A base anterior permanece como referencia principal para a comparacao historica entre TF-IDF, CNN, BiLSTM e BERTimbau, enquanto o Kaggle/Vagalume demonstra o efeito de escala sob outro protocolo de dados.

Artefatos locais principais:

- `results/analysis/relatorio_erros_baseline_tfidf_logreg_kaggle_vagalume_pt_2440_cv5.json`;
- `results/analysis/discriminative_terms_by_genre_kaggle_vagalume_pt_2440.csv`;
- `results/figures/confusion_matrix_normalized_baseline_tfidf_logreg_kaggle_vagalume_pt_2440_cv5.png`;
- `models/baseline_tfidf_logreg_kaggle_vagalume_pt_2440_cv5.joblib`.

Validacao da entrega principal:

Foi criado `src.run_final_pipeline`, que prepara a base principal, treina os dois finalistas classicos, atualiza a recomendacao, executa a analise de erros e salva uma predicao de sanidade. A execucao completa terminou sem erros e reproduziu 757 acertos em 2.664 exemplos, com F1 macro 0.2744 para o modelo principal.

## Execucao 15 - Efeito do Volume com Teste Fixo

Data da execucao: 2026-07-13.

Objetivo: verificar se usar todos os exemplos disponiveis no treino melhora o desempenho, mantendo exatamente o mesmo teste balanceado dentro de cada fonte.

Fontes avaliadas:

- UFMG, que corresponde a fonte da base original do projeto;
- Kaggle/Vagalume auditado na Execucao 14.

Auditoria da fonte UFMG:

| Item | Quantidade |
| --- | ---: |
| Linhas no arquivo publicado | 73.687 |
| Linhas de generos fora dos nove alvos | 9.240 |
| Artistas nos nove generos antes da limpeza | 1.058 |
| Artistas associados a mais de um genero-alvo | 406 |
| Linhas desses artistas multigenero | 35.241 |
| Duplicatas do mesmo genero removidas | 328 |
| Letras identicas com generos conflitantes | 15.575 |
| Repeticoes extras de conflitos removidas | 4.127 |
| Letras consistentes apos limpeza | 28.817 |
| Artistas apos limpeza | 652 |
| Artistas em mais de uma divisao | 0 |

O MD5 do arquivo baixado foi `792c15ff8160a221b4c13ebfe3f09f60`, identico ao publicado no Zenodo. A remocao das letras com rotulos conflitantes eliminou tambem a ambiguidade restante por artista.

Protocolo:

- divisao `train`, `valid` e `test` por grupo de artista;
- teste balanceado por genero;
- treino balanceado e treino expandido avaliados exatamente no mesmo teste;
- Logistic Regression com TF-IDF de palavras 1-2 e `class_weight=balanced`;
- validacao cruzada nao executada nesta rodada, pois a comparacao usa teste fixo;
- somente `lyrics` usada como atributo do modelo.

Volumes preparados:

| Fonte | Dataset balanceado | Dataset expandido | Treino balanceado | Treino expandido | Teste comum |
| --- | ---: | ---: | ---: | ---: | ---: |
| UFMG estrita | 5.679 | 25.185 | 4.797 | 24.303 | 882 |
| Kaggle/Vagalume | 21.960 | 75.401 | 18.666 | 72.107 | 3.294 |

Comandos principais:

```bash
python -m src.prepare_ufmg
python -m src.prepare_expanded_protocol --full data/processed/ufmg_generos_completo.csv --balanced data/processed/ufmg_generos_balanceado_grupo.csv --output data/processed/ufmg_generos_treino_expandido.csv --report results/analysis/ufmg_expanded_report.json
python -m src.prepare_expanded_protocol
python -m src.train_baseline --data data/processed/ufmg_generos_balanceado_grupo.csv --classifier logreg --experiment-name ufmg_group_balanced --no-cv
python -m src.train_baseline --data data/processed/ufmg_generos_treino_expandido.csv --classifier logreg --experiment-name ufmg_group_expanded --no-cv
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_balanceado.csv --classifier logreg --experiment-name kaggle_vagalume_pt_volume_balanced --no-cv
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_treino_expandido.csv --classifier logreg --experiment-name kaggle_vagalume_pt_expanded_train --no-cv
python -m src.compare_volume_experiments
```

Resultados:

| Fonte | Regime | Acuracia | F1 macro | Tempo | Tamanho |
| --- | --- | ---: | ---: | ---: | ---: |
| UFMG | balanceado | 0.2937 | 0.2777 | 5,4 s | 4,7 MB |
| UFMG | expandido | 0.2721 | 0.2624 | 23,0 s | 5,3 MB |
| Kaggle/Vagalume | balanceado | 0.5067 | 0.5048 | 24,7 s | 5,3 MB |
| Kaggle/Vagalume | expandido | 0.5495 | 0.5460 | 88,1 s | 5,3 MB |

Efeito por genero no Kaggle/Vagalume:

| Genero | Delta de F1 no treino expandido |
| --- | ---: |
| samba | +0.0912 |
| mpb | +0.0767 |
| sertanejo | +0.0640 |
| forro | +0.0531 |
| romantico | +0.0390 |
| rap | +0.0386 |
| rock | +0.0322 |
| gospel/religioso | +0.0080 |
| pop | -0.0320 |

Conclusoes:

- no Kaggle/Vagalume, multiplicar o treino por 3,86 elevou o F1 macro em 0.0412 no mesmo teste;
- na UFMG, multiplicar o treino por 5,07 reduziu o F1 macro em 0.0153;
- o volume ajudou quando os dados adicionais mantiveram maior consistencia, mas nao compensou a assimetria e o ruido residual da UFMG;
- `pop` continua sendo o principal ponto de atencao do Kaggle expandido;
- o Kaggle expandido passa a ser o melhor resultado experimental do projeto, mas continua complementar devido aos rotulos por artista.

Artefatos locais:

- `results/metrics/comparacao_volume_treino.csv`;
- `results/analysis/resumo_experimento_volume.json`;
- `results/analysis/ufmg_preparation_report.json`;
- `results/analysis/kaggle_vagalume_expanded_report.json`;
- `models/baseline_tfidf_logreg_kaggle_vagalume_pt_expanded_train.joblib`.

## Execucao 16 - Ajuste de Peso para Pop no Kaggle Expandido

Data da execucao: 2026-07-20.

Objetivo: recuperar a queda de F1 de `pop` observada no treino expandido sem ajustar hiperparametros pelo conjunto de teste.

Protocolo:

- o `split` de treino expandido, com 59.382 exemplos, foi usado para ajustar os candidatos;
- o `split` de validacao balanceado, com 366 exemplos por genero, foi usado para selecionar a configuracao;
- o teste fixo de 3.294 exemplos permaneceu isolado ate o retreino do vencedor;
- foram avaliados limites de 3.000, 5.000, 7.000 e todos os exemplos por genero;
- foram avaliados multiplicadores de peso de `pop` iguais a 1,0, 1,25 e 1,5;
- o TF-IDF foi ajustado somente no treino expandido e compartilhado na busca para isolar os efeitos de volume e peso;
- o criterio exigiu recuperar o F1 de `pop` da referencia balanceada sem perder mais de 0.01 de F1 macro em relacao ao expandido padrao;
- foi confirmado que o teste e exatamente igual ao protocolo balanceado e que nao ha artistas compartilhados.

Comando:

```bash
python -m src.investigate_kaggle_pop
```

Principais resultados na validacao:

| Configuracao | Exemplos de treino | F1 macro | F1 de pop |
| --- | ---: | ---: | ---: |
| Balanceada de referencia | 15.372 | 0.5361 | 0.3725 |
| Completa, peso 1,0 | 59.382 | 0.5673 | 0.3247 |
| Completa, peso 1,25 | 59.382 | 0.5730 | 0.3705 |
| Completa, peso 1,5 | 59.382 | 0.5724 | 0.3799 |

O peso 1,5 foi selecionado pela regra definida antes da avaliacao do teste. Embora o peso 1,25 tenha o maior F1 macro de validacao, ficou ligeiramente abaixo do F1 de `pop` da referencia balanceada.

Resultado final no teste fixo:

| Configuracao | Acuracia | F1 macro | Precisao de pop | Recall de pop | F1 de pop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanceada | 0.5067 | 0.5048 | 0.3498 | 0.4071 | 0.3763 |
| Expandida, peso padrao | 0.5495 | 0.5460 | 0.3808 | 0.3142 | 0.3443 |
| Expandida, peso de pop 1,5 | 0.5504 | 0.5482 | 0.3740 | 0.3852 | 0.3795 |

Em relacao ao expandido padrao, o ajuste elevou o F1 de `pop` em 0.0352 e o F1 macro em 0.0022. O F1 de `romantico` caiu 0.0197, mostrando que parte do ganho desloca a fronteira entre essas classes. O total de erros caiu de 1.484 para 1.481; os pares mais frequentes passaram a ser `mpb`/`romantico` (99), `pop`/`romantico` (95) e `mpb`/`samba` (93).

Conclusao: limitar o volume reduziu o F1 macro de validacao e nao foi escolhido. O melhor compromisso foi manter todos os exemplos e reforcar moderadamente `pop`. Esse passa a ser o melhor resultado do experimento complementar Kaggle/Vagalume, mas nao altera a recomendacao principal baseada na UFMG.

Artefatos locais:

- `results/metrics/kaggle_pop_tuning_validation.csv`;
- `results/analysis/kaggle_pop_tuning_report.json`;
- `results/metrics/baseline_tfidf_logreg_kaggle_vagalume_pt_pop_tuned_metrics.json`;
- `results/analysis/relatorio_erros_baseline_tfidf_logreg_kaggle_vagalume_pt_pop_tuned.json`;
- `models/baseline_tfidf_logreg_kaggle_vagalume_pt_pop_tuned.joblib`.

## Execucao 17 - Fine-tuning Parcial do BERTimbau em CUDA

Data da execucao: 2026-07-20.

Objetivo: verificar se a adaptacao da ultima camada do BERTimbau ao dominio das letras melhora o F1 macro em relacao ao encoder totalmente congelado.

Ambiente e implementacao:

- a maquina possui uma NVIDIA GeForce GTX 1660 SUPER com 6 GB de VRAM, 16 GB de RAM e processador Ryzen 7 2700;
- a indisponibilidade anterior de CUDA era uma limitacao do ambiente Python ativo, e nao do hardware;
- foi criado o ambiente local `.venv-bert-cuda`, ignorado pelo Git, com PyTorch 2.12.1+cu126 e Transformers 5.14.1;
- `src.train_bertimbau` passou a aceitar precisao mista FP16, gradient checkpointing opcional, progresso periodico e metricas de pico de memoria CUDA;
- foram adicionados dois testes unitarios para a validacao das novas opcoes, elevando a suite para 20 testes.

Antes do treinamento completo, tres execucoes de fumaca confirmaram o funcionamento da GPU e compararam lotes 2, 8 e 32. O lote 32 com FP16 e sem gradient checkpointing foi o mais rapido e consumiu menos de 1 GB de memoria CUDA atribuida pelo PyTorch. O suporte a gradient checkpointing tambem foi validado com sucesso e ficou disponivel para configuracoes maiores.

Protocolo:

| Item | Valor |
| --- | --- |
| Base | principal balanceada, 13.320 letras |
| Divisao | treino 9.590; validacao 1.066; teste 2.664 |
| Modelo base | `neuralmind/bert-base-portuguese-cased` |
| Camadas treinaveis | ultima camada do encoder e classificador |
| Parametros treinaveis | 7.094.793 de 108.930.057 |
| Comprimento maximo | 128 subtokens |
| Lote | 32 |
| Otimizador | AdamW, taxa 2e-5 e weight decay 0.01 |
| Regularizacao | warmup 10%, clipping 1.0 e paciencia 2 |
| Precisao | FP16 |
| Dispositivo | CUDA |

Comando:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.train_bertimbau --experiment-name bertimbau_base_partial_1_cuda --epochs 5 --batch-size 32 --gradient-accumulation-steps 1 --max-len 128 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --trainable-encoder-layers 1 --mixed-precision fp16 --device cuda --log-every-steps 50
```

Historico de validacao:

| Epoca | F1 macro de validacao |
| ---: | ---: |
| 1 | 0.1905 |
| 2 | 0.1930 |
| 3 | 0.2311 |
| 4 | **0.2331** |
| 5 | 0.2292 |

Resultados no teste, apos restaurar a epoca 4:

| Configuracao | Acuracia | Precisao macro | Recall macro | F1 macro | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERTimbau congelado | 0.2301 | 0.2189 | 0.2301 | **0.2151** | 23,7 min |
| BERTimbau parcial, uma camada | **0.2485** | 0.2317 | **0.2485** | 0.2117 | 42,3 min |

O treinamento consumiu 2.537,2 segundos, ou 42,3 minutos, e o pico registrado foi de 0,671 GB alocados e 0,727 GB reservados pelo PyTorch. O diretorio do modelo ocupa 416,2 MB.

Interpretacao:

- a acuracia aumentou 0.0184, mas o F1 macro caiu 0.0034;
- `rap`, `pop`, `forro`, `samba` e `sertanejo` melhoraram, com os maiores ganhos em `rap` (+0.0531) e `pop` (+0.0464);
- `rock` perdeu 0.1354 de F1, alem de quedas em `mpb`, `romantico` e `gospel/religioso`;
- o ajuste parcial concentrou 751 das 2.664 previsoes em `rap`, prejudicando o equilibrio entre as classes;
- como F1 macro e a metrica principal, o resultado nao promove a configuracao parcial nem altera a recomendacao do TF-IDF;
- o experimento responde a questao de viabilidade local: o fine-tuning parcial e possivel na GTX 1660 SUPER, mas uma camada nao produziu ganho na metrica principal.

Artefatos locais:

- `models/bertimbau_base_partial_1_cuda/`;
- `results/metrics/bertimbau_base_partial_1_cuda_metrics.json`;
- `results/figures/training_history_bertimbau_base_partial_1_cuda.png`;
- `results/figures/confusion_matrix_bertimbau_base_partial_1_cuda.png`.

## Execucao 18 - Benchmark UFMG e Folds Congelados

Data da execucao: 2026-09-18.

Objetivo: preparar um benchmark unico para comparar Regressao Logistica, SVM, CNN, BiLSTM e
BERTimbau sob o mesmo teste externo e os mesmos cinco folds, alem de permitir a comparacao direta
entre divisao por musica e divisao por artista.

Fonte e auditoria:

- arquivo: `data/external/ufmg/treino_avaliacao.csv`;
- MD5: `792c15ff8160a221b4c13ebfe3f09f60`;
- 73.687 linhas lidas;
- 28.817 letras e 652 artistas depois da limpeza;
- 15.575 letras duplicadas com generos conflitantes removidas;
- nenhum artista restante associado a mais de um genero.

Protocolo congelado:

| Item | Valor |
| --- | --- |
| Limite por artista | 20 letras |
| Limite por genero | 800 letras, preservando todos os artistas |
| Benchmark final | 5.372 letras, 652 artistas e 9 generos |
| Teste externo | grupos de artista, 20% por genero e minimo de 5 artistas |
| Desenvolvimento | 4.273 letras e 523 artistas |
| Teste | 1.099 letras e 129 artistas |
| Folds por artista | 5, `StratifiedGroupKFold`, semente 42 |
| Folds por musica | 5, `StratifiedKFold`, semente 42 |

Distribuicao do teste externo:

| Genero | Letras | Artistas |
| --- | ---: | ---: |
| forro | 60 | 7 |
| gospel/religioso | 156 | 47 |
| mpb | 178 | 12 |
| pop | 67 | 7 |
| rap | 178 | 16 |
| rock | 161 | 16 |
| romantico | 98 | 8 |
| samba | 35 | 5 |
| sertanejo | 166 | 11 |

Comandos:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_prepare_ufmg_benchmark -v
.\.venv\Scripts\python.exe -m src.prepare_ufmg_benchmark
```

Validacoes:

- zero artistas compartilhados entre desenvolvimento e teste;
- zero artistas divididos entre folds do protocolo agrupado;
- todos os nove generos presentes em todos os folds;
- folds agrupados com 854 ou 855 letras e entre 102 e 108 artistas;
- 428 dos 523 artistas do desenvolvimento atravessam mais de um fold no protocolo por musica,
  comportamento esperado e que sera quantificado como possivel vazamento;
- quatro testes unitarios novos passaram;
- a suite completa passou com 25 testes;
- o manifesto nao contem a coluna `lyrics`.

Artefatos:

- benchmark local ignorado: `data/processed/ufmg_benchmark_cv5.csv`;
- manifesto versionavel: `docs/manifests/ufmg_benchmark_cv5.csv`;
- relatorio local: `results/analysis/ufmg_benchmark_cv5_report.json`;
- SHA-256 do manifesto:
  `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`;
- SHA-256 do benchmark local:
  `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`.

Conclusao: o benchmark e os dois protocolos de folds estao congelados. O teste permanece
reservado e ainda nao foi usado para treinar, escolher hiperparametros ou comparar modelos. O
proximo passo e adaptar os treinadores para consumirem os folds do manifesto e iniciar pelos
baselines classicos.

## Execucao 19 - Baselines nos Folds Fixos e Diagnostico de Vazamento

Data da execucao: 2026-09-18.

Objetivo: avaliar Regressao Logistica e SVM linear sob os mesmos cinco folds congelados e medir a
diferenca entre a divisao principal por artista e a divisao diagnostica por musica.

Hipotese: os folds por musica produziriam F1 macro maior porque letras de um mesmo artista podem
aparecer simultaneamente no treino e na validacao. Essa diferenca estimaria a inflacao associada
ao vazamento por artista.

Dados e isolamento do teste:

- benchmark: `data/processed/ufmg_benchmark_cv5.csv`;
- SHA-256 do benchmark:
  `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`;
- manifesto: `docs/manifests/ufmg_benchmark_cv5.csv`;
- SHA-256 do manifesto:
  `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`;
- desenvolvimento: 4.273 letras de 523 artistas;
- teste reservado: 1.099 letras de 129 artistas;
- entrada do modelo: somente `lyrics`;
- alvo: `genre`;
- `lyric_id`, `group_id`, `split`, `artist_fold` e `song_fold` foram usados somente para controle;
- o teste nao foi usado em ajuste, validacao, predicao ou calculo de metricas.

Distribuicao congelada usada nesta execucao:

| Genero | Desenvolvimento | Teste reservado |
| --- | ---: | ---: |
| forro | 219 | 60 |
| gospel/religioso | 644 | 156 |
| mpb | 622 | 178 |
| pop | 335 | 67 |
| rap | 622 | 178 |
| rock | 639 | 161 |
| romantico | 350 | 98 |
| samba | 230 | 35 |
| sertanejo | 612 | 166 |

Nao houve novo filtro nesta execucao. Permaneceram os limites definidos na Execucao 18: no
maximo 20 letras por artista e 800 por genero, preservando ao menos uma letra de cada artista.

Configuracao fixada antes da execucao:

| Item | Valor |
| --- | --- |
| Representacao | TF-IDF de palavras |
| N-gramas | 1 a 2 |
| `min_df` / `max_df` | 2 / 0.95 |
| Maximo de atributos | 50.000 |
| Sublinear TF | sim |
| Balanceamento | `class_weight="balanced"` |
| Regressao Logistica | `max_iter=1000` |
| SVM | `LinearSVC` |
| Epocas / early stopping | nao aplicavel aos baselines classicos |
| Folds | 5 fixos, por artista e por musica |
| Semente | 42 |
| Ajuste do TF-IDF | somente no treino de cada fold |
| Selecao | nenhuma configuracao escolhida pelo teste |

Comando:

```powershell
.\.venv\Scripts\python.exe -m src.train_fixed_cv_baselines --experiment-name ufmg_benchmark_cv5_baselines_v1 --classifiers logreg linearsvc --protocols artist song --folds 5 --random-state 42 --feature-set single --analyzer word --ngram-min 1 --ngram-max 2 --min-df 2 --max-df 0.95 --max-features 50000
```

F1 macro por fold:

| Modelo | Protocolo | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Media | Desvio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressao Logistica | artista | 0.2451 | 0.3064 | 0.2546 | 0.2832 | 0.2685 | 0.2715 | 0.0217 |
| Regressao Logistica | musica | 0.3319 | 0.3518 | 0.3215 | 0.3488 | 0.3495 | 0.3407 | 0.0119 |
| SVM linear | artista | 0.2269 | 0.2799 | 0.2436 | 0.2534 | 0.2538 | 0.2515 | 0.0172 |
| SVM linear | musica | 0.3012 | 0.3297 | 0.3141 | 0.3323 | 0.3458 | 0.3246 | 0.0154 |

Resultados consolidados no desenvolvimento:

| Modelo | Protocolo | Acuracia media | F1 OOF | Treino total | Latencia/ex. | 5 modelos | Pico Python |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressao Logistica | artista | 0.3077 | 0.2721 | 28,48 s | 1,223 ms | 17,52 MiB | 110,74 MiB |
| Regressao Logistica | musica | 0.3705 | 0.3409 | 28,05 s | 1,220 ms | 17,41 MiB | 107,16 MiB |
| SVM linear | artista | 0.2986 | 0.2529 | 21,54 s | 1,184 ms | 17,52 MiB | 47,97 MiB |
| SVM linear | musica | 0.3590 | 0.3259 | 21,62 s | 1,199 ms | 17,41 MiB | 46,94 MiB |

Comparacao direta do vazamento:

| Modelo | F1 por artista | F1 por musica | Delta musica - artista |
| --- | ---: | ---: | ---: |
| Regressao Logistica | 0.2715 | 0.3407 | **+0.0692** |
| SVM linear | 0.2515 | 0.3246 | **+0.0731** |

Ambiente:

- Windows 11;
- Python 3.13.0;
- scikit-learn 1.9.0, pandas 3.0.3, NumPy 2.5.1 e joblib 1.5.3;
- AMD Ryzen 7 2700, 8 nucleos e 16 processadores logicos;
- 15,91 GB de RAM;
- execucao em CPU; a GTX 1660 SUPER nao foi usada.

Artefatos locais:

- 20 checkpoints em `models/fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/`;
- 20 JSONs por fold, quatro resumos e o relatorio consolidado em
  `results/metrics/fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/`;
- quatro CSVs OOF em
  `results/predictions/fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/`;
- quatro matrizes de confusao OOF em
  `results/figures/fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/`;
- tamanho total dos checkpoints: 69,87 MB.

Validacoes e limitacoes:

- cada CSV OOF contem exatamente 4.273 `lyric_id` unicos;
- nenhum `lyric_id` do teste aparece nas predicoes;
- o protocolo por artista tem zero grupos compartilhados entre treino e validacao;
- as probabilidades da Regressao Logistica somam 1 para cada exemplo;
- o SVM salva escores brutos de decisao, nao probabilidades calibradas;
- o desvio informado usa `ddof=0`, mantendo o criterio dos experimentos anteriores;
- o pico de memoria usa `tracemalloc` e pode nao representar toda a memoria nativa de NumPy e
  scikit-learn;
- a suite completa passou com 29 testes, incluindo quatro testes novos do protocolo fixo;
- os resultados medem validacao cruzada no desenvolvimento, nao desempenho no teste externo;

Interpretacao: os dois classificadores sustentaram a hipotese. A divisao por musica elevou o F1
macro medio em aproximadamente sete pontos percentuais, apesar de manter textos diferentes em
treino e validacao. O ganho e evidencia compativel com reconhecimento indireto do estilo lexical
dos artistas ja vistos, embora outras diferencas entre as particoes tambem possam contribuir, e
nao deve ser apresentado como melhor generalizacao. A Regressao Logistica permanece superior ao
SVM nos dois protocolos, mas a recomendacao final continua pendente ate que CNN, BiLSTM e
BERTimbau sejam avaliados nos mesmos folds e o protocolo seja congelado para o teste.

## Execucao 20 - CNN e BiLSTM nos Folds Fixos

Data da execucao: 2026-09-20.

Objetivo: executar CNN, BiLSTM com embeddings aleatorios e BiLSTM com GloVe nos mesmos cinco folds
por artista da Execucao 18, preservando o teste externo e produzindo checkpoints e probabilidades
OOF para a comparacao comum.

Hipotese: as configuracoes historicas poderiam perder F1 macro no benchmark desbalanceado porque
a funcao de perda sem pesos favoreceria as classes maiores. Pesos inversamente proporcionais a
frequencia, calculados somente no treino de cada fold, deveriam recuperar classes minoritarias
sem introduzir informacao da validacao ou do teste.

Implementacao:

- criado `src/train_fixed_cv_neural.py`, executor comum para CNN e BiLSTM;
- reutilizada a validacao por hash e conteudo do CSV local contra o manifesto congelado;
- vocabulario e pesos de classe ajustados separadamente no treino de cada fold;
- entrada restrita a `lyrics`, com `genre` como alvo;
- `lyric_id`, `group_id`, `split`, `artist_fold` e `song_fold` usados somente para controle;
- checkpoints, vocabularios, rotulos, historicos, metricas por fold, probabilidades OOF e matrizes
  de confusao salvos sem sobrescrever experimentos anteriores;
- adicionado suporte a piloto por `--fold-indices`, pesos com `--class-weighting balanced` e
  selecao de epoca por F1 macro com `--monitor-f1-for-all`;
- configurado backend nao interativo do Matplotlib em `src/neural_models.py`;
- adicionados testes em `tests/test_train_fixed_cv_neural.py`.

Dados e isolamento:

| Item | Valor |
| --- | --- |
| Benchmark | `data/processed/ufmg_benchmark_cv5.csv` |
| SHA-256 do benchmark | `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e` |
| Manifesto | `docs/manifests/ufmg_benchmark_cv5.csv` |
| SHA-256 do manifesto | `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be` |
| Desenvolvimento | 4.273 letras, 523 artistas |
| Teste reservado | 1.099 letras, 129 artistas |
| Folds | cinco `artist_fold` congelados |
| Semente | 42 |
| Sobreposicao de artistas | zero em todos os folds |
| Teste avaliado | nao |

Distribuicao mantida, sem novo filtro nesta execucao:

| Genero | Desenvolvimento | Teste reservado |
| --- | ---: | ---: |
| forro | 219 | 60 |
| gospel/religioso | 644 | 156 |
| mpb | 622 | 178 |
| pop | 335 | 67 |
| rap | 622 | 178 |
| rock | 639 | 161 |
| romantico | 350 | 98 |
| samba | 230 | 35 |
| sertanejo | 612 | 166 |

Configuracoes fixadas a partir dos experimentos historicos:

| Item | CNN | BiLSTM aleatoria | BiLSTM com GloVe |
| --- | --- | --- | --- |
| Referencia | Execucao 06 | Execucao 07 | Execucao 09 |
| Epocas maximas | 8 | 8 | 10 |
| Lote | 128 | 128 | 128 |
| Vocabulario maximo | 30.000 | 30.000 | 30.000 |
| Comprimento maximo | 300 tokens | 300 tokens | 300 tokens |
| Dimensao do embedding | 128 | 128 | 100 |
| Unidades ocultas | 96 | 96 por direcao | 64 por direcao |
| Dropout | 0,5 | 0,5 | 0,6 |
| Taxa de aprendizado | 0,001 | 0,001 | 0,001 |
| `weight_decay` | 0,01 | 0,01 | 0,02 |
| `label_smoothing` | 0 | 0 | 0,05 |
| `gradient_clip` | nao | nao | 1,0 |
| Paciencia | 2 | 2 | 3 |
| Parametros treinaveis | 2.843.081 | 2.868.041 | 2.189.853 |

Na rodada ponderada, o monitor efetivo foi `valid_f1_macro` para os tres modelos. O peso da classe
`c` foi calculado por `n_treino / (9 * n_c_treino)` dentro de cada fold. Os valores exatos foram
persistidos nos JSONs por fold. O vocabulario efetivo variou de 21.037 a 22.266 termos; a cobertura
do GloVe NILC variou de 71,08% a 71,59%, e seus embeddings permaneceram treinaveis.

Comandos executados:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_train_fixed_cv_neural -v
.\.venv-bert-cuda\Scripts\python.exe -m unittest tests.test_train_fixed_cv_neural -v

.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_neural --experiment-name ufmg_benchmark_cv5_neural_pilot_fold0_v1 --configurations cnn bilstm_random bilstm_glove --folds 5 --fold-indices 0 --random-state 42 --device cuda
.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_neural --experiment-name ufmg_benchmark_cv5_neural_v1 --configurations cnn bilstm_random bilstm_glove --folds 5 --random-state 42 --device cuda

.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_neural --experiment-name ufmg_benchmark_cv5_neural_balanced_pilot_fold0_v1 --configurations cnn bilstm_random bilstm_glove --folds 5 --fold-indices 0 --random-state 42 --device cuda --class-weighting balanced --monitor-f1-for-all
.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_neural --experiment-name ufmg_benchmark_cv5_neural_balanced_v1 --configurations cnn bilstm_random bilstm_glove --folds 5 --random-state 42 --device cuda --class-weighting balanced --monitor-f1-for-all

.\.venv-bert-cuda\Scripts\python.exe -m unittest discover -s tests -v
```

Pilotos no fold 0:

| Modelo | F1 sem pesos | F1 com pesos |
| --- | ---: | ---: |
| CNN | 0,1586 | 0,1690 |
| BiLSTM aleatoria | 0,1584 | 0,2090 |
| BiLSTM com GloVe | 0,1960 | 0,2021 |

O piloto sem pesos levou 100,64 s e o ponderado, 131,02 s. Ambos passaram pelas verificacoes de
isolamento e justificaram a continuidade para os cinco folds.

F1 macro por fold sem pesos de classe, mantido como diagnostico:

| Modelo | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Media | Desvio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0,1586 | 0,1900 | 0,2012 | 0,1699 | 0,1872 | 0,1814 | 0,0152 |
| BiLSTM aleatoria | 0,1584 | 0,1685 | 0,1625 | 0,1478 | 0,1618 | 0,1598 | 0,0068 |
| BiLSTM com GloVe | 0,1960 | 0,1812 | 0,1794 | 0,2046 | 0,1560 | 0,1834 | 0,0166 |

F1 macro por fold com pesos balanceados e selecao por F1 macro:

| Modelo | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Media | Desvio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0,1690 | 0,1829 | 0,2081 | 0,1634 | 0,1976 | 0,1842 | 0,0168 |
| BiLSTM aleatoria | 0,2090 | 0,1850 | 0,1882 | 0,1968 | 0,1848 | **0,1928** | 0,0092 |
| BiLSTM com GloVe | 0,2021 | 0,1535 | 0,1958 | 0,2129 | 0,1849 | 0,1898 | 0,0203 |

Resultados consolidados da rodada ponderada:

| Modelo | Acuracia media | F1 OOF | Delta de F1 medio | Treino total | Latencia/ex. | 5 modelos | VRAM reservada |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0,2408 | 0,2004 | +0,0028 | 32,75 s | 0,124 ms | 57,96 MiB | 230 MiB |
| BiLSTM aleatoria | 0,2176 | 0,1949 | **+0,0330** | 215,88 s | 0,577 ms | 58,44 MiB | 552 MiB |
| BiLSTM com GloVe | 0,2080 | 0,1946 | +0,0064 | 272,29 s | 0,713 ms | 45,20 MiB | 378 MiB |

O delta compara a media ponderada com a media da rodada sem pesos. O tempo de parede da execucao
completa sem pesos foi 434,23 s; a ponderada levou 631,99 s. O menor uso de acuracia da rodada
ponderada e esperado: o objetivo deixou de favorecer as classes majoritarias e permaneceu alinhado
ao F1 macro definido como metrica primaria.

F1 OOF por classe e quantidade de previsoes na rodada ponderada:

| Genero | CNN F1 / prev. | BiLSTM aleatoria F1 / prev. | BiLSTM GloVe F1 / prev. |
| --- | ---: | ---: | ---: |
| forro | 0,1592 / 535 | 0,1176 / 376 | 0,1659 / 408 |
| gospel/religioso | 0,3227 / 608 | 0,2926 / 648 | 0,2436 / 489 |
| mpb | 0,2571 / 607 | 0,2142 / 433 | 0,2076 / 582 |
| pop | 0,0665 / 116 | 0,1165 / 403 | 0,1279 / 494 |
| rap | 0,3059 / 790 | 0,2293 / 442 | 0,2234 / 542 |
| rock | 0,1603 / 284 | 0,2568 / 646 | 0,2401 / 594 |
| romantico | 0,0762 / 201 | 0,0890 / 302 | 0,1230 / 268 |
| samba | 0,0815 / 359 | 0,1142 / 418 | 0,1267 / 370 |
| sertanejo | 0,3740 / 773 | 0,3237 / 605 | 0,2935 / 526 |

Na rodada sem pesos, a CNN nao previu nenhuma letra como `samba`; as tres redes produziram apenas
7, 5 e 55 previsoes de `forro`, respectivamente, e 11, 34 e 65 de `pop`. A ponderacao fez os tres
modelos preverem todas as nove classes e explica a melhora do F1 macro, embora varias classes
continuem com desempenho baixo.

Epocas treinadas / melhor epoca na rodada ponderada:

| Modelo | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | --- | --- | --- | --- | --- |
| CNN | 5 / 3 | 4 / 2 | 8 / 6 | 4 / 2 | 7 / 5 |
| BiLSTM aleatoria | 8 / 8 | 8 / 8 | 8 / 7 | 7 / 5 | 8 / 8 |
| BiLSTM com GloVe | 9 / 6 | 4 / 1 | 10 / 7 | 10 / 9 | 10 / 7 |

Ambiente:

- Windows 11 e Python 3.13.0;
- AMD Ryzen 7 2700, 16 processadores logicos e 15,91 GB de RAM;
- NVIDIA GeForce GTX 1660 SUPER com 6 GB de VRAM;
- PyTorch 2.12.1+cu126 e CUDA 12.6;
- pandas 3.0.3, NumPy 2.5.1, scikit-learn 1.9.0, Matplotlib 3.11.1,
  huggingface-hub 1.24.0 e safetensors 0.8.0;
- o GloVe publico foi obtido do repositorio `nilc-nlp/glove-100d`; o aviso de requisicao nao
  autenticada do Hugging Face Hub nao afetou a execucao e nenhum token foi registrado.

Artefatos da rodada ponderada:

- 15 checkpoints, 15 vocabularios, 15 arquivos de rotulos e um manifesto do experimento em
  `models/fixed_cv_neural/ufmg_benchmark_cv5_neural_balanced_v1/`, totalizando 161,61 MiB;
- 15 JSONs por fold, tres resumos, comparacao e relatorio consolidado em
  `results/metrics/fixed_cv_neural/ufmg_benchmark_cv5_neural_balanced_v1/`;
- tres CSVs OOF com probabilidades em
  `results/predictions/fixed_cv_neural/ufmg_benchmark_cv5_neural_balanced_v1/`;
- 15 historicos de treinamento e tres matrizes de confusao OOF em
  `results/figures/fixed_cv_neural/ufmg_benchmark_cv5_neural_balanced_v1/`;
- pilotos e rodada sem pesos preservados sob seus respectivos nomes de experimento;
- todos esses artefatos volumosos permanecem ignorados pelo Git.

Validacoes:

- cada CSV OOF completo contem 4.273 `lyric_id` unicos, distribuidos pelos cinco folds;
- nenhum identificador do teste aparece nas predicoes OOF;
- zero artistas compartilhados entre treino e validacao em todos os 15 treinamentos;
- as nove probabilidades somam 1, com erro maximo de `1,47e-7`;
- o teste externo permaneceu fora do treinamento, early stopping, selecao e predicao;
- os testes especificos passaram no ambiente base e no ambiente CUDA;
- a suite completa passou com 32 testes em 22,05 s;

Limitacoes e decisao:

- a rodada sem pesos revelou colapso para classes minoritarias; ela foi mantida como resultado
  exploratorio, sem ser apagada;
- a escolha de pesos balanceados ocorreu usando apenas os folds de desenvolvimento. Portanto, a
  media de validacao ponderada participa da selecao metodologica e nao deve ser confundida com uma
  estimativa final intocada;
- como o teste externo continua fechado, ele ainda pode cumprir essa funcao depois que todas as
  configuracoes, inclusive BERTimbau, forem congeladas;
- a configuracao neural congelada para a proxima comparacao usa pesos balanceados e selecao por
  F1 macro para os tres modelos;
- entre as redes desta execucao, a BiLSTM aleatoria teve a maior media por fold, 0,1928, enquanto
  a CNN teve o maior F1 OOF, 0,2004. Essa diferenca nao autoriza escolher pelo teste nem declarar
  um modelo final antes do BERTimbau;
- a Regressao Logistica da Execucao 19 permanece superior, com F1 macro medio de 0,2715 sob os
  mesmos folds por artista.

Conclusao: CNN e BiLSTM agora cumprem o protocolo comparavel de cinco folds, com isolamento por
artista, configuracao registrada, probabilidades OOF e checkpoints reproduziveis. O proximo passo
metodologico e adaptar o BERTimbau congelado e parcial ao mesmo executor e aos mesmos folds. O
piloto de fine-tuning completo deve ocorrer somente depois que esse caminho comum estiver
validado em um fold.

## Execucao 21 - Piloto do BERTimbau Congelado no Fold Fixo

Data da execucao: 2026-09-20.

Objetivo: adaptar o BERTimbau com encoder congelado ao benchmark e ao manifesto comuns, validar
todo o caminho em um fold por artista e estimar tempo, memoria e armazenamento antes dos cinco
folds. O teste externo deveria permanecer completamente fora da tokenizacao, do cache, do treino,
da selecao e da predicao.

Hipotese: o encoder congelado caberia com folga na GTX 1660 SUPER e seu cache poderia ser
compartilhado com seguranca entre os folds, pois a representacao pre-treinada nao e ajustada e nao
usa os rotulos. Pesos calculados apenas no treino deveriam evitar o colapso das classes
minoritarias observado nas redes sem ponderacao da Execucao 20.

Implementacao:

- criado `src/train_fixed_cv_bertimbau.py`, separado do treinador historico que cria uma divisao
  aleatoria e avalia teste automaticamente;
- validacao do benchmark local contra o manifesto congelado antes de carregar o modelo;
- tokenizacao e extracao de vetores restritas as 4.273 letras de `development`;
- cache compartilhavel entre folds contendo IDs tokenizados, mascaras e vetores congelados, sem
  letras em texto e sem qualquer linha do teste;
- pesos de classe calculados somente na particao de treino do fold;
- selecao da epoca exclusivamente por F1 macro da validacao;
- avaliacao OOF de ponta a ponta, passando novamente pelo encoder e pela cabeca selecionada;
- checkpoint contendo apenas os 6.921 parametros da cabeca, junto da referencia e revisao exata
  do modelo-base;
- probabilidades, metricas por classe, historico, matriz de confusao, tempos e memoria salvos;
- adicionado `tests/test_train_fixed_cv_bertimbau.py` com Transformer sintetico e auditoria de
  isolamento, cache, grupos e probabilidades.

Dados e protocolo:

| Item | Valor |
| --- | --- |
| Benchmark | `data/processed/ufmg_benchmark_cv5.csv` |
| SHA-256 do benchmark | `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e` |
| Manifesto | `docs/manifests/ufmg_benchmark_cv5.csv` |
| SHA-256 do manifesto | `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be` |
| Desenvolvimento | 4.273 letras, 523 artistas |
| Teste reservado | 1.099 letras, 129 artistas |
| Fold piloto | `artist_fold=0` |
| Treino do fold | 3.419 letras, 421 artistas |
| Validacao do fold | 854 letras, 102 artistas |
| Sobreposicao de artistas | zero |
| Semente | 42 |
| Teste avaliado | nao |

Nao houve novo filtro nem mudanca nas distribuicoes da Execucao 20. A entrada do modelo foi
somente `lyrics`; `genre` foi o alvo; identificadores, artista anonimizado e colunas de fold foram
usados apenas para controle.

Configuracao:

| Item | Valor |
| --- | --- |
| Modelo-base | `neuralmind/bert-base-portuguese-cased` |
| Revisao | `94d69c95f98f7d5b2a8700c420230ae10def0baa` |
| Encoder | 12 camadas congeladas |
| Parametros totais / treinaveis | 108.930.057 / 6.921 |
| Comprimento maximo | 128 subtokens |
| Lote do encoder | 32 |
| Lote da cabeca | 256 |
| Precisao do encoder e inferencia | FP16 |
| Precisao do treino da cabeca | FP32 |
| Epocas maximas / paciencia | 20 / 4 |
| Taxa de aprendizado | 0,001 |
| `weight_decay` | 0,01 |
| Aquecimento | 10% dos passos |
| Corte de gradiente | 1,0 |
| Perda | entropia cruzada com pesos balanceados |
| Criterio de selecao | F1 macro da validacao |

Comandos:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_train_fixed_cv_bertimbau -v
.\.venv-bert-cuda\Scripts\python.exe -m unittest tests.test_train_fixed_cv_bertimbau -v

.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_bertimbau --experiment-name ufmg_benchmark_cv5_bertimbau_frozen_balanced_pilot_fold0_v1 --folds 5 --fold-indices 0 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --encoder-batch-size 32 --classifier-batch-size 256 --epochs 20 --learning-rate 0.001 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 4 --class-weighting balanced

.\.venv-bert-cuda\Scripts\python.exe -m unittest discover -s tests -v
```

Resultado principal:

| Metrica | Valor |
| --- | ---: |
| Acuracia | 0,2155 |
| Precisao macro | 0,2256 |
| Recall macro | 0,2092 |
| F1 macro | **0,2015** |
| Melhor epoca | 11 |
| Epocas treinadas | 15 |

Metricas por genero:

| Genero | Precisao | Recall | F1 | Suporte | Previsoes |
| --- | ---: | ---: | ---: | ---: | ---: |
| forro | 0,1574 | 0,3864 | 0,2237 | 44 | 108 |
| gospel/religioso | 0,2683 | 0,2558 | 0,2619 | 129 | 123 |
| mpb | 0,2593 | 0,2258 | 0,2414 | 124 | 108 |
| pop | 0,2083 | 0,0746 | 0,1099 | 67 | 24 |
| rap | 0,3651 | 0,1855 | 0,2460 | 124 | 63 |
| rock | 0,2400 | 0,2362 | 0,2381 | 127 | 125 |
| romantico | 0,0945 | 0,1714 | 0,1218 | 70 | 127 |
| samba | 0,0421 | 0,0870 | 0,0567 | 46 | 95 |
| sertanejo | 0,3951 | 0,2602 | 0,3137 | 123 | 81 |

O modelo previu todas as nove classes. `samba` e `pop` permaneceram as mais dificeis, enquanto
`sertanejo`, `gospel/religioso`, `rap` e `mpb` tiveram os maiores F1. No mesmo fold, o resultado
ficou acima da CNN ponderada, 0,1690, praticamente empatado com a BiLSTM GloVe, 0,2021, e abaixo
da BiLSTM aleatoria, 0,2090. Essa comparacao de um fold e apenas diagnostica.

Tempo e recursos:

| Etapa | Valor |
| --- | ---: |
| Carregamento do modelo | 14,44 s |
| Tokenizacao de `development` | 3,29 s |
| Extracao de 4.273 vetores | 232,38 s |
| Treino da cabeca | 7,84 s |
| Inferencia OOF de ponta a ponta | 47,22 s |
| Latencia de ponta a ponta | 55,29 ms por letra |
| Tempo total de parede | 308,05 s, ou 5,13 min |
| Pico CUDA alocado na extracao | 527,52 MiB |
| Pico CUDA reservado na extracao | 616 MiB |
| Pico CUDA reservado no fold | 604 MiB |
| Cache local | 20,87 MiB |
| Checkpoint da cabeca | 29,25 KiB |
| Diretorio completo do modelo piloto | 21,55 MiB |

Ambiente:

- Windows 11 e Python 3.13.0;
- AMD Ryzen 7 2700, 16 processadores logicos e 15,91 GB de RAM;
- NVIDIA GeForce GTX 1660 SUPER com 6 GB de VRAM;
- PyTorch 2.12.1+cu126, CUDA 12.6 e Transformers 5.14.1;
- modelo publico obtido do Hugging Face Hub sem autenticacao; nenhum token foi salvo;
- o relatorio de carregamento marcou a cabeca como nova e pesos de pre-treinamento como
  inesperados, comportamento normal ao transformar o checkpoint de pre-treinamento em um
  classificador de nove classes.

Artefatos locais:

- cache, metadados, tokenizer, configuracao e checkpoint em
  `models/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_pilot_fold0_v1/`;
- JSON do fold, resumo, comparacao e relatorio em
  `results/metrics/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_pilot_fold0_v1/`;
- probabilidades OOF em
  `results/predictions/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_pilot_fold0_v1/`;
- historico e matriz de confusao em
  `results/figures/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_pilot_fold0_v1/`;
- todos os artefatos acima permanecem ignorados pelo Git.

Validacoes:

- cache com exatamente 4.273 linhas de desenvolvimento e zero linhas de teste;
- CSV OOF com 854 `lyric_id` unicos, 102 grupos e nove colunas de probabilidade;
- zero identificadores do teste nas predicoes;
- zero artistas compartilhados entre treino e validacao;
- probabilidades somando 1, com erro maximo de `1,19e-7`;
- hash do benchmark e do manifesto conferidos antes do treinamento;
- teste sintetico passou no ambiente CUDA e foi ignorado corretamente no ambiente sem
  Transformers;
- suite completa passou com 34 testes em 25,12 s;
- teste final externo nao tokenizado nem avaliado;

Limitacoes e decisao:

- um unico fold nao estima media nem dispersao; o resultado nao substitui os cinco folds;
- o cache usa todo o desenvolvimento, mas o encoder e o tokenizer sao pre-treinados, congelados e
  independentes dos rotulos. Apenas a cabeca e os pesos de classe sao ajustados dentro do treino;
- o checkpoint pequeno depende do modelo-base na revisao registrada e nao e autonomo sem esse
  modelo no cache local ou no Hub;
- as probabilidades OOF foram medidas de ponta a ponta em FP16, enquanto a cabeca foi treinada em
  FP32 sobre vetores previamente extraidos em FP16;
- o uso de VRAM confirma que o encoder congelado e plenamente viavel na maquina local;
- a configuracao do piloto fica fixada para os demais folds, sem consultar o teste externo.

Conclusao: a integracao do BERTimbau congelado com o protocolo comum foi validada. O proximo passo
e executar os cinco folds com a mesma configuracao, calcular media e desvio e preservar as cinco
cabecas para o futuro soft voting. Depois disso, o executor deve ser ampliado para o ajuste parcial
de uma camada.

## Execucao 22 - BERTimbau Congelado nos Cinco Folds Fixos

Data da execucao: 2026-09-21.

Objetivo: completar a validacao cruzada do BERTimbau congelado nos mesmos cinco folds por artista
usados por Regressao Logistica, SVM, CNN e BiLSTM. A configuracao foi mantida igual a do piloto da
Execucao 21; nao houve ajuste em resposta ao F1 do fold 0 nem acesso ao teste externo.

Hipotese: o encoder pre-treinado e congelado produziria F1 macro medio superior ao das redes
CNN/BiLSTM treinadas na base UFMG menor, embora sem garantia de superar o TF-IDF. O cache do
desenvolvimento, independente de rotulos, seria reutilizado entre os cinco folds dentro desta
execucao.

Fonte, filtros e divisao:

| Item | Valor |
| --- | --- |
| Fonte | UFMG estrita, preparada na Execucao 18 |
| Benchmark local | `data/processed/ufmg_benchmark_cv5.csv` |
| SHA-256 do benchmark | `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e` |
| Manifesto | `docs/manifests/ufmg_benchmark_cv5.csv` |
| SHA-256 do manifesto | `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be` |
| Amostras / artistas | 5.372 / 652 |
| Desenvolvimento | 4.273 letras de 523 artistas |
| Teste reservado | 1.099 letras de 129 artistas |
| Folds | `artist_fold` 0 a 4, `StratifiedGroupKFold` congelado |
| Semente | 42 |
| Novos filtros | nenhum; limites de 20 letras por artista e 800 por genero da Execucao 18 |

A distribuicao por genero continua a tabela da Execucao 20: desenvolvimento
`219/644/622/335/622/639/350/230/612` e teste `60/156/178/67/178/161/98/35/166`, na ordem
forro, gospel/religioso, mpb, pop, rap, rock, romantico, samba e sertanejo. A entrada do modelo
foi exclusivamente `lyrics`; `genre` foi o alvo. `lyric_id`, `group_id`, `split`, `artist_fold` e
`song_fold` foram usados apenas para auditoria e divisao, nunca como atributos.

Configuracao mantida do piloto:

| Item | Valor |
| --- | --- |
| Modelo-base | `neuralmind/bert-base-portuguese-cased` |
| Revisao carregada | `94d69c95f98f7d5b2a8700c420230ae10def0baa` |
| Encoder | todas as 12 camadas congeladas |
| Parametros totais / treinaveis | 108.930.057 / 6.921 |
| Comprimento maximo | 128 subtokens |
| Lote da extracao / inferencia | 32 |
| Lote do classificador | 256 |
| Precisao | FP16 no encoder e na inferencia; FP32 no classificador em treino |
| Epocas maximas / paciencia | 20 / 4 |
| Taxa de aprendizado | 0,001 |
| `weight_decay` / aquecimento | 0,01 / 10% dos passos |
| Corte de gradiente | 1,0 |
| Perda | entropia cruzada com peso `n_treino / (9 * n_classe)` por fold |
| Selecao | melhor F1 macro na validacao de cada fold |
| Desvio informado | populacional, `ddof=0` |

Comando exato:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau --experiment-name ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1 --folds 5 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --encoder-batch-size 32 --classifier-batch-size 256 --epochs 20 --learning-rate 0.001 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 4 --class-weighting balanced
```

F1 macro e acuracia de validacao de ponta a ponta, sempre na melhor epoca escolhida pelo F1 da
cabeca sobre o cache:

| Fold | Letras de treino / validacao | Artistas de treino / validacao | Melhor epoca / treinadas | F1 macro | Acuracia |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.419 / 854 | 421 / 102 | 11 / 15 | 0,2015 | 0,2155 |
| 1 | 3.418 / 855 | 419 / 104 | 20 / 20 | 0,2477 | 0,2854 |
| 2 | 3.418 / 855 | 415 / 108 | 6 / 10 | 0,2179 | 0,2491 |
| 3 | 3.418 / 855 | 418 / 105 | 7 / 11 | 0,2048 | 0,2316 |
| 4 | 3.419 / 854 | 419 / 104 | 12 / 16 | 0,2328 | 0,2518 |
| Media +/- desvio | - | - | - | **0,2209 +/- 0,0174** | 0,2467 +/- 0,0234 |

No desenvolvimento inteiro, as predicoes OOF consolidadas resultaram em F1 macro `0,2230` e
acuracia `0,2467`. A media dos cinco F1 nao e numericamente igual ao F1 calculado sobre as 4.273
previsoes agrupadas, pois este ultimo agrega os suportes e erros de todas as particoes antes do
calculo.

Metricas OOF por genero:

| Genero | Precisao | Recall | F1 | Suporte | Previsoes |
| --- | ---: | ---: | ---: | ---: | ---: |
| forro | 0,1426 | 0,4201 | 0,2130 | 219 | 645 |
| gospel/religioso | 0,3956 | 0,3354 | 0,3630 | 644 | 546 |
| mpb | 0,2721 | 0,2572 | 0,2645 | 622 | 588 |
| pop | 0,1250 | 0,0866 | 0,1023 | 335 | 232 |
| rap | 0,2692 | 0,2138 | 0,2384 | 622 | 494 |
| rock | 0,2569 | 0,2050 | 0,2280 | 639 | 510 |
| romantico | 0,0964 | 0,0914 | 0,0938 | 350 | 332 |
| samba | 0,0760 | 0,1348 | 0,0972 | 230 | 408 |
| sertanejo | 0,4440 | 0,3758 | 0,4071 | 612 | 518 |

O classificador previu todas as nove classes. `pop`, `romantico` e `samba` ainda tiveram F1 abaixo
de 0,11. `forro` teve recall 0,4201, mas apenas precisao 0,1426, indicando excesso de previsoes
dessa classe. Os resultados negativos foram preservados.

Comparacao sob os mesmos cinco folds por artista:

| Modelo | F1 macro medio | Desvio |
| --- | ---: | ---: |
| Regressao Logistica TF-IDF | 0,2715 | 0,0217 |
| SVM linear TF-IDF | 0,2515 | 0,0172 |
| BERTimbau congelado ponderado | 0,2209 | 0,0174 |
| BiLSTM aleatoria ponderada | 0,1928 | 0,0092 |
| BiLSTM GloVe ponderada | 0,1898 | 0,0203 |
| CNN ponderada | 0,1842 | 0,0168 |

O BERTimbau congelado superou as redes CNN/BiLSTM nesta validacao, mas nao os baselines classicos.
Nao ha inferencia de superioridade no teste final, que segue fechado. A classificacao historica da
base de 13.320 letras continua sendo um experimento diferente, nao uma linha dessa tabela.

Tempo, memoria e artefatos:

| Item | Valor |
| --- | ---: |
| Carregamento do modelo | 13,71 s |
| Tokenizacao de desenvolvimento | 2,33 s |
| Extracao unica de 4.273 vetores | 179,21 s |
| Treino das cinco cabecas | 27,07 s |
| Inferencia OOF de ponta a ponta | 182,74 s; aproximadamente 42,77 ms por letra |
| Tempo de parede | 409,86 s, ou 6,83 min |
| Pico CUDA alocado / reservado na extracao | 527,52 / 616 MiB |
| Pico CUDA reservado por fold | 604 MiB |
| Cache de desenvolvimento | 20,87 MiB, sem teste |
| Cinco checkpoints de cabeca | 149.745 bytes no total |
| Diretorio local de modelos/cache/configuracao | 22.715.124 bytes |

Os tempos de inferencia incluem encoder e cabeca sobre a validacao de cada fold; nao sao apenas o
tempo da cabeca no cache. O tamanho de diretorio nao inclui os pesos do modelo-base armazenados no
cache global do Hugging Face, dos quais os checkpoints pequenos dependem.

Ambiente: Windows 11, Python 3.13.0, AMD Ryzen 7 2700 (16 processadores logicos), 15,91 GB de
RAM, NVIDIA GeForce GTX 1660 SUPER (6 GB), PyTorch 2.12.1+cu126, CUDA 12.6, Transformers
5.14.1, scikit-learn 1.9.0, NumPy 2.5.1, pandas 3.0.3, Matplotlib 3.11.1, huggingface-hub
1.24.0 e safetensors 0.8.0. Nao houve uso de token do Hub. A revisao exata carregada esta salva
no relatorio e em cada checkpoint, embora a CLI desta rodada tenha informado o nome do modelo sem
fixar explicitamente o commit remoto.

Saidas locais ignoradas pelo Git:

- `models/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1/`: cache de vetores,
  tokenizador/configuracao, metadados e cinco checkpoints de cabeca;
- `results/metrics/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1/`: cinco
  JSONs por fold, resumo, comparacao e relatorio consolidado;
- `results/predictions/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1/`:
  CSV OOF com probabilidades;
- `results/figures/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1/`:
  cinco historicos e matriz de confusao OOF.

Auditoria:

- CSV OOF com 4.273 linhas e 4.273 `lyric_id` unicos, distribuido pelos folds 0 a 4;
- zero IDs do teste, zero divergencias de fold ou `group_id` contra o manifesto;
- zero artistas sobrepostos entre treino e validacao em todos os folds;
- nove colunas de probabilidade, com erro maximo de soma de `1,27e-7`;
- cache com 4.273 linhas de desenvolvimento, zero linhas de teste e hash de sequencia dos IDs;
- `test_evaluated=false` no relatorio e em todos os resumos;
- nenhum novo filtro, ajuste de configuracao ou selecao por teste;
- `python -m unittest discover -s tests -v` no ambiente CUDA: 34 testes passaram;
- `git diff --check`: sem erros; apenas aviso de conversao LF/CRLF do Git no Windows;

Limitacoes e decisao: o encoder congelado permite compartilhar vetores entre folds sem ajustar
representacoes aos rotulos de validacao, mas a cabeca e os pesos sao treinados dentro do fold. O
F1 usado para escolher epocas e calculado na cabeca sobre o cache em FP32; o F1 reportado vem da
inferencia completa em FP16, produzindo diferencas numericas pequenas. As probabilidades softmax
ainda nao foram calibradas e nao devem ser tratadas automaticamente como confianca interpretavel.
O protocolo principal permanece por artista. O proximo experimento sera o ajuste parcial de uma
camada nos mesmos folds, com piloto local antes da rodada completa.

## Execucao 23 - Piloto BERTimbau Parcial no Fold Fixo 0

Data: iniciada em 2026-09-21; retomada em 2026-09-22.

Objetivo: validar o ajuste da ultima camada do encoder BERTimbau e da cabeca no fold 0 por
artista do benchmark UFMG da Execucao 18. Hipotese: o ajuste parcial pode melhorar a
representacao congelada, mas o ganho nao e garantido. O teste de 1.099 letras permanece
reservado. Fonte, distribuicao, filtros, hashes, colunas de controle e manifesto sao os mesmos
da Execucao 22: benchmark SHA-256 `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`
e manifesto SHA-256 `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`.
Somente `lyrics` entra no modelo; `genre` e o alvo. `lyric_id`, `group_id`, `split`, `artist_fold`
e `song_fold` controlam a auditoria. Semente 42, fold `artist_fold=0`, sem artistas sobrepostos
entre treino e validacao.

Configuracao do piloto: `neuralmind/bert-base-portuguese-cased`, revisao
`94d69c95f98f7d5b2a8700c420230ae10def0baa`, 128 subtokens, lote 32, acumulacao 1,
FP16, uma camada do encoder liberada, AdamW com LR `2e-5` e decaimento 0,01, aquecimento
10%, corte de gradiente 1,0, ate cinco epocas, paciencia 2 e selecao por F1 macro de validacao.
Pesos de classe balanceados sao calculados apenas nas letras de treino do fold.

Primeira tentativa (interrompida externamente antes de salvar o fold):

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_partial --experiment-name ufmg_benchmark_cv5_bertimbau_partial_pilot_fold0_v1 --folds 5 --fold-indices 0 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 32 --gradient-accumulation-steps 1 --epochs 5 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

As epocas 1 e 2 tiveram F1 macro 0,1525 e 0,1638, respectivamente. Esses numeros sao apenas
observacoes intermediarias: nao houve checkpoint selecionado nem metricas finais. A mudanca de
contexto encerrou o processo Python. O executor recebeu opcao `--resume` para reutilizar folds
ja completos, com conferencia de configuracao, hashes e IDs da validacao; folds incompletos sao
reiniciados. O teste sintetico da retomada passou.

Retomada com o mesmo nome de experimento e a mesma configuracao:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_partial --experiment-name ufmg_benchmark_cv5_bertimbau_partial_pilot_fold0_v1 --folds 5 --fold-indices 0 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 32 --gradient-accumulation-steps 1 --epochs 5 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced --resume
```

Resultado final do fold 0, apos restaurar o checkpoint da epoca 3:

| Item | Resultado |
| --- | ---: |
| Treino / validacao | 3.419 / 854 letras |
| Artistas de treino / validacao | 421 / 102; sobreposicao zero |
| Parametros totais / treinaveis | 108.930.057 / 7.094.793 |
| F1 macro / acuracia de validacao | **0,1936 / 0,2248** |
| Melhor epoca / epocas executadas | 3 / 5 |
| F1 macro por epoca | 0,1525; 0,1638; 0,1936; 0,1810; 0,1924 |
| Treino / inferencia do fold | 2.185,96 s / 36,19 s |
| Tempo total da retomada | 2.237,79 s (37,30 min) |
| Pico CUDA alocado / reservado no fold | 720.859.648 / 780.140.544 bytes (687,47 / 744 MiB) |
| Checkpoint da camada liberada e cabeca | 28.387.117 bytes (27,07 MiB) |
| Diretorio local do experimento | 29.069.606 bytes |

F1 por genero no fold: forro 0,2299; gospel/religioso 0,2857; mpb 0,2731; pop 0,0396;
rap 0,2403; rock 0,1947; romantico 0,0727; samba 0,0317; sertanejo 0,3750. Todas as nove
classes foram previstas. O F1 do BERTimbau congelado neste mesmo fold foi 0,2015; a diferenca
de -0,0078 do parcial e apenas diagnostica, pois a media e o desvio dos cinco folds parciais
ainda nao existem. O desvio padrao zero no JSON do piloto corresponde a apenas um fold e nao
deve ser reportado como dispersao de validacao cruzada.

Auditoria: 854 `lyric_id` unicos no CSV OOF; zero IDs do teste; zero divergencias de fold e
`group_id` contra o manifesto; zero artistas compartilhados; erro maximo na soma das nove
probabilidades de `1,30e-7`; `test_evaluated=false`. As probabilidades softmax nao foram
calibradas. A selecao da epoca usou apenas F1 macro da validacao. Nao houve novos filtros.

Ambiente: Windows 11, Python 3.13.0, AMD Ryzen 7 2700 (16 processadores logicos), 15,91 GB
de RAM, GTX 1660 SUPER 6 GB, driver NVIDIA 591.86, CUDA 12.6, PyTorch 2.12.1+cu126,
Transformers 5.14.1, scikit-learn 1.9.0, NumPy 2.5.1 e pandas 3.0.3. O uso total observado
no `nvidia-smi` durante o treino foi cerca de 3,2 GB, incluindo processos externos; o pico
atribuido a esta execucao e o medido pelo PyTorch na tabela. A velocidade variou entre a
primeira tentativa e a retomada, portanto extrapolar o tempo de um fold para cinco e apenas
uma estimativa.

Artefatos locais ignorados pelo Git:

- `models/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_pilot_fold0_v1/`:
  tokenizador, configuracao, metadados e checkpoint apenas dos pesos treinaveis;
- `results/metrics/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_pilot_fold0_v1/`:
  metricas do fold, resumo e relatorio;
- `results/predictions/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_pilot_fold0_v1/`:
  probabilidades OOF, inclusive arquivo individual para retomada;
- `results/figures/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_pilot_fold0_v1/`:
  historico e matriz de confusao.

Verificacao: dois testes especificos de treinamento e retomada passaram; suite completa com 36
testes passou; CLI `--help` funcionou; `git diff --check` sem erros (apenas avisos LF/CRLF).

Decisao: manter esta configuracao como candidata fixa para os cinco folds por artista, sem
ajuste guiado pelo resultado do fold 0. O teste final continua reservado. O piloto mostra que
o ajuste parcial cabe na GPU local, com custo aproximado de 37 minutos por fold nesta rodada.

## Execucao 24 - BERTimbau Parcial nos Cinco Folds Fixos

Data de inicio: 2026-09-30.

Objetivo: executar o ajuste parcial da ultima camada do BERTimbau nos cinco folds por artista
congelados na Execucao 18, usando sem alteracoes a configuracao validada na Execucao 23. A rodada
gera a media e o desvio necessarios para comparar essa configuracao com os demais modelos sob o
protocolo comum.

Hipotese: liberar a ultima camada pode adaptar as representacoes ao dominio das letras, mas nao
ha garantia de superar o encoder congelado ou os baselines TF-IDF. Qualquer resultado sera
preservado. O teste externo de 1.099 letras permanece fechado durante treino, early stopping e
selecao.

Fonte e protocolo: benchmark UFMG estrito com 5.372 letras e 652 artistas, sendo 4.273 letras de
523 artistas no desenvolvimento. Benchmark SHA-256
`e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`; manifesto SHA-256
`c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`. Sao usados os folds
`artist_fold` 0 a 4, semente 42 e zero compartilhamento de artista entre treino e validacao.
Somente `lyrics` entra no modelo e `genre` e o alvo. Identificadores, artista, split e folds sao
usados apenas para divisao e auditoria. Nao houve novo filtro nem acesso ao teste.

Configuracao congelada: `neuralmind/bert-base-portuguese-cased`, revisao
`94d69c95f98f7d5b2a8700c420230ae10def0baa`, 128 subtokens, lote 32, acumulacao 1, FP16,
ultima camada do encoder e cabeca treinaveis, AdamW com LR `2e-5`, decaimento 0,01, aquecimento
10%, corte de gradiente 1,0, cinco epocas no maximo, paciencia 2 e selecao por F1 macro de
validacao. Pesos balanceados sao calculados somente no treino de cada fold.

Comando da primeira tentativa:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_partial --experiment-name ufmg_benchmark_cv5_bertimbau_partial_balanced_v1 --folds 5 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 32 --gradient-accumulation-steps 1 --epochs 5 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

O fold 0 sera treinado novamente, em vez de copiar o piloto, para que os cinco checkpoints e a
consolidacao pertençam a uma unica execucao reproduzivel. Em caso de interrupcao, o mesmo comando
recebe `--resume` e valida configuracao, hashes e IDs antes de reutilizar folds completos.

A execucao foi interrompida externamente depois de salvar os folds 0, 1 e 2 e antes de concluir o
fold 3. Nao havia processo Python remanescente. A rodada foi retomada com o mesmo comando acrescido
de `--resume`. O executor conferiu os tres checkpoints completos e seus IDs, informou cada um como
`resumed` e reiniciou o fold 3 desde a primeira epoca. Nenhum estado incompleto do fold 3 foi usado.

Resultados de validacao:

| Fold | Letras de treino / validacao | Artistas de treino / validacao | Melhor epoca | F1 macro | Acuracia |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.419 / 854 | 421 / 102 | 3 | 0,1936 | 0,2248 |
| 1 | 3.418 / 855 | 419 / 104 | 3 | 0,2442 | 0,2959 |
| 2 | 3.418 / 855 | 415 / 108 | 5 | 0,2064 | 0,2538 |
| 3 | 3.418 / 855 | 418 / 105 | 5 | 0,2030 | 0,2561 |
| 4 | 3.419 / 854 | 419 / 104 | 5 | 0,2191 | 0,2670 |
| Media +/- desvio | - | - | - | **0,2133 +/- 0,0175** | **0,2595 +/- 0,0229** |

O desvio e populacional (`ddof=0`). Sobre as 4.273 previsoes OOF consolidadas, o F1 macro foi
`0,2164` e a acuracia, `0,2595`. O F1 OOF difere da media dos folds porque agrega os suportes e
erros antes do calculo.

Metricas OOF por genero:

| Genero | Precisao | Recall | F1 | Suporte | Previsoes |
| --- | ---: | ---: | ---: | ---: | ---: |
| forro | 0,1465 | 0,4932 | 0,2259 | 219 | 737 |
| gospel/religioso | 0,4221 | 0,3199 | 0,3640 | 644 | 488 |
| mpb | 0,2500 | 0,3023 | 0,2737 | 622 | 752 |
| pop | 0,0892 | 0,0418 | 0,0569 | 335 | 157 |
| rap | 0,2382 | 0,2749 | 0,2552 | 622 | 718 |
| rock | 0,2520 | 0,1455 | 0,1845 | 639 | 369 |
| romantico | 0,0966 | 0,0486 | 0,0646 | 350 | 176 |
| samba | 0,0681 | 0,0565 | 0,0618 | 230 | 191 |
| sertanejo | 0,4365 | 0,4886 | 0,4611 | 612 | 685 |

Todas as nove classes foram previstas. `pop`, `romantico` e `samba` permaneceram abaixo de 0,07
de F1. `forro` teve recall 0,4932, mas precisao 0,1465, indicando excesso de previsoes dessa
classe. O ajuste parcial aumentou a acuracia media em 0,0129 diante do encoder congelado, mas
reduziu o F1 macro medio em 0,0077. Como F1 macro e a metrica principal, isso nao representa ganho.

Comparacao nos mesmos folds por artista:

| Modelo | F1 macro medio | Desvio |
| --- | ---: | ---: |
| Regressao Logistica TF-IDF | 0,2715 | 0,0217 |
| SVM linear TF-IDF | 0,2515 | 0,0172 |
| BERTimbau congelado ponderado | 0,2209 | 0,0174 |
| **BERTimbau parcial ponderado** | **0,2133** | **0,0175** |
| BiLSTM aleatoria ponderada | 0,1928 | 0,0092 |
| BiLSTM GloVe ponderada | 0,1898 | 0,0203 |
| CNN ponderada | 0,1842 | 0,0168 |

O parcial ficou abaixo do congelado em todos os folds, com deltas de -0,0078, -0,0035, -0,0114,
-0,0018 e -0,0137. Ainda superou CNN e as duas BiLSTM na media. Esses resultados sao somente de
desenvolvimento e nao indicam desempenho no teste final.

Tempo, memoria e artefatos:

| Item | Valor |
| --- | ---: |
| Treino acumulado dos cinco folds | 4.950,13 s (82,50 min) |
| Inferencia acumulada nas validacoes | 176,06 s (2,93 min) |
| Soma do tempo completo dos folds | 5.153,85 s (85,90 min) |
| Faixa de tempo completo por fold | 1.015,14 a 1.042,61 s (16,92 a 17,38 min) |
| Pico CUDA alocado | 720.859.648 bytes (687,47 MiB) |
| Pico CUDA reservado | 788.529.152 bytes (752 MiB) |
| Cinco checkpoints | 141.935.585 bytes (135,36 MiB) |
| Diretorio local de modelos | 142.618.111 bytes (136,01 MiB) |

A soma dos tempos por fold e a medida consolidada, pois a rodada ocorreu em dois processos. O
`wall_seconds` do relatorio final cobre apenas a retomada dos folds 3 e 4 e nao deve ser usado como
tempo total da rodada. Cada checkpoint contem apenas os 7.094.793 parametros treinaveis da ultima
camada e da cabeca; os pesos congelados dependem da revisao registrada do modelo-base.

Ambiente: Windows 11, Python 3.13.0, AMD Ryzen 7 2700 (16 processadores logicos), GTX 1660 SUPER
com 6 GB, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers 5.14.1, scikit-learn 1.9.0, NumPy 2.5.1,
pandas 3.0.3, Matplotlib 3.11.1, huggingface-hub 1.24.0 e safetensors 0.8.0. Modelo-base na
revisao `94d69c95f98f7d5b2a8700c420230ae10def0baa`; 108.930.057 parametros totais e 7.094.793
treinaveis. Nao houve uso de token do Hugging Face Hub.

Saidas locais ignoradas pelo Git:

- `models/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_balanced_v1/`: configuracao,
  metadados, tokenizador e cinco checkpoints;
- `results/metrics/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_balanced_v1/`:
  metricas por fold, resumo, comparacao e relatorio consolidado;
- `results/predictions/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_balanced_v1/`:
  arquivos por fold e CSV OOF consolidado com probabilidades;
- `results/figures/fixed_cv_bertimbau/ufmg_benchmark_cv5_bertimbau_partial_balanced_v1/`:
  historicos de treino e matriz de confusao OOF.

Auditoria: 4.273 linhas e 4.273 `lyric_id` unicos no OOF; contagens de 854/855/855/855/854 nos
folds 0 a 4; zero IDs do teste; zero divergencias de fold ou `group_id` contra o manifesto; zero
artistas compartilhados entre treino e validacao; nove colunas de probabilidade com erro maximo
de soma de `1,30e-7`; cinco checkpoints e cinco JSONs de metricas; `test_evaluated=false`. As
probabilidades softmax nao foram calibradas e nao devem ser interpretadas diretamente como grau
de confianca.

Verificacao: `python -m unittest discover -s tests -v` no ambiente CUDA concluiu 36 testes com
sucesso; `compileall` de `src` e `tests` passou; `git diff --check` nao encontrou erros, apenas
avisos LF/CRLF do Git no Windows.

Decisao: o BERTimbau congelado permanece a configuracao Transformer principal no benchmark ate que o
piloto de fine-tuning completo forneca nova evidencia. O resultado negativo do ajuste parcial foi
preservado. O proximo experimento e um piloto de fine-tuning completo no fold 0, com configuracao
voltada aos 6 GB de VRAM.

## Execucao 25 - Piloto de Fine-Tuning Completo do BERTimbau no Fold Fixo 0

Data de inicio: 2026-10-01.

Estado: concluida com sucesso em 2026-10-01.

Objetivo: verificar a viabilidade tecnica e o custo do fine-tuning completo do BERTimbau na GTX
1660 SUPER de 6 GB, usando somente o fold 0 por artista congelado. O piloto deve medir F1 macro,
tempo, pico de VRAM e espaco dos artefatos antes da decisao entre executar os cinco folds
localmente ou preparar a rodada em uma GPU externa.

Hipotese: o treinamento de todos os parametros pode adaptar melhor as representacoes ao dominio
das letras, mas pode nao superar o encoder congelado e pode exceder o tempo ou a memoria
disponiveis. O resultado sera preservado mesmo se o F1 cair ou a execucao falhar por falta de
memoria. Nenhum hiperparametro sera escolhido com base no teste externo.

Fonte e protocolo: `data/processed/ufmg_benchmark_cv5.csv`, com 5.372 letras e 652 artistas.
Benchmark SHA-256 `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`;
manifesto `docs/manifests/ufmg_benchmark_cv5.csv`, SHA-256
`c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`. O desenvolvimento tem
4.273 letras de 523 artistas; no fold 0, 3.419 letras de 421 artistas formam o treino e 854 letras
de 102 artistas formam a validacao. Nao existe artista compartilhado entre os dois subconjuntos.
As 1.099 letras de 129 artistas do teste final permanecem fechadas e nao serao tokenizadas nem
avaliadas neste piloto.

Entrada e controle: somente `lyrics` entra no modelo e `genre` e o alvo. `lyric_id`, `group_id`,
artista, `split` e `artist_fold` sao usados apenas para divisao e auditoria. Nao houve novo filtro,
reamostragem nem ajuste do manifesto. A semente e 42 e os pesos balanceados sao calculados somente
com os rotulos de treino do fold.

Configuracao congelada antes do resultado: `neuralmind/bert-base-portuguese-cased`, revisao
`94d69c95f98f7d5b2a8700c420230ae10def0baa`, todos os parametros do encoder e a cabeca treinaveis,
128 subtokens, lote fisico 4, acumulacao de oito passos para lote efetivo 32, FP16, gradient
checkpointing, AdamW com LR `2e-5`, decaimento 0,01, aquecimento 10%, corte de gradiente 1,0, no
maximo tres epocas, paciencia 2 e selecao exclusivamente pelo F1 macro de validacao. O otimizador
usa `foreach=False` para reduzir o pico de memoria. Se ocorrer falta de VRAM, a tentativa sera
registrada e um novo experimento usara lote 2 com acumulacao 16, preservando o lote efetivo.

Comando executado:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_full --experiment-name ufmg_benchmark_bertimbau_full_pilot_fold0_batch4_v1 --folds 5 --fold-indices 0 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 4 --gradient-accumulation-steps 8 --epochs 3 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

Ambiente de inicio: Windows 11, Python 3.13.0, AMD Ryzen 7 2700, GTX 1660 SUPER com 6.144 MiB de
VRAM, driver NVIDIA 591.86, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers 5.14.1, scikit-learn
1.9.0, NumPy 2.5.1 e pandas 3.0.3. Antes do processo havia 5.253 MiB de VRAM livre. Nao ha token
do Hugging Face Hub envolvido; o modelo-base esta disponivel no cache local pela revisao fixada.

Saidas locais esperadas e ignoradas pelo Git:

- `models/fixed_cv_bertimbau/ufmg_benchmark_bertimbau_full_pilot_fold0_batch4_v1/`;
- `results/metrics/fixed_cv_bertimbau/ufmg_benchmark_bertimbau_full_pilot_fold0_batch4_v1/`;
- `results/predictions/fixed_cv_bertimbau/ufmg_benchmark_bertimbau_full_pilot_fold0_batch4_v1/`;
- `results/figures/fixed_cv_bertimbau/ufmg_benchmark_bertimbau_full_pilot_fold0_batch4_v1/`.

Verificacao previa: o teste sintetico especifico do executor completo passou e confirmou que o
teste externo nao e tokenizado ou avaliado e que o checkpoint contem todos os parametros
treinaveis. Os dois testes do executor parcial tambem passaram, cobrindo compatibilidade e
retomada. `compileall`, a ajuda da CLI e `git diff --check` passaram; o ultimo mostrou apenas os
avisos LF/CRLF esperados no Windows. Os hashes foram recalculados imediatamente antes do treino e
nao havia diretorio anterior com o nome deste experimento.

Resultados por epoca:

| Epoca | Loss de treino | Acuracia de treino | Loss de validacao | Acuracia de validacao | F1 macro de validacao |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,0473 | 0,2662 | 1,9399 | 0,2553 | 0,1646 |
| 2 | 1,8199 | 0,3521 | 1,9222 | 0,2400 | 0,1860 |
| 3 | 1,7280 | 0,3846 | 1,9257 | 0,2482 | **0,2146** |

A epoca 3 foi selecionada pelo F1 macro de validacao. O piloto terminou com F1 macro `0,2146`,
acuracia `0,2482`, precisao macro `0,2163`, recall macro `0,2282` e F1 ponderado `0,2426` nas 854
letras do fold 0. O aumento simultaneo do F1 macro e do loss de validacao entre as epocas 2 e 3
nao altera a selecao, pois a metrica primaria foi fixada antes do treino como F1 macro.

Metricas por genero no fold 0:

| Genero | Precisao | Recall | F1 | Suporte | Previsoes |
| --- | ---: | ---: | ---: | ---: | ---: |
| forro | 0,1584 | 0,3636 | 0,2207 | 44 | 101 |
| gospel/religioso | 0,3594 | 0,3566 | 0,3580 | 129 | 128 |
| mpb | 0,2239 | 0,1210 | 0,1571 | 124 | 67 |
| pop | 0,1471 | 0,1493 | 0,1481 | 67 | 68 |
| rap | 0,2367 | 0,3226 | 0,2730 | 124 | 169 |
| rock | 0,2137 | 0,2205 | 0,2171 | 127 | 131 |
| romantico | 0,1250 | 0,1000 | 0,1111 | 70 | 56 |
| samba | 0,0455 | 0,0217 | 0,0294 | 46 | 22 |
| sertanejo | 0,4375 | 0,3984 | 0,4170 | 123 | 112 |

Todas as nove classes foram previstas. `samba` permaneceu especialmente fraca, com F1 `0,0294`.
O fold isolado nao permite estimar media, desvio ou superioridade geral; o desvio zero salvo no
resumo e apenas consequencia de haver um unico fold.

Comparacao exploratoria no mesmo fold 0 por artista:

| Configuracao BERTimbau | F1 macro | Acuracia |
| --- | ---: | ---: |
| Encoder congelado | 0,2015 | 0,2155 |
| Ajuste parcial de uma camada | 0,1936 | 0,2248 |
| **Fine-tuning completo** | **0,2146** | **0,2482** |

O fine-tuning completo superou o congelado em `0,0131` e o parcial em `0,0210` de F1 macro neste
fold. Isso justifica executar os cinco folds com a configuracao ja congelada, mas nao autoriza
declarar o ajuste completo como melhor Transformer antes da media e do desvio completos.

Tempo, memoria e artefatos:

| Item | Valor |
| --- | ---: |
| Treino | 2.083,74 s (34,73 min) |
| Inferencia nas 854 letras de validacao | 41,12 s (0,0482 s por letra) |
| Tempo completo do fold | 2.133,17 s (35,55 min) |
| Tempo de parede do processo | 2.135,00 s (35,58 min) |
| Pico CUDA alocado pelo PyTorch | 2.017.583.104 bytes (1.924,12 MiB) |
| Pico CUDA reservado pelo PyTorch | 2.120.220.672 bytes (2.022 MiB) |
| Checkpoint | 435.788.453 bytes (415,60 MiB) |
| Diretorio local do modelo | 436.471.080 bytes (416,25 MiB) |

O checkpoint SHA-256 e
`ca77677b759da9c9d19a147e3178f6a1ff1dae1d55412039758896434e4d3e2a` e contem 201 tensores,
somando os 108.930.057 parametros do encoder e da cabeca. O lote 4 coube sem falta de memoria;
portanto, a alternativa de lote 2 nao foi acionada. Mantido o custo do piloto, cinco folds devem
levar aproximadamente 2,96 horas e ocupar cerca de 2,03 GiB somente em checkpoints.

Auditoria final: 854 linhas e 854 `lyric_id` unicos nas previsoes; correspondencia exata com todos
os IDs esperados da validacao do fold 0; zero IDs inesperados, ausentes ou pertencentes ao teste;
zero divergencias de `group_id`, genero ou fold contra o manifesto; nove colunas de probabilidade,
erro maximo de soma de `1,30e-7` e todas as nove classes previstas. O arquivo OOF contem os mesmos
IDs e valores do arquivo do fold, apenas com representacao de tipos diferente na leitura do CSV.
O relatorio e as metricas registram `test_evaluated=false`.

Verificacao final: `python -m unittest discover -s tests -v` no ambiente CUDA concluiu 37 testes com
sucesso; `python -m compileall -q src tests` passou; `git diff --check` nao encontrou erros, apenas
avisos LF/CRLF do Git no Windows.

Decisao: o fine-tuning completo e tecnicamente viavel na GTX 1660 SUPER local. A proxima rodada sera
a validacao nos cinco folds por artista, usando exatamente esta configuracao e mantendo o teste
fechado. A GPU externa deixa de ser requisito e permanece como contingencia caso a maquina local
fique indisponivel; seu uso nao se justifica apenas por memoria ou tempo com as medidas atuais. O
resultado do fold 0 nao sera usado para alterar hiperparametros.

## Execucao 26 - Fine-Tuning Completo do BERTimbau nos Cinco Folds Fixos

Data de inicio: 2026-10-01.

Estado: concluida com sucesso em 2026-10-01.

Objetivo: executar o fine-tuning completo do BERTimbau nos cinco folds por artista do benchmark
comum, usando sem alteracoes a configuracao validada na Execucao 25. A rodada deve produzir F1
macro por fold, media, desvio, previsoes OOF, custos e checkpoints comparaveis aos resultados do
encoder congelado e do ajuste parcial.

Hipotese: o ganho observado no fold 0 do piloto pode nao se repetir nos demais folds. O ajuste
completo sera considerado superior somente se a media dos cinco folds sustentar o ganho sob o
mesmo protocolo; resultado inferior ou instavel tambem sera preservado. O teste externo de 1.099
letras permanece fechado durante treino, early stopping, selecao e consolidacao.

Fonte e protocolo: `data/processed/ufmg_benchmark_cv5.csv`, com 5.372 letras de 652 artistas, e
`docs/manifests/ufmg_benchmark_cv5.csv`. Benchmark SHA-256
`e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`; manifesto SHA-256
`c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`. O desenvolvimento tem
4.273 letras de 523 artistas e o teste, 1.099 letras de 129 artistas, sem compartilhamento de
artistas. Nao houve novo filtro, limpeza, reamostragem ou alteracao do manifesto.

Distribuicao congelada:

| Genero | Total | Desenvolvimento | Teste fechado |
| --- | ---: | ---: | ---: |
| forro | 279 | 219 | 60 |
| gospel/religioso | 800 | 644 | 156 |
| mpb | 800 | 622 | 178 |
| pop | 402 | 335 | 67 |
| rap | 800 | 622 | 178 |
| rock | 800 | 639 | 161 |
| romantico | 448 | 350 | 98 |
| samba | 265 | 230 | 35 |
| sertanejo | 778 | 612 | 166 |

Particoes de desenvolvimento:

| Fold | Letras de treino / validacao | Artistas de treino / validacao | Artistas compartilhados |
| ---: | ---: | ---: | ---: |
| 0 | 3.419 / 854 | 421 / 102 | 0 |
| 1 | 3.418 / 855 | 419 / 104 | 0 |
| 2 | 3.418 / 855 | 415 / 108 | 0 |
| 3 | 3.418 / 855 | 418 / 105 | 0 |
| 4 | 3.419 / 854 | 419 / 104 | 0 |

Entrada e controle: somente `lyrics` entra no modelo e `genre` e o alvo. `lyric_id`, `group_id`,
artista, `split`, `artist_fold` e `song_fold` sao usados somente para divisao e auditoria. Os
pesos balanceados sao recalculados apenas com os rotulos do treino de cada fold. A semente e 42.

Configuracao congelada da Execucao 25: `neuralmind/bert-base-portuguese-cased`, revisao
`94d69c95f98f7d5b2a8700c420230ae10def0baa`, todos os 108.930.057 parametros treinaveis, 128
subtokens, lote fisico 4, acumulacao de oito passos para lote efetivo 32, FP16, gradient
checkpointing, AdamW com `foreach=False`, LR `2e-5`, decaimento 0,01, aquecimento 10%, corte de
gradiente 1,0, tres epocas no maximo, paciencia 2 e selecao pelo F1 macro de validacao.

Comando iniciado:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_full --experiment-name ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v1 --folds 5 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 4 --gradient-accumulation-steps 8 --epochs 3 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

O fold 0 sera treinado novamente para que os cinco checkpoints e a consolidacao pertencam a uma
unica execucao, sem copiar o resultado do piloto.

Ambiente inicial: Windows 11, Python 3.13.0, AMD Ryzen 7 2700 com 16 processadores logicos, GTX
1660 SUPER com 6.144 MiB, driver NVIDIA 591.86, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers
5.14.1, scikit-learn 1.9.0, NumPy 2.5.1 e pandas 3.0.3. Antes do processo havia 5.495 MiB de VRAM
e 210,83 GiB de disco livres. Nao e usado token do Hugging Face Hub.

Saidas locais esperadas e ignoradas pelo Git:

- `models/fixed_cv_bertimbau/ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v1/`;
- `results/metrics/fixed_cv_bertimbau/ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v1/`;
- `results/predictions/fixed_cv_bertimbau/ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v1/`;
- `results/figures/fixed_cv_bertimbau/ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v1/`.

Pre-checagem: hashes recalculados e identicos aos da Execucao 25; nenhum diretorio anterior com
o nome do experimento; CLI e piloto real validados; 37 testes e `compileall` aprovados depois da
implementacao; `git diff --check` sem erros.

Ocorrencia durante a primeira tentativa: apesar de `--fold-indices` ter sido omitido, o wrapper
`src.train_fixed_cv_bertimbau_full` ainda definia `[0]` como valor padrao e encerrou normalmente
apos apenas o fold 0. O executor, os dados e o modelo nao falharam. O fold terminou com F1 macro
`0,2146`, reproduzindo o piloto, e o relatorio registrou `test_evaluated=false`. Os artefatos
`v1` foram preservados como tentativa parcial e nao serao apresentados como validacao cruzada.

Correcao: o padrao da CLI passou a representar todos os folds quando `--fold-indices` e omitido,
o nome padrao deixou de indicar piloto e a mensagem final distingue rodada completa de piloto.
Foi adicionado teste de regressao que executa `main()` com os argumentos padrao e confirma o
envio de `[0, 1, 2, 3, 4]` ao executor. Os dois testes especificos passaram, `compileall` e a
ajuda da CLI passaram. Como a configuracao registrada no `v1` continha apenas `[0]`, a rodada
completa sera reiniciada com nome `v2`, sem reutilizacao silenciosa do checkpoint parcial.

Comando corrigido:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_full --experiment-name ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v2 --folds 5 --fold-indices 0 1 2 3 4 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 4 --gradient-accumulation-steps 8 --epochs 3 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

Em caso de interrupcao da rodada `v2`, executar o comando corrigido com `--resume`. O executor
valida configuracao, hashes, fold e IDs antes de reutilizar cada fold completo; folds incompletos
sao reiniciados. Nao havia diretorio `v2` antes da retomada. As saidas corrigidas usam os mesmos
quatro caminhos listados acima, substituindo o sufixo `v1` por `v2`.

Resultados de validacao:

| Fold | Letras de treino / validacao | Artistas de treino / validacao | Melhor epoca | F1 macro | Acuracia |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.419 / 854 | 421 / 102 | 3 | 0,2146 | 0,2482 |
| 1 | 3.418 / 855 | 419 / 104 | 3 | 0,2552 | 0,3228 |
| 2 | 3.418 / 855 | 415 / 108 | 3 | 0,2340 | 0,3076 |
| 3 | 3.418 / 855 | 418 / 105 | 3 | 0,2231 | 0,2959 |
| 4 | 3.419 / 854 | 419 / 104 | 3 | 0,2411 | 0,3232 |
| Media +/- desvio | - | - | - | **0,2336 +/- 0,0141** | **0,2995 +/- 0,0276** |

O desvio e populacional (`ddof=0`). Nas 4.273 previsoes OOF consolidadas, o F1 macro foi
`0,2384`, a acuracia `0,2996` e o F1 ponderado `0,2772`. A epoca 3 foi escolhida em todos os
folds e tambem era o limite predefinido. Isso indica que alguns folds ainda melhoravam no fim,
mas nao justifica ampliar as epocas depois de observar os resultados; essa limitacao deve ser
relatada, e a configuracao permanece congelada.

Metricas OOF por genero:

| Genero | Precisao | Recall | F1 | Suporte | Previsoes |
| --- | ---: | ---: | ---: | ---: | ---: |
| forro | 0,1809 | 0,3105 | 0,2286 | 219 | 376 |
| gospel/religioso | 0,4461 | 0,5016 | 0,4722 | 644 | 724 |
| mpb | 0,2387 | 0,1704 | 0,1989 | 622 | 444 |
| pop | 0,1361 | 0,1194 | 0,1272 | 335 | 294 |
| rap | 0,2546 | 0,4260 | 0,3187 | 622 | 1.041 |
| rock | 0,2183 | 0,1346 | 0,1665 | 639 | 394 |
| romantico | 0,1357 | 0,0771 | 0,0984 | 350 | 199 |
| samba | 0,0294 | 0,0043 | 0,0076 | 230 | 34 |
| sertanejo | 0,4746 | 0,5948 | 0,5279 | 612 | 767 |

Todas as nove classes foram previstas, mas `samba` teve apenas `0,0043` de recall e F1 `0,0076`.
O modelo tambem previu `rap` 1.041 vezes para 622 exemplos reais. A acuracia relativamente alta
nao compensa esse desequilibrio; F1 macro continua sendo a metrica primaria.

Comparacao no mesmo protocolo por artista:

| Modelo | F1 macro medio | Desvio | F1 OOF | Acuracia OOF |
| --- | ---: | ---: | ---: | ---: |
| Regressao Logistica TF-IDF | **0,2715** | 0,0217 | 0,2721 | 0,3077 |
| SVM linear TF-IDF | 0,2515 | 0,0172 | 0,2529 | 0,2986 |
| **BERTimbau completo** | **0,2336** | **0,0141** | **0,2384** | **0,2996** |
| BERTimbau congelado | 0,2209 | 0,0174 | 0,2230 | 0,2467 |
| BERTimbau parcial | 0,2133 | 0,0175 | 0,2164 | 0,2595 |
| BiLSTM aleatoria | 0,1928 | 0,0092 | 0,1949 | 0,2176 |
| BiLSTM GloVe | 0,1898 | 0,0203 | 0,1946 | 0,2081 |
| CNN | 0,1842 | 0,0168 | 0,2004 | 0,2408 |

O ajuste completo superou o congelado nos cinco folds, com deltas de `+0,0131`, `+0,0075`,
`+0,0161`, `+0,0183` e `+0,0083`; o ganho medio foi `+0,0127`. Tambem superou o parcial nos
cinco folds, com ganho medio `+0,0203`. Ainda ficou `0,0379` abaixo da Regressao Logistica e
`0,0179` abaixo do SVM em F1 macro medio. Assim, passa a ser a configuracao Transformer
selecionada, mas nao substitui a Regressao Logistica como melhor modelo do desenvolvimento.

Tempo, memoria e artefatos da rodada `v2`:

| Item | Valor |
| --- | ---: |
| Treino acumulado | 10.310,34 s (171,84 min) |
| Inferencia acumulada nas validacoes | 199,47 s (3,32 min) |
| Soma do tempo completo dos folds | 10.529,88 s (175,50 min) |
| Tempo de parede | 10.533,75 s (175,56 min; 2,93 h) |
| Faixa de tempo completo por fold | 2.061,03 a 2.168,74 s (34,35 a 36,15 min) |
| Pico CUDA alocado | 2.017.583.104 bytes (1.924,12 MiB) |
| Pico CUDA reservado | 2.128.609.280 bytes (2.030 MiB) |
| Cinco checkpoints | 2.178.942.265 bytes (2,029 GiB) |
| Diretorio local de modelos | 2.179.624.940 bytes (2,030 GiB) |
| Metricas / previsoes / figuras | 93.879 / 2.308.332 / 596.048 bytes |

Cada checkpoint possui 435.788.453 bytes (415,60 MiB), 201 tensores e todos os 108.930.057
parametros. Seus hashes SHA-256 sao:

| Fold | SHA-256 |
| ---: | --- |
| 0 | `a0329e1a6ce52f445783c911fc90898f64e986f97f356db9b9c3851f319a83c8` |
| 1 | `9151562e7c66663d702b57f7a8edb18527a6d38941bf498fb7b076492c1b9272` |
| 2 | `4ed46a176aceb144165f6e70ef9ea5100d2d51f29b3bcf6d2a2d4ae7488c4fdb` |
| 3 | `d3605c3adcb5ebe0e2629b52cb7337e135bc12468466d4381167bac6914e9011` |
| 4 | `b68de9948c45a216592bf59471a32f9ec61c3d18c33bcc1a74b5995bc245a813` |

Auditoria final: 4.273 linhas e 4.273 `lyric_id` unicos no OOF; correspondencia exata com todo o
desenvolvimento; contagens de 854/855/855/855/854 nos folds; zero IDs do teste; zero IDs ausentes
ou inesperados; zero divergencias de fold, `group_id` ou genero contra o manifesto; zero letras
integrais nas previsoes; nove colunas de probabilidade entre zero e um, com erro maximo de soma
de `1,42e-7`; nove classes previstas; cinco JSONs de metricas e cinco checkpoints completos.
Todos os checkpoints registram os cinco folds e os hashes corretos do benchmark e manifesto. O
relatorio consolidado e todos os folds registram `test_evaluated=false`.

Verificacao: os dois testes especificos do fine-tuning completo passaram, inclusive a regressao da
CLI; a suite completa concluiu 38 testes com sucesso; `python -m compileall -q src tests` passou;
`git diff --check` nao encontrou erros, apenas avisos LF/CRLF esperados no Windows. README e model
card foram atualizados com o benchmark atual sem publicar letras ou artefatos volumosos.

Decisao: congelar o fine-tuning completo como configuracao Transformer para a avaliacao final e para
o ensemble, sem novo ajuste de hiperparametros. A Regressao Logistica permanece o modelo principal
provisoriamente selecionado pela validacao cruzada. A proxima etapa e preparar e testar o executor
de avaliacao unica no teste externo e de soft voting sem ainda abrir esse teste durante o
desenvolvimento do codigo. A tentativa parcial `v1` permanece separada e nao entra nas medias.

## Execucao 27 - Preparacao Lacrada da Avaliacao Final e dos Ensembles

Data: 2026-10-01.

Estado: concluida sem carregar ou avaliar o teste final.

Objetivo: implementar e validar toda a mecanica da avaliacao unica no teste externo antes de
abrir o benchmark real. O executor deve carregar os cinco checkpoints de cada configuracao,
salvar resultados individuais e consolidados, produzir ensembles, medir custo e impedir uso do
teste para selecao. A preparacao tambem deve congelar os artefatos e o codigo que participarao da
inferencia.

Hipotese: testes com dados sinteticos e um preflight sobre texto sintetico podem revelar erros de
orquestracao, formato de checkpoint, ordem de classes e agregacao sem expor nenhuma linha do teste.
Passar nessas verificacoes reduz o risco operacional da rodada final, mas nao antecipa qualquer
metrica real.

Fonte e protocolo congelados: o executor referencia o benchmark SHA-256
`e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e` e o manifesto SHA-256
`c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`, com 1.099 letras de 129
artistas no teste e nove classes. Esses valores vieram dos metadados ja auditados. Os arquivos do
benchmark e do manifesto nao foram carregados durante criacao do lacre, validacao ou preflight.
O preflight recebeu uma unica frase sintetica sem relacao com o corpus.

Configuracoes pre-registradas:

| Configuracao | Familia | Saida | Ensemble |
| --- | --- | --- | --- |
| `logreg_tfidf` | TF-IDF + Regressao Logistica | probabilidade | soft voting |
| `svm_linear_tfidf` | TF-IDF + SVM linear | escore de decisao | media de escores |
| `cnn` | CNN | probabilidade | soft voting |
| `bilstm_random` | BiLSTM aleatoria | probabilidade | soft voting |
| `bilstm_glove` | BiLSTM + GloVe | probabilidade | soft voting |
| `bertimbau_frozen` | BERTimbau congelado | probabilidade | soft voting |
| `bertimbau_partial_one_layer` | BERTimbau parcial | probabilidade | soft voting |
| `bertimbau_full_finetuning` | BERTimbau completo | probabilidade | soft voting |

Todos usam somente `lyrics` como entrada e `genre` como alvo. `lyric_id`, `group_id`, `split` e
folds sao mantidos apenas para auditoria. O SVM nao e apresentado como probabilistico. A media,
o desvio e o melhor fold no teste serao descricoes pos-hoc; todos os registros usam
`used_for_selection=false`.

Implementacao:

- `src/evaluate_fixed_test.py`: criacao e validacao do lacre, preflight sintetico, adaptadores de
  inferencia, metricas por fold, consolidacao, CSVs sem letras, matrizes e relatorio final;
- `docs/manifests/ufmg_final_evaluation_v1.json`: protocolo e oito configuracoes congeladas;
- `docs/manifests/ufmg_final_evaluation_artifacts_v1.json`: hashes dos artefatos;
- `tests/test_evaluate_fixed_test.py`: seguranca da CLI, isolamento do teste sintetico, soft voting
  e media dos escores.

A CLI separa quatro operacoes mutuamente exclusivas: preparar o lacre, valida-lo, executar o
preflight e abrir o teste final. A ultima exige literalmente
`--confirm-final-test FINAL_TEST_LOCKED`. Diretorios de saida preexistentes interrompem a rodada
para impedir sobrescrita silenciosa.

Comandos executados sem acesso ao teste real:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m unittest tests.test_evaluate_fixed_test -v
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --prepare-lock
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --validate-lock
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --preflight-artifacts --device auto
.\.venv-bert-cuda\Scripts\python.exe -m compileall -q src tests
.\.venv-bert-cuda\Scripts\python.exe -m unittest discover -s tests -v
```

Lacre final: 100 arquivos e 2.529.875.812 bytes (`2,356` GiB), incluindo 13 arquivos do runtime,
os relatorios de treinamento e todos os checkpoints necessarios. SHA-256 da configuracao:
`e6cdd88503432e670b0dccfd26665c5d76a18b10648b1394bc1cd33a011beef8`. SHA-256 do lacre:
`fb1e11d47a086aaa73b12684151bad8126525bf5be9d4588fe914c11d75aaf12`. O proprio lacre registra
`test_data_loaded=false` e `test_evaluated=false`.

Preflight real: os oito modelos carregaram o checkpoint do fold 0 e produziram matrizes `[1, 9]`
validas. O BERTimbau foi reconstruido da revisao exata
`94d69c95f98f7d5b2a8700c420230ae10def0baa`, disponivel no cache local, e seus classificadores ou
estados treinaveis foram restaurados. Os avisos de pesos da tarefa de pre-treinamento descartados
e da cabeca inicialmente ausente sao esperados antes da restauracao do checkpoint treinado. O
processo levou aproximadamente 21 segundos na maquina local e terminou com a declaracao de que o
teste nao foi carregado.

Ambiente: o mesmo da Execucao 26, com Windows 11, Python 3.13.0, AMD Ryzen 7 2700, 16 GB de RAM,
GTX 1660 SUPER de 6 GB, driver 591.86, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers 5.14.1,
scikit-learn 1.9.0, NumPy 2.5.1 e pandas 3.0.3. O modelo base e carregado do cache local com
`local_files_only=True`; nao e necessario token do Hugging Face para a avaliacao.

Verificacao: os cinco testes especificos passaram, incluindo uma avaliacao ponta a ponta sobre
benchmark sintetico. A suite completa concluiu 43 testes com sucesso e `compileall` passou. As
previsoes sinteticas salvas nao possuem a coluna `lyrics`. O lacre foi validado depois de criado e
todos os oito adaptadores reais passaram no preflight.

Decisao: considerar concluida a preparacao do executor e manter o teste real fechado nesta execucao.
O comando final esta documentado, mas nao foi executado. A proxima etapa e avaliar uma unica vez o
teste congelado, auditar IDs e escores, comparar os cinco modelos individuais de cada configuracao
com seu ensemble.

## Execucao 28 - Avaliacao Unica do Teste Final e Ensembles

Data: 2026-10-02.

Estado: concluida e auditada. Esta foi a primeira e unica abertura deliberada do teste congelado
sob o protocolo final.

Objetivo: avaliar no mesmo teste por artista os cinco modelos congelados de cada uma das oito
configuracoes, consolidar soft voting ou media de escores, medir F1 macro e custo e congelar o
relatorio sem fazer nova selecao. A familia principal ja havia sido escolhida exclusivamente no
desenvolvimento: Regressao Logistica; o BERTimbau completo era a configuracao Transformer.

Hipotese registrada antes da abertura: o ensemble poderia reduzir a variancia, mas seu ganho nao
era garantido. Nenhuma configuracao seria descartada, retreinada ou ajustada depois de observar o
teste. O melhor fold individual seria apenas uma descricao pos-hoc.

Fonte e divisao: `data/processed/ufmg_benchmark_cv5.csv`, SHA-256
`e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`, conferido contra
`docs/manifests/ufmg_benchmark_cv5.csv`, SHA-256
`c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`. Foram avaliadas 1.099
letras de 129 artistas, sem artista compartilhado com as 4.273 letras de desenvolvimento. A
distribuicao do teste permaneceu: 60 forro, 156 gospel/religioso, 178 mpb, 67 pop, 178 rap, 161
rock, 98 romantico, 35 samba e 166 sertanejo.

Entrada e controle: somente `lyrics` foi enviada aos modelos e `genre` foi o alvo. `lyric_id`,
`group_id`, `split`, `artist_fold` e `song_fold` foram usados apenas para localizar e auditar o
teste. Nenhum metadado de artista entrou nas caracteristicas. As saidas persistidas nao contem
letras.

Configuracao congelada: `docs/manifests/ufmg_final_evaluation_v1.json`, SHA-256
`e6cdd88503432e670b0dccfd26665c5d76a18b10648b1394bc1cd33a011beef8`. O lacre
`docs/manifests/ufmg_final_evaluation_artifacts_v1.json`, SHA-256
`fb1e11d47a086aaa73b12684151bad8126525bf5be9d4588fe914c11d75aaf12`, validou os mesmos 100
artefatos e 2.529.875.812 bytes antes da abertura. Nao houve alteracao de modelo, checkpoint,
hiperparametro, fold ou metodo de ensemble entre o preflight e esta execucao.

Comando executado:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.evaluate_fixed_test --execute-final-test --confirm-final-test FINAL_TEST_LOCKED --device cuda --experiment-name ufmg_final_test_ensemble_v1
```

O soft voting foi a media aritmetica das probabilidades dos cinco folds. O `LinearSVC` nao gera
probabilidades; seu ensemble e a media dos escores brutos de decisao e permanece identificado
como `mean_decision_score`.

F1 macro no teste por modelo congelado e ensemble:

| Configuracao | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Media +/- desvio | Ensemble |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Regressao Logistica TF-IDF** | 0,2759 | 0,2582 | 0,2681 | 0,2748 | 0,2557 | **0,2665 +/- 0,0083** | **0,2856** |
| SVM linear TF-IDF | 0,2559 | 0,2612 | 0,2656 | 0,2509 | 0,2583 | 0,2584 +/- 0,0049 | 0,2611 |
| CNN | 0,1595 | 0,1750 | 0,2136 | 0,1655 | 0,1901 | 0,1807 +/- 0,0194 | 0,1848 |
| BiLSTM aleatoria | 0,1959 | 0,1961 | 0,1900 | 0,1877 | 0,2131 | 0,1966 +/- 0,0089 | 0,2225 |
| BiLSTM GloVe | 0,2030 | 0,1284 | 0,1969 | 0,1982 | 0,2076 | 0,1868 +/- 0,0295 | 0,2274 |
| BERTimbau congelado | 0,2168 | 0,2342 | 0,2253 | 0,2162 | 0,2214 | 0,2228 +/- 0,0066 | 0,2182 |
| BERTimbau parcial | 0,2445 | 0,2416 | 0,2294 | 0,2169 | 0,2251 | 0,2315 +/- 0,0103 | 0,2276 |
| BERTimbau completo | 0,2626 | 0,2587 | 0,2412 | 0,2337 | 0,2340 | 0,2460 +/- 0,0123 | 0,2400 |

Metricas dos ensembles:

| Configuracao | F1 macro | Acuracia | Delta vs. media | Delta vs. melhor fold descritivo |
| --- | ---: | ---: | ---: | ---: |
| **Regressao Logistica TF-IDF** | **0,2856** | **0,3276** | **+0,0191** | **+0,0098** |
| SVM linear TF-IDF | 0,2611 | 0,3094 | +0,0028 | -0,0045 |
| BERTimbau completo | 0,2400 | 0,3248 | -0,0061 | -0,0226 |
| BERTimbau parcial | 0,2276 | 0,2939 | -0,0039 | -0,0169 |
| BiLSTM GloVe | 0,2274 | 0,2448 | +0,0405 | +0,0197 |
| BiLSTM aleatoria | 0,2225 | 0,2493 | +0,0260 | +0,0095 |
| BERTimbau congelado | 0,2182 | 0,2566 | -0,0045 | -0,0159 |
| CNN | 0,1848 | 0,2639 | +0,0041 | -0,0288 |

A Regressao Logistica permaneceu em primeiro lugar; portanto, o teste nao provocou troca da
familia escolhida no desenvolvimento. Seu ensemble trouxe ganho real sobre a media e sobre todos
os cinco membros. O BERTimbau completo permaneceu o melhor Transformer pela media individual e
pelo ensemble, mas o soft voting reduziu o F1 em `0,0061` contra a media dos membros. O maior
ganho relativo de ensemble ocorreu na BiLSTM GloVe, sem superar os modelos classicos.

Desempenho por genero do ensemble recomendado:

| Genero | Precisao | Recall | F1 | Suporte |
| --- | ---: | ---: | ---: | ---: |
| forro | 0,3000 | 0,5000 | 0,3750 | 60 |
| gospel/religioso | 0,4114 | 0,4167 | 0,4140 | 156 |
| mpb | 0,2439 | 0,1685 | 0,1993 | 178 |
| pop | 0,0741 | 0,0896 | 0,0811 | 67 |
| rap | 0,3264 | 0,2640 | 0,2919 | 178 |
| rock | 0,2555 | 0,2174 | 0,2349 | 161 |
| romantico | 0,1667 | 0,1224 | 0,1412 | 98 |
| samba | 0,2692 | 0,2000 | 0,2295 | 35 |
| sertanejo | 0,4961 | 0,7711 | 0,6038 | 166 |

`pop` e `romantico` continuam sendo as classes mais fracas. O F1 alto de `sertanejo` e o recall
de `0,7711` tambem mostram que a acuracia global e influenciada por classes mais faceis e maiores;
F1 macro continua sendo a metrica principal.

Tempo, memoria e tamanho medidos no teste em lote:

| Configuracao | Carregamento dos 5 modelos | Inferencia serial / 1.099 | Segundos por letra | Artefatos declarados |
| --- | ---: | ---: | ---: | ---: |
| Regressao Logistica | 4,208 s | 0,947 s | 0,000862 | 17,524 MiB |
| SVM linear | 1,385 s | 0,894 s | 0,000813 | 17,524 MiB |
| CNN | 0,643 s | 1,443 s | 0,001313 | 57,964 MiB |
| BiLSTM aleatoria | 0,294 s | 3,167 s | 0,002882 | 58,442 MiB |
| BiLSTM GloVe | 0,214 s | 2,861 s | 0,002603 | 45,203 MiB |
| BERTimbau congelado | 15,444 s | 229,810 s | 0,209108 | 0,791 MiB |
| BERTimbau parcial | 4,725 s | 231,421 s | 0,210575 | 136,009 MiB |
| BERTimbau completo | 6,311 s | 263,471 s | 0,239737 | 2.078,650 MiB |

O tempo de parede do executor foi 807,34 s (13,46 min), incluindo validacoes, carregamento,
inferencia, metricas, CSVs e 48 figuras. O pico CUDA reservado foi 82 MiB na CNN, 240 MiB na
BiLSTM aleatoria, 126 MiB na BiLSTM GloVe, 586 MiB no BERTimbau congelado, 594 MiB no parcial e
556 MiB no completo.

Limitacao da coluna de tamanho: ela soma os artefatos declarados no projeto, mas o runtime atual
tambem depende do modelo-base BERTimbau no cache do Hugging Face. A revisao exata possui
438.445.406 bytes e o `pytorch_model.bin` tem SHA-256
`cb1693767adef60abf23d9fde3996f0c1e6310afad103a2db94ad44854568955`. Os seis hashes foram
registrados depois da avaliacao em
`docs/manifests/bertimbau_base_snapshot_94d69c95.json`, explicitamente como auditoria pos-hoc e
nao como parte retroativa do lacre pre-teste. Somado uma vez ao pacote lacrado, o conjunto local
necessario ocupa 2.968.321.218 bytes (`2,764` GiB).

Saidas locais, todas ignoradas pelo Git:

- `results/metrics/fixed_test/ufmg_final_test_ensemble_v1/`;
- `results/predictions/fixed_test/ufmg_final_test_ensemble_v1/`;
- `results/figures/fixed_test/ufmg_final_test_ensemble_v1/`.

Foram gerados 48 CSVs de previsao, 48 matrizes e 58 arquivos de metricas antes da auditoria,
somando 154 arquivos e 17.959.541 bytes. O relatorio principal tem SHA-256
`859909e5b5470934db8248c8e817ade14d6c2fb72ea2a176d1cfc34d472f4ed9`; a comparacao CSV,
`b5aba28e7d7ad216ad4c563da4dd21f8eeca117e05961d82d61d79f656d4083d`.

Auditoria reproduzivel:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.audit_fixed_test --experiment-name ufmg_final_test_ensemble_v1
```

O auditor recalculou todas as metricas, refez cada ensemble a partir dos cinco CSVs e comparou
controles com o benchmark e o manifesto. Resultado: 48 arquivos com exatamente 1.099 IDs unicos,
zero IDs ausentes ou extras, zero divergencias de `group_id` ou genero, zero colunas `lyrics`, 48
figuras validas, erro maximo de soma de probabilidades `1,60e-7` e erro maximo de agregacao
`6,66e-16`. O manifesto agregado dos 154 arquivos tem SHA-256
`450018869987e0244fac46af39f405d79d0b6a8e465d7a58b1cc89fcb77e6dc9`. O relatorio de auditoria
registra `all_checks_passed=true` e `test_used_for_selection=false`.

Os hashes e resultados agregados publicaveis foram congelados em
`docs/manifests/ufmg_final_test_outputs_v1.json`; previsoes e letras permanecem locais. O auditor
foi coberto pelo mesmo teste sintetico do executor, e os cinco testes especificos passaram. A suite
completa concluiu 43 testes com sucesso, `compileall` passou, o lacre original voltou a validar os
100 artefatos e `git diff --check` nao encontrou erros, apenas avisos LF/CRLF do Git no Windows.

Ambiente: Windows 11, Python 3.13.0, AMD Ryzen 7 2700 com 16 processadores logicos, GTX 1660
SUPER com 6.442.123.264 bytes de memoria, CUDA 12.6, PyTorch 2.12.1+cu126, Transformers 5.14.1,
scikit-learn 1.9.0, NumPy 2.5.1, pandas 3.0.3, Matplotlib 3.11.1 e huggingface-hub 1.24.0.

Decisao: recomendar cientificamente o ensemble de Regressao Logistica como resultado final do
benchmark e manter o BERTimbau completo como melhor Transformer, sem novo retreinamento ou busca
orientada pelo teste.

## Execucao 29 - Ensemble Final Integrado ao Prototipo

Data: 2026-10-02.

Estado: concluida, sem retreinamento e sem nova abertura do teste congelado.

Objetivo: tornar a recomendacao cientifica da Execucao 28 utilizavel pela CLI de predicao e medir
o custo de uso interativo dos cinco modelos de Regressao Logistica. A hipotese era que o custo de
carregamento aumentaria em relacao a um unico pipeline, mas que a inferencia, depois dos modelos
em memoria, continuaria adequada para um prototipo local.

Fonte e protocolo: foram reutilizados, sem modificacao, os cinco pipelines
`logreg/artist/fold_0.joblib` a `fold_4.joblib` treinados na Execucao 19. Eles correspondem aos
cinco folds por artista do benchmark UFMG da Execucao 18. O benchmark continua identificado pelo
SHA-256 `e8768e031d94a1e36c00205d2c35e8a32c3b8d88d31892684a593784d30f868e`, e o manifesto de
folds pelo SHA-256 `c553b978653ad1adee021f72c8d28fffbcf0291fc07436ecf06a0399ea4d74be`.
Nenhum CSV do benchmark foi carregado nesta execucao; o teste de 1.099 letras nao foi reavaliado.
O F1 macro `0,2856` e a acuracia `0,3276` permanecem exclusivamente os resultados congelados da
Execucao 28.

Entrada e privacidade: a CLI recebeu somente uma frase sintetica de 42 caracteres pelo argumento
`--text`. O texto foi limpo em memoria e enviado aos cinco pipelines pela mesma coluna logica
`lyrics`. Artista, titulo, `group_id`, genero verdadeiro e demais metadados nao foram fornecidos.
O relatorio de benchmark registra apenas quantidade de caracteres, genero previsto,
probabilidades e tempos, com `input_text_stored=false`.

Arquitetura: cada membro combina TF-IDF de palavras com unigramas e bigramas, `min_df=2`,
`max_df=0.95`, no maximo 50.000 atributos e Regressao Logistica com pesos de classe balanceados e
semente 42. As probabilidades sao reordenadas segundo os nove rotulos congelados e agregadas por
media aritmetica, isto e, soft voting. Nao houve epoca, early stopping, busca de hiperparametros ou
criterio novo de selecao.

Implementacao:

- `docs/manifests/ufmg_logreg_ensemble_v1.json`: manifesto operacional separado do lacre da
  avaliacao, SHA-256 `46eb33f88825ef170721e9ceca1ee9b233eff6fe8e9a0bfba1850cbde039f96e`;
- `src/predict.py`: resolucao do alias `best` para o ensemble quando os cinco artefatos existem,
  alias explicito `final-ensemble`, validacao de classes, soft voting e medicao de latencia;
- `tests/test_predict.py`: ordem das classes, media das probabilidades, rejeicao de membro
  incompativel e preferencia segura pelo ensemble;
- `README.md` e `docs/model_card.md`: comandos e custo operacional atualizados.

Comando exato de reproducao da medicao:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.predict --model best --verbose --benchmark-runs 100 --benchmark-output results\analysis\ufmg_logreg_ensemble_interactive_benchmark_v1.json --text "Eu canto o amor e a saudade no meu coracao"
```

Resultado na maquina local:

| Medida | Valor |
| --- | ---: |
| Membros carregados | 5 |
| Tamanho total | 18.375.508 bytes (17,524 MiB) |
| Carregamento dos cinco pipelines | 3,310990 s |
| Repeticoes de inferencia | 100 |
| Tempo total das inferencias | 0,422849 s |
| Media por previsao | 0,004228 s |
| Desvio por previsao | 0,001370 s |
| Tempo de parede observado para o comando | aproximadamente 4,54 s |

A frase sintetica foi classificada como `gospel/religioso`, com probabilidade maxima `0,2065`.
Essa previsao serve apenas como teste funcional; nao e uma nova amostra de avaliacao e seu rotulo
nao deve ser interpretado como metrica. O relatorio local foi salvo em
`results/analysis/ufmg_logreg_ensemble_interactive_benchmark_v1.json`, permanece ignorado pelo Git
e possui SHA-256 `d743203a8b2d8da9b6151ffe3be3b998a04488d3fc41b4762661722b03fa27ab`.

Ambiente: Windows 11 `10.0.26200`, Python 3.13.0, AMD Ryzen 7 2700, 16 GB de RAM, joblib 1.5.3,
NumPy 2.5.1 e scikit-learn 1.9.0. A inferencia foi executada em CPU; a GTX 1660 SUPER de 6 GB nao
foi usada por estes pipelines classicos.

Verificacao:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m unittest tests.test_predict -v
.\.venv-bert-cuda\Scripts\python.exe -m compileall -q src tests
.\.venv-bert-cuda\Scripts\python.exe -m unittest discover -s tests -v
```

Os tres testes especificos e os 46 testes da suite completa passaram. A CLI carregou os cinco
artefatos reais e produziu nove probabilidades validas. O relatorio nao contem a frase de entrada e
permanece fora do Git.

Decisao: usar o ensemble dos cinco folds como padrao de `best` quando seus artefatos locais
estiverem disponiveis. Em ambientes sem esses arquivos, preservar o fallback para o baseline
historico e emitir aviso no modo verboso. Em uma futura API, carregar o ensemble uma unica vez na
inicializacao, pois o custo frio de 3,31 s e muito maior que os 4,23 ms medios de inferencia. Esta
etapa conclui a medicao de latencia, tamanho e carregamento pedida para o prototipo.

## Execucao 30 - Integracao Continua e Barreira de Publicacao

Data: 2026-10-02.

Objetivo: validar automaticamente o codigo e impedir que dados, modelos, resultados, credenciais e
documentos de uso interno sejam rastreados pelo Git. Esta e uma etapa de engenharia e
reproducibilidade; nao houve hipotese de desempenho, treinamento, nova divisao ou acesso ao teste
congelado.

Barreira de publicacao: o `.gitignore` ignora todo o conteudo de `data/raw/`, exceto `.gitkeep`,
alem de extensoes de modelos, arquivos de ambiente e credenciais comuns. O script
`scripts/check_repository_hygiene.py` inspeciona os caminhos rastreados e bloqueia `data/external/`,
`data/processed/`, `data/raw/`, `models/`, `results/`, ambientes virtuais, caches, pesos binarios,
nomes comuns de credenciais e documentos de uso interno. Manifestos sem letras, codigo, testes e
documentacao publica continuam permitidos.

Implementacao da CI:

- `.github/workflows/ci.yml`, SHA-256
  `7dd0c9eca7b910c2b1013e867c032042cd6b0b451230469bc1bb79e937cb7193`;
- job de higiene sem instalar dependencias do projeto;
- matriz central em Python 3.11 e 3.13, com `compileall`, imports, `src.predict --help` e 33 testes
  que nao exigem PyTorch;
- suite completa em Python 3.13, com PyTorch para CPU, Transformers e todos os testes;
- permissoes do workflow limitadas a `contents: read`, cancelamento de execucoes obsoletas e
  limites de tempo por job;
- `scripts/check_repository_hygiene.py`, SHA-256
  `12069783848c0bb3d6c386d8f66f5a25d8f0f04f43e8cb1605a706c4375a88ea`, para inspecionar os
  caminhos rastreados;
- `tests/test_repository_hygiene.py`, cobrindo normalizacao de caminhos, bloqueios e excecoes
  publicaveis.

Comandos locais de verificacao:

```powershell
.\.venv-bert-cuda\Scripts\python.exe scripts\check_repository_hygiene.py
.\.venv-bert-cuda\Scripts\python.exe -m compileall -q src tests scripts
.\.venv-bert-cuda\Scripts\python.exe -m unittest -v tests.test_compare_volume_experiments tests.test_error_analysis tests.test_final_comparison tests.test_investigate_kaggle_pop tests.test_predict tests.test_prepare_expanded_protocol tests.test_prepare_kaggle_vagalume tests.test_prepare_ufmg tests.test_prepare_ufmg_benchmark tests.test_preprocessing tests.test_repository_hygiene tests.test_run_final_pipeline tests.test_train_fixed_cv_baselines
.\.venv-bert-cuda\Scripts\python.exe -m unittest discover -s tests -v
```

Resultados: a barreira de higiene passou, `compileall` passou, os 33 testes centrais passaram em
1,899 s e os 49 testes completos passaram em 18,578 s. A sintaxe YAML tambem foi carregada
localmente com PyYAML. Como a maquina local possui apenas Python 3.13, a compatibilidade com Python
3.11 e verificada pela CI.

Ambiente local da verificacao: Windows 11 `10.0.26200`, Python 3.13.0, joblib 1.5.3, NumPy 2.5.1,
scikit-learn 1.9.0 e o ambiente neural ja documentado nas Execucoes 28 e 29. Os testes usam dados
sinteticos e diretorios temporarios; nenhuma letra do benchmark foi carregada pela nova barreira.

## Execucao 31 - Auditoria da cobertura das letras

Data: 2026-10-26.

Objetivo: verificar o trecho de letra recebido pelos modelos e quantificar o truncamento no
benchmark principal. Esta foi uma auditoria somente de leitura: nao houve novo treinamento,
alteracao de folds, selecao de configuracoes nem nova consulta ao teste para avaliar desempenho.
Hipotese operacional: os limites fixos de sequencia preservam o inicio da letra, mas afetam uma
fracao diferente do corpus conforme o tokenizador.

Fonte: `data/processed/ufmg_benchmark_cv5.csv`, 5.372 letras de 652 artistas, SHA-256
`E8768E031D94A1E36C00205D2C35E8A32C3B8D88D31892684A593784D30F868E`. Nenhum filtro,
rotulo ou particao foi alterado nesta auditoria. A coluna `lyrics` foi usada apenas para contar
tokens. `genre`, `group_id` e outros metadados nao foram usados como entrada de modelo.

Procedimento: a CNN e a BiLSTM utilizam `src.neural_models.tokenize`, com palavras convertidas
para minusculas e extraidas por `\b\w+\b`, e `encode_text` conserva os primeiros 300 tokens.
O BERTimbau utiliza o tokenizador salvo em
`models/fixed_cv_bertimbau/ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v2/tokenizer`,
com truncamento a direita em 128 posicoes, das quais duas sao marcadores especiais; portanto,
ate 126 subtokens da letra sao preservados. Letras menores sao preenchidas, nao cortadas. O
TF-IDF nao aplica corte posicional. O limite de 300 veio da configuracao neural anterior; o de
128 integrou a configuracao de ajuste do BERTimbau nos 6 GB de VRAM locais. Nenhum deles foi
otimizado nesta auditoria.

Comando executado na raiz do projeto:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -c "import pandas as pd, numpy as np, json; from transformers import AutoTokenizer; from src.neural_models import tokenize; df=pd.read_csv('data/processed/ufmg_benchmark_cv5.csv'); texts=df.lyrics.astype(str).tolist(); word=np.array([len(tokenize(t)) for t in texts]); tok=AutoTokenizer.from_pretrained('models/fixed_cv_bertimbau/ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v2/tokenizer', local_files_only=True); sub=np.array([len(x) for x in tok(texts, add_special_tokens=False, truncation=False, padding=False)['input_ids']]); f=lambda a,k:{'total_lyrics':len(a),'cut_lyrics':int((a>k).sum()),'cut_pct':round(float((a>k).mean()*100),2),'all_content_tokens':int(a.sum()),'omitted_tokens':int(np.maximum(a-k,0).sum()),'omitted_pct':round(float(np.maximum(a-k,0).sum()/a.sum()*100),2),'median_length':float(np.median(a)),'p90_length':float(np.percentile(a,90)),'median_retained_pct_per_lyric':round(float(np.median(np.minimum(a,k)/a)*100),2)}; print(json.dumps({'word_300':f(word,300),'bert_content_126':f(sub,126),'special_token_count':tok.num_special_tokens_to_add(pair=False),'tokenizer_name':tok.name_or_path},ensure_ascii=False))"
```

Resultado: no limite de 300 palavras, 158 letras (2,94%) sofreriam corte; 20.845 dos 537.208 tokens
de palavras (3,88%) ficam fora. No limite de 126 subtokens de conteudo do BERTimbau, 2.276 letras
(42,37%) sofreriam corte; 267.049 dos 804.535 subtokens (33,19%) ficam fora. As unidades palavra e
subtoken nao sao diretamente comparaveis. Nao foram salvas letras nem predicoes.

Ambiente: Windows 11, Python 3.13.0, pandas 3.0.3, Transformers 5.14.1; auditoria em CPU,
aproximadamente 20,5 s, sem uso de GPU ou novo artefato de modelo.

## Execucao 32 - Catalogo de Modelos para a Plataforma Web

Data: 2026-10-31.

Objetivo: preparar uma interface versionada para que a plataforma web selecione modelos ja
treinados e avaliados sem reabrir o teste congelado. Esta foi uma etapa de integracao e
inferencia; nao houve treinamento, mudanca de hiperparametros, alteracao de folds ou nova
avaliacao de desempenho.

Artefatos publicos criados ou atualizados:

- `docs/manifests/ufmg_logreg_ensemble_v1.json`, agora identificado como `logreg_tfidf`, saida
  probabilistica e modelo recomendado;
- `docs/manifests/ufmg_svm_ensemble_v1.json`, com cinco pipelines do SVM linear, saida por margem
  de decisao e agregacao `mean_decision_score`;
- `docs/manifests/ufmg_web_model_catalog_v1.json`, com a Regressao Logistica como padrao e o SVM
  como segunda opcao.

Os dois modelos usam exatamente os cinco artefatos treinados no protocolo agrupado por artista e
as mesmas nove classes. A Regressao Logistica usa media das probabilidades. O SVM usa media dos
escores retornados por `decision_function`; esses valores nao sao probabilidades e devem ser
rotulados dessa forma na API e no painel. O `model_id` seleciona o artefato, mas nao entra como
caracteristica. A entrada dos classificadores permanece exclusivamente `lyrics`.

Integracao verificada no repositorio web com:

```powershell
$env:LYRICPULSE_MODEL_DIR = (Resolve-Path '..\brazilian-lyrics-genre-classification').Path
.\.venv\Scripts\python.exe -m compileall -q app
.\.venv\Scripts\python.exe -m app.inference.check
```

O catalogo encontrou `logreg_tfidf` e `svm_linear_tfidf`, ambos com os cinco artefatos presentes. O
servidor local respondeu HTTP 200 ao catalogo e a uma classificacao sintetica por modelo: ambos
retornaram `sertanejo`; a Regressao Logistica retornou `probability` e o SVM, `decision_score`. O
servidor foi encerrado depois da verificacao. Nenhuma letra do benchmark, predicao do teste ou dado
privado foi salvo ou consultado. Os resultados numericos exibidos pela plataforma continuam sendo os
valores ja auditados da avaliacao final.

Proximos adaptadores planejados, na ordem de custo e complexidade: CNN; BiLSTM aleatoria; BiLSTM
com GloVe; BERTimbau completo. As familias neurais devem ser carregadas sob demanda e ter tempo,
RAM/VRAM e latencia medidos antes de serem habilitadas no seletor. Por decisao de escopo em
2026-10-31, as configuracoes congelada e parcial do BERTimbau permanecem apenas no registro
historico e nao serao integradas a plataforma nem usadas em novos treinamentos.

## Execucao 33 - Integracao da CNN ao Catalogo da Plataforma Web

Data: 2026-10-31.

Objetivo: cadastrar o ensemble CNN ja avaliado como opcao da plataforma web e validar que um
adaptador independente reproduz a inferencia do executor final. Nao houve novo treinamento,
selecao de hiperparametros nem acesso ao teste congelado.

Fonte e protocolo: foram reutilizados os cinco folds por artista do experimento
`ufmg_benchmark_cv5_neural_balanced_v1/cnn`, com os checkpoints, vocabularios e rotulos ja
auditados na Execucao 28. A entrada continua sendo somente `lyrics`; `group_id`, artista, titulo e
demais metadados nao entram no modelo. O identificador `cnn` apenas seleciona o adaptador na API.

Alteracoes versionaveis neste repositorio:

- criado `docs/manifests/ufmg_cnn_ensemble_v1.json`, com os 15 artefatos locais dos cinco folds;
- incluida a CNN em `docs/manifests/ufmg_web_model_catalog_v1.json`;
- atualizado `docs/model_card.md` para distinguir os tres modelos atualmente executaveis.

Implementacao no repositorio web: adaptador PyTorch autonomo com a mesma expressao regular de
tokenizacao, vocabulario especifico por fold, truncamento definido no checkpoint, arquitetura CNN
e soft voting da avaliacao final. O carregamento e sob demanda e nao importa o codigo deste
repositorio em tempo de execucao.

Verificacao de equivalencia: para o texto sintetico `texto sintetico para validar a integracao da
cnn`, o adaptador web e `src.evaluate_fixed_test.predict_torch_text_fold` produziram exatamente os
mesmos nove escores. Ambos previram `rock`. Os cinco modelos e seus arquivos auxiliares somam
60.779.408 bytes.

Medicao pontual local, em CPU com PyTorch 2.12.0: 4,4222 s para carregar os cinco folds e 0,0320 s
para uma inferencia. Esses valores descrevem apenas esta execucao interativa e nao sao usados para
selecionar modelos.

Comandos principais:

```powershell
$env:LYRICPULSE_MODEL_DIR = (Resolve-Path '..\brazilian-lyrics-genre-classification').Path
.\.venv\Scripts\python.exe -m pytest -q
```

Resultado: a API passou a listar e executar `cnn` sob demanda. Os 27 testes do repositorio web
passaram, incluindo checkpoints sinteticos, equivalencia com o executor original e fluxo HTTP com
`model_id="cnn"`. Permaneceram avisos de depreciacao de FastAPI/TestClient e joblib/NumPy, sem
falhas funcionais. O painel e `/v1/models` responderam HTTP 200 na verificacao local. As metricas
publicadas permanecem as da avaliacao final auditada: F1 macro medio de desenvolvimento 0,1842 e F1
macro do ensemble no teste congelado 0,1848. Nenhuma letra, modelo ou saida volumosa foi adicionada
ao Git.

## Execucao 34 - Integracao da BiLSTM Aleatoria ao Catalogo da Plataforma

Data: 2026-10-31.

Objetivo: cadastrar o ensemble `bilstm_random` como opcao da plataforma e verificar que o
adaptador PyTorch independente reproduz o executor da avaliacao final. Nao houve novo treinamento,
busca de hiperparametros ou acesso ao teste congelado.

Fonte e protocolo: cinco folds por artista do experimento
`ufmg_benchmark_cv5_neural_balanced_v1/bilstm_random`. Cada fold conserva seu proprio vocabulario,
checkpoint e ordem de rotulos. A unica entrada e `lyrics`; o identificador do modelo apenas
seleciona o adaptador da API.

Configuracao recuperada dos checkpoints: arquitetura BiLSTM bidirecional, embeddings de 128
dimensoes aprendidos durante o treinamento, estado oculto de 96 dimensoes, dropout 0,5 e limite de
300 tokens. Os 15 artefatos dos cinco folds somam 61.280.473 bytes.

Alteracoes versionaveis neste repositorio:

- criado `docs/manifests/ufmg_bilstm_random_ensemble_v1.json`;
- incluida `bilstm_random` em `docs/manifests/ufmg_web_model_catalog_v1.json`;
- atualizado `docs/model_card.md` para registrar a quarta opcao executavel.

Verificacao de equivalencia: para o texto sintetico `texto sintetico para validar a integracao da
bilstm`, o adaptador web e `src.evaluate_fixed_test.predict_torch_text_fold` retornaram exatamente
os mesmos nove escores e a classe `samba`. A primeira carga levou 4,3470 s e uma inferencia levou
0,0511 s, em CPU com PyTorch 2.12.0.

As metricas publicadas continuam sendo as ja auditadas: F1 macro medio de desenvolvimento 0,1928,
desvio 0,0092, F1 macro do ensemble no teste congelado 0,2225 e acuracia 0,2493. A suite
automatizada nao foi executada nesta etapa. Nenhum dado, letra ou modelo foi adicionado ao Git.

## Execucao 35 - Integracao da BiLSTM com GloVe ao Catalogo da Plataforma

Data: 2026-11-05.

Objetivo: cadastrar o ensemble `bilstm_glove` como quinta opcao executavel da plataforma e
verificar que o adaptador PyTorch independente reproduz o executor da avaliacao final. Nao houve
novo treinamento, busca de hiperparametros, alteracao de folds ou nova avaliacao no teste
congelado.

Fonte e protocolo: cinco folds por artista do experimento
`ufmg_benchmark_cv5_neural_balanced_v1/bilstm_glove`. Cada fold preserva seu checkpoint,
vocabulario e ordem de rotulos. A unica entrada do classificador continua sendo `lyrics`; o
identificador `bilstm_glove` apenas seleciona o modelo na API.

Configuracao recuperada dos checkpoints: arquitetura BiLSTM bidirecional, embeddings NILC GloVe
de 100 dimensoes ajustados durante o treinamento, estado oculto de 64 dimensoes, dropout 0,6 e
limite de 300 tokens. Os cinco `model.pt`, cinco `vocabulary.json` e cinco `labels.json` somam
47.398.617 bytes e permanecem fora do Git.

Alteracoes versionaveis neste repositorio:

- criado `docs/manifests/ufmg_bilstm_glove_ensemble_v1.json`;
- incluida `bilstm_glove` em `docs/manifests/ufmg_web_model_catalog_v1.json`;
- atualizado `docs/model_card.md` para registrar as cinco opcoes executaveis.

Verificacao de equivalencia: para o texto sintetico
`texto sintetico para validar a integracao da bilstm glove`, o adaptador web e
`src.evaluate_fixed_test.predict_torch_text_fold` retornaram exatamente os mesmos nove escores e
a classe `mpb`. A primeira carga levou 4,2216 s e uma inferencia levou 0,0178 s, em CPU com
PyTorch 2.12.0.

Comando de reproducao da inferencia na raiz do repositorio web:

```powershell
$env:LYRICPULSE_MODEL_DIR = (Resolve-Path '..\brazilian-lyrics-genre-classification').Path
.\.venv\Scripts\python.exe -c "from app.inference.registry import load_registry; from app.inference.predictor import predict; model=load_registry().get('bilstm_glove'); result=predict(model, 'texto sintetico para validar a integracao da bilstm glove'); print(model.manifest.model_id, len(model.members), result.predicted_genre, result.score_type, round(sum(result.scores.values()), 6))"
```

Saida resumida: `bilstm_glove 5 mpb probability 1.0`.

As metricas publicadas continuam sendo as ja auditadas: F1 macro medio de desenvolvimento
0,1898, desvio 0,0203, F1 macro do ensemble no teste congelado 0,2274 e acuracia 0,2448. O teste
congelado nao foi aberto nem recalculado nesta integracao.

Verificacao desta etapa: carregamento real dos cinco folds e comparacao direta, escore a escore, com
o executor original. A suite automatizada nao foi executada nesta etapa. Nenhum dado, letra ou
modelo foi adicionado ao Git. O proximo adaptador planejado e somente o BERTimbau com fine-tuning
completo.

## Execucao 36 - Integracao do BERTimbau Completo ao Catalogo da Plataforma

Data: 2026-11-05.

Objetivo: cadastrar o ensemble `bertimbau_full` como sexta opcao executavel da plataforma e
validar um adaptador de inferencia que preserve o soft voting dos cinco folds sem manter cinco
Transformers simultaneamente em memoria. Nao houve novo treinamento, mudanca de hiperparametros,
alteracao de folds ou nova avaliacao do teste congelado.

Fonte e protocolo: cinco checkpoints da configuracao `bertimbau_full_finetuning`, treinados nos
folds fixos por artista do experimento
`ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v2`. O modelo recebe somente `lyrics`,
truncada nos primeiros 128 subtokens com os marcadores especiais do tokenizador. O identificador
`bertimbau_full` apenas seleciona o artefato na API.

Artefatos locais: cinco `trainable_state.pt`, com 435.788.453 bytes cada, mais rotulos,
tokenizador e configuracao local. O conjunto declarado pelo manifesto soma 2.179.622.143 bytes.
Os checkpoints contem todos os 108.930.057 parametros ajustados e permanecem fora do Git.

Alteracoes versionaveis neste repositorio:

- criado `docs/manifests/ufmg_bertimbau_full_ensemble_v1.json`;
- incluida `bertimbau_full` em `docs/manifests/ufmg_web_model_catalog_v1.json`;
- atualizado `docs/model_card.md` para registrar os seis classificadores executaveis.

Implementacao no repositorio web: o adaptador usa apenas configuracao e tokenizador locais, sem
download nem dependencia do cache da Hugging Face. Cada checkpoint e aberto com mapeamento de
memoria, aplicado a um modelo construido no dispositivo `meta`, executado e liberado antes do
fold seguinte. Uma trava compartilhada serializa inferencias Transformer concorrentes. O
dispositivo pode ser `auto`, `cpu` ou `cuda`; `auto` usa CUDA somente quando o PyTorch instalado
oferece suporte.

A primeira tentativa de inferencia falhou antes de produzir resultado porque os buffers internos
nao persistentes `position_ids` e `token_type_ids` permaneceram no dispositivo `meta`. O adaptador
foi corrigido para materializar explicitamente esses dois buffers antes de mover o modelo para o
dispositivo real. Nenhum checkpoint ou resultado cientifico foi modificado.

Verificacao de equivalencia: para o texto sintetico
`texto sintetico para validar a integracao do bertimbau completo`, a plataforma e
`src.evaluate_fixed_test.predict_bert_fold` produziram exatamente os mesmos nove escores e a
classe `sertanejo`, tanto em CPU com float32 quanto na GTX 1660 SUPER com FP16.

Medicoes pontuais:

- primeira execucao em CPU: 11,3880 s para preparar o adaptador e 11,0187 s para os cinco folds;
- repeticao em CPU com cache de arquivos aquecido: 8,7283 s de preparacao e 4,0861 s de
  inferencia, pico de 838.336.512 bytes e 495.165.440 bytes residentes ao final do processo;
- execucao CUDA: 11,2661 s de preparacao e 8,8467 s de inferencia, pico de 453.343.744 bytes
  alocados e 497.025.024 bytes reservados na GPU.

O ambiente padrao do repositorio web usou Python 3.13, PyTorch 2.12.0 para CPU e Transformers
5.14.1. A verificacao CUDA reutilizou o ambiente experimental com PyTorch 2.12.1+cu126 e a NVIDIA
GeForce GTX 1660 SUPER de 6 GB. Os tempos variam com o cache do sistema e nao sao usados para
selecionar modelos.

Comando principal de reproducao, executado na raiz do repositorio web:

```powershell
$env:LYRICPULSE_MODEL_DIR = (Resolve-Path '..\brazilian-lyrics-genre-classification').Path
$env:LYRICPULSE_TRANSFORMER_DEVICE = 'cpu'
.\.venv\Scripts\python.exe -c "from app.inference.registry import load_registry; from app.inference.predictor import predict; model=load_registry().get('bertimbau_full'); result=predict(model, 'texto sintetico para validar a integracao do bertimbau completo'); print(model.manifest.model_id, len(model.members), result.predicted_genre, result.score_type, round(sum(result.scores.values()), 6))"
```

Saida esperada: `bertimbau_full 5 sertanejo probability 1.0`.

As metricas publicadas continuam sendo as ja auditadas: F1 macro medio de desenvolvimento 0,2336,
desvio 0,0141, F1 macro do ensemble no teste congelado 0,2400 e acuracia 0,3248. O teste congelado
nao foi aberto nem recalculado nesta integracao. O catalogo e a inferencia real foram verificados,
mas a suite automatizada nao foi executada nesta etapa. Nenhum dado, letra ou modelo foi adicionado
ao Git.

## Execucao 37 - Auditoria Diagnostica da Coerencia entre Letras e Rotulos de Genero

Data da execucao: 2026-11-16. Tipo: auditoria descritiva dos dados. Nao houve treino, as metricas
nao foram recalculadas e o teste congelado nao foi aberto.

Contexto: os termos mais caracteristicos por genero, calculados para a tela de analise lexical da
plataforma, nao corresponderam aos rotulos. Em MPB, rap e rock predominaram "senhor", "jesus" e
"gloria"; em gospel/religioso, "baile", "bonde" e "dj". A auditoria verificou se a causa estava no
pipeline ou na fonte.

Dados:
- fonte UFMG `data/external/ufmg/treino_avaliacao.csv`, SHA-256
  `08800062538863feff7384a7ad19e814341fad9553601cb5e7e441e207b4f67f`, 73.687 linhas;
- benchmark `data/processed/ufmg_benchmark_cv5.csv`, somente as 4.273 letras de desenvolvimento.

Colunas usadas: `Letra Tratada`, `Genero` e `Nome da Musica` (este ultimo so para a verificacao de
alinhamento). Nenhuma letra foi transcrita neste registro.

Procedimentos (scripts pontuais em Python e pandas, com saida apenas agregada):

1. Proporcao de letras com vocabulario religioso por rotulo (jesus, senhor, deus, aleluia, cristo,
   louvor, adorar). Algumas dessas palavras tambem ocorrem em letras seculares, entao a medida e
   so indicativa. Calculou-se o mesmo para vocabulario associado ao funk (baile, bonde, novinha,
   favela, mc).
2. Alinhamento titulo-letra: fracao de linhas em que uma palavra do titulo, com 4 letras ou mais,
   ocorre na propria letra. O controle usou a letra da linha anterior.
3. Inspecao de amostras de titulos (sem letras) para alguns rotulos.

Resultados (percentual de letras com vocabulario religioso / de funk):

| Rotulo | Origem: n | Origem: relig. | Origem: funk | Desenv.: n | Desenv.: relig. | Desenv.: funk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| forro | 2.702 | 11,8 | 5,6 | 219 | 9,1 | 3,2 |
| gospel/religioso | 17.174 | 23,4 | 9,2 | 644 | 17,7 | 17,2 |
| mpb | 4.111 | 53,5 | 1,6 | 622 | 78,6 | 1,3 |
| pop | 8.921 | 34,3 | 4,6 | 335 | 51,0 | 2,1 |
| rap | 6.066 | 75,6 | 2,0 | 622 | 75,9 | 0,3 |
| rock | 12.679 | 60,5 | 3,7 | 639 | 81,2 | 4,2 |
| romantico | 7.538 | 25,7 | 4,2 | 350 | 34,0 | 6,3 |
| samba | 1.482 | 34,8 | 4,2 | 230 | 35,7 | 3,5 |
| sertanejo | 3.774 | 14,8 | 3,8 | 612 | 12,6 | 2,1 |

- O alinhamento titulo-letra ficou entre 0,71 e 0,79 em todos os rotulos da origem, contra 0,15 no
  controle deslocado. As letras correspondem as suas musicas; a inconsistencia esta na relacao
  entre musica e rotulo de genero.
- Na amostra de titulos, as musicas rotuladas como rap, rock e MPB que mencionam "jesus" eram
  majoritariamente canticos de louvor. As rotuladas como gospel/religioso eram em grande parte funk
  e musica secular. Uma musica infantil aparece rotulada como sertanejo.
- A inconsistencia ja existe no arquivo de origem; nao foi introduzida pela preparacao do benchmark.

Interpretacao e limitacoes:
- Os rotulos de genero herdados da fonte nao correspondem de forma confiavel ao estilo musical
  usual em parte relevante das classes. Isso ajuda a explicar o F1 macro baixo e a proximidade
  lexical de MPB, rap e rock.
- A auditoria e indicativa: as listas de palavras sao heuristicas, e a inspecao de titulos foi
  amostral.
- Os resultados ja publicados continuam validos como desempenho na tarefa definida pelos rotulos da
  fonte. A interpretacao como reconhecimento de generos musicais deve considerar essa limitacao.
- Corrigir ou rerrotular a base exigiria um novo protocolo e novos experimentos, fora do escopo da
  entrega atual.

## Execucao 38 - Auditoria da Atribuicao de Genero por Artista

Data da execucao: 2026-11-18. Tipo: auditoria descritiva dos dados, complementar a Execucao 37.
Nao houve treino, as metricas nao foram recalculadas e o teste congelado nao foi usado para
nenhuma escolha.

Contexto: verificar se exemplos de registros da base correspondem aos generos indicados.

Dados:
- fonte UFMG `data/external/ufmg/treino_avaliacao.csv`, SHA-256
  `08800062538863feff7384a7ad19e814341fad9553601cb5e7e441e207b4f67f`, 73.687 linhas;
- benchmark `data/processed/ufmg_benchmark_cv5.csv`, SHA-256
  `E8768E031D94A1E36C00205D2C35E8A32C3B8D88D31892684A593784D30F868E`, 5.372 letras.

Colunas usadas: `Nome da Musica`, `ID do Artista`, `Genero` e `Letra Tratada` da origem; `lyrics`
e `genre` do benchmark. A juncao entre benchmark e origem foi feita pelo texto exato da letra
(5.372 de 5.372 letras encontradas). Nenhuma letra foi transcrita neste registro; artistas e
titulos sao informacoes publicas da base.

Procedimentos (scripts pontuais em Python e pandas, saida apenas agregada, `.venv-bert-cuda`):

1. Comparacao, para cada letra distinta da origem, entre o conjunto de generos da letra e o
   conjunto de generos do artista.
2. Lista dos artistas com mais letras em cada rotulo, na origem e no benchmark.
3. Controle da coluna de artista: proporcao de letras de alguns artistas com palavras esperadas
   do proprio repertorio.

Resultados:

- Na origem, 19.027 das 46.827 letras distintas (40,6%) tem mais de um genero, e em 99,7% das
  letras o conjunto de generos e igual ao conjunto do artista. O genero e atribuido ao artista,
  nao a musica.
- No benchmark, os artistas mais frequentes de varios rotulos pertencem a outros generos:
  forro: Anitta, Pabllo Vittar, Rouge, Kelly Key, Wanessa Camargo; rap: Thalles Roberto, Ton
  Carfi, Vineyard Brasil, Discopraise (gospel); rock: Fernandinho, Davi Sacer, Shirley
  Carvalhaes (gospel) e Karol Conka, Flora Matos (rap); sertanejo: A Turma do Balao Magico,
  Backyardigans, Bob Esponja, Turma da Monica, Chiquititas (infantil); mpb: Chitaozinho e Xororo,
  Joao Bosco e Vinicius (sertanejo); pop: Vinicius de Moraes, Wilson Simonal, Racionais MC's;
  samba: Hungria, Ao Cubo (rap), Silva, Supercombo; gospel/religioso: Elba Ramalho, Estakazero,
  Duquinha e Nordestino do Ritmo (forro), alem de artistas gospel.
- Na origem, os artistas de um unico genero rotulados como axe sao de axe (Chiclete com Banana,
  Netinho, E o Tchan), mas os de rap e rock sao majoritariamente gospel (Diante do Trono, Eyshila,
  Hinos SUD) e os de gospel/religioso incluem forro (Wesley Safadao, Jackson do Pandeiro).
- A coluna de artista confere com as letras: 85% das letras de Thalles Roberto e 80% das de
  Fernandinho tem vocabulario religioso; 63% das de Racionais MC's tem "racionais", "periferia" ou
  "mano". O desalinhamento esta no genero atribuido aos artistas.

Interpretacao e limitacoes:
- A identificacao do genero real dos artistas usa conhecimento publico sobre artistas conhecidos;
  nao houve rerrotulagem sistematica. A causa do desalinhamento nao pode ser determinada pelo
  arquivo; segundo a documentacao, os generos vieram das playlists usadas na coleta original.
- O achado amplia a Execucao 37: a inconsistencia nao se limita a parte das faixas, mas afeta a
  maioria das classes por meio do genero atribuido a artistas inteiros. Explica, por exemplo, o
  vocabulario religioso em rap e rock e o F1 mais alto de "sertanejo", composto em grande parte
  por musica infantil.
- Os resultados publicados continuam validos como desempenho na tarefa definida pelos rotulos da
  fonte, mas nao podem ser lidos como reconhecimento dos generos musicais nomeados.

## Execucao 39 - Comparacao Estatistica dos Ensembles no Teste Final

Data da execucao: 2026-11-22. Tipo: analise estatistica das predicoes ja salvas. Nao houve treino,
nova inferencia, recalibracao nem selecao: o teste foi aberto uma unica vez na Execucao 28 e aqui
somente os CSVs de predicao dos ensembles foram relidos. Os resultados sao descritivos e nao alteram
a escolha da Regressao Logistica, feita no desenvolvimento.

Objetivo: medir a incerteza amostral das metricas no teste de 1.099 letras de 129 artistas,
verificar se a vantagem da Regressao Logistica (RL) sobre as outras sete configuracoes e maior do
que essa variacao, informar o piso do acaso e a acuracia top-3.

Hipotese registrada antes da execucao: o McNemar contra o BERTimbau completo nao seria
significativo, porque as acuracias diferem em 3 letras (360 x 357 acertos); a diferenca de F1 macro
poderia ser sustentada pelo bootstrap.

Dados:
- predicoes `results/predictions/fixed_test/ufmg_final_test_ensemble_v1/<configuracao>/ensemble.csv`,
  sem letras, SHA-256: `logreg_tfidf` `d5556dc2a92eda4478318158825f28eb7b25a73ff578998b1ec8da598f68b09c`;
  `svm_linear_tfidf` `04f0cb3ef57bdc5086c338a04687ef342197890b78f0aa2c647b206fbc787be7`;
  `bertimbau_full_finetuning` `aeb698fbe65cb4374d764d09d553c1ad8ce036941bd9d45f5ad3498ca59299c4`;
  `bertimbau_partial_one_layer` `36bb3d63cf355089ace64b915965c83388cfb4d3ef7ce04ceb6a7a26fea61cf7`;
  `bilstm_glove` `9fdc1b0432b2353a8b31aea1403101dc7a573b3b57cf7d190f254576069fc1cc`;
  `bilstm_random` `7448b18bbc79136c4652585fd02cde690733d317b6a342cfefeccb94f99c4be0`;
  `bertimbau_frozen` `428b298b38ce618626b9302c50aa37080fc731c73df90ea0bcf15ed3d9f94fbb`;
  `cnn` `d0ba9a68e1d6396ff6fd6b24f0c9202b2dedea5090b9b00fd374fc75cae6f027`;
- `docs/manifests/ufmg_final_test_outputs_v1.json`, para conferir F1 macro e acuracia;
- `data/processed/ufmg_benchmark_cv5.csv`, SHA-256
  `E8768E031D94A1E36C00205D2C35E8A32C3B8D88D31892684A593784D30F868E`, lido somente nas colunas
  `genre` e `split` para obter as proporcoes do desenvolvimento (4.273 letras: forro 219, gospel/religioso
  644, mpb 622, pop 335, rap 622, rock 639, romantico 350, samba 230, sertanejo 612).

Teste: 1.099 letras de 129 artistas (forro 60, gospel/religioso 156, mpb 178, pop 67, rap 178, rock
161, romantico 98, samba 35, sertanejo 166). Colunas usadas: `lyric_id` (alinhamento), `group_id`
(contagem de artistas e bootstrap por artista), `genre`, `prediction`, `fold` e as nove colunas
`probability_*` (ou `score_*` no SVM). Nenhuma letra foi lida.

Procedimento (modulo novo `src/final_test_statistics.py`, testes em
`tests/test_final_test_statistics.py`):

1. Verificacao: mesmas 1.099 letras e rotulos nos oito arquivos; previsao igual ao maior escore em
   todas as linhas; F1 macro e acuracia recalculados iguais ao manifesto (erro 0) e ao scikit-learn.
2. Bootstrap pareado por letra, como pedido: 1.000 reamostragens com reposicao das 1.099 letras,
   semente 42, o mesmo sorteio para os oito modelos. Em cada sorteio: F1 macro (nove generos, F1
   zero para classe sem acerto), acuracia, top-3 e diferencas RL - modelo. Intervalos de 95% pelos
   percentis 2,5 e 97,5.
3. Sensibilidade: o mesmo bootstrap sorteando artistas (`group_id`) com reposicao e incluindo todas
   as suas letras, porque letras do mesmo artista sao correlacionadas e o teste foi separado por
   artista.
4. McNemar exato (binomial bilateral) sobre os pares discordantes, RL contra cada uma das outras
   sete configuracoes, com ajuste de Holm para as sete comparacoes. Compara acertos (acuracia), nao
   F1 macro.
5. Piso do acaso: sortear o genero na proporcao do desenvolvimento. Valor esperado analitico e
   10.000 simulacoes (semente 42). Top-3 aleatorio: 3/9.
6. Top-3: o genero verdadeiro esta entre as tres maiores probabilidades medias do ensemble (no SVM,
   entre os tres maiores escores medios).

Comando executado na raiz do projeto (padroes: `--resamples 1000 --seed 42 --chance-simulations
10000 --top-k 3`):

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.final_test_statistics
```

Ambiente: Windows 11 Pro, AMD Ryzen 7 2700 (8 nucleos, 16 threads), 15,9 GB de RAM; GPU nao usada.
Python 3.13.0, NumPy 2.5.1, pandas 3.0.3, scikit-learn 1.9.0 e SciPy 1.18.0. Tempo de execucao de
cerca de 5 s.

Resultados no teste (ensembles; IC 95% do bootstrap por letra):

| Configuracao | F1 macro [IC 95%] | Acuracia [IC 95%] | Top-3 [IC 95%] | Dif. F1 RL - modelo [IC 95%] | So RL / so modelo | p McNemar | p Holm |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Regressao Logistica | 0,2856 [0,2569; 0,3132] | 0,3276 [0,3003; 0,3558] | 0,6570 [0,6278; 0,6843] | referencia | - | - | - |
| SVM linear | 0,2611 [0,2340; 0,2885] | 0,3094 [0,2830; 0,3376] | 0,6042 [0,5742; 0,6306] | +0,0245 [+0,0039; +0,0467] | 60 / 40 | 0,0569 | 0,1138 |
| BERTimbau completo | 0,2400 [0,2194; 0,2604] | 0,3248 [0,2994; 0,3521] | 0,6870 [0,6597; 0,7134] | +0,0457 [+0,0146; +0,0772] | 131 / 128 | 0,9011 | 0,9011 |
| BERTimbau parcial | 0,2276 [0,2065; 0,2497] | 0,2939 [0,2675; 0,3203] | 0,6570 [0,6288; 0,6833] | +0,0581 [+0,0259; +0,0895] | 152 / 115 | 0,0274 | 0,0822 |
| BiLSTM GloVe | 0,2274 [0,2027; 0,2524] | 0,2448 [0,2193; 0,2721] | 0,6187 [0,5923; 0,6470] | +0,0583 [+0,0244; +0,0914] | 199 / 108 | 2,3e-07 | 1,6e-06 |
| BiLSTM aleatoria | 0,2225 [0,1965; 0,2460] | 0,2493 [0,2229; 0,2739] | 0,6069 [0,5796; 0,6361] | +0,0631 [+0,0308; +0,0944] | 183 / 97 | 3,1e-07 | 1,8e-06 |
| BERTimbau congelado | 0,2182 [0,1971; 0,2406] | 0,2566 [0,2348; 0,2812] | 0,6133 [0,5823; 0,6424] | +0,0674 [+0,0348; +0,0982] | 183 / 105 | 5,0e-06 | 2,0e-05 |
| CNN | 0,1848 [0,1642; 0,2063] | 0,2639 [0,2384; 0,2903] | 0,6388 [0,6115; 0,6652] | +0,1008 [+0,0688; +0,1294] | 141 / 71 | 1,7e-06 | 8,7e-06 |

Bootstrap por artista (sensibilidade): os intervalos individuais ficaram mais largos (RL:
[0,2292; 0,3238]). As diferencas de F1 macro RL - modelo continuaram acima de zero em todas as sete
comparacoes, mas com limites inferiores proximos de zero contra o SVM ([+0,0021; +0,0443]) e o
BERTimbau completo ([+0,0008; +0,0800]); contra o BERTimbau parcial, [+0,0108; +0,0953].

Interpretacao:
- F1 macro: os sete intervalos da diferenca nao incluem zero no bootstrap por letra; a frase "a
  Regressao Logistica superou o BERTimbau completo em F1 macro" fica sustentada no teste. Contra o
  SVM e o BERTimbau completo, a vantagem e pequena, e no bootstrap por artista o limite inferior
  fica quase em zero.
- Acuracia (McNemar com Holm): a RL difere da CNN, das duas BiLSTMs e do BERTimbau congelado. Nao
  difere do SVM (p Holm 0,1138), do BERTimbau parcial (0,0822) nem do BERTimbau completo (0,9011),
  como previsto: 360 x 357 acertos e 131 x 128 pares discordantes.
- Por genero, os acertos do BERTimbau completo se concentram em menos generos: 310 dos 357 (86,8%)
  estao em sertanejo (134), rap (87), gospel/religioso (58) e forro (31). Ele previu rap 279 vezes
  para 178 letras de rap, previu samba uma unica vez (F1 0) e acertou 9 letras de rock (F1 0,082);
  tres generos ficaram com F1 abaixo de 0,10 (samba, pop 0,070 e rock), contra um na RL (pop
  0,081). A RL distribuiu os acertos: sertanejo 128, gospel/religioso 65, rap 47, rock 35, forro 30,
  mpb 30, romantico 12, samba 7 e pop 6. Por isso, acuracias quase iguais resultam em F1 macro
  menor para o BERTimbau.
- Piso do acaso: o F1 macro esperado ao sortear generos na proporcao do desenvolvimento e 0,1105
  (simulado: 0,1103, IC 95% [0,0923; 0,1288]); com a proporcao exata do teste, 1/9 = 0,1111; com
  sorteio uniforme, 0,1048. O 0,2856 da RL fica 2,59 vezes acima do sorteio proporcional.
- Top-3: a RL coloca o genero correto entre os tres mais provaveis em 65,7% das letras, contra
  33,3% de uma ordenacao aleatoria. O BERTimbau completo teve o maior top-3 (68,7%); a diferenca
  RL - BERTimbau completo foi -0,0300 [-0,0546; -0,0073] no bootstrap por letra, mas incluiu zero
  no bootstrap por artista ([-0,0653; +0,0070]).

Limitacoes: o bootstrap por letra, pedido para a comparacao, ignora a correlacao entre letras do
mesmo artista; por isso foi acompanhado do bootstrap por artista. Os intervalos nao foram
corrigidos para as sete comparacoes; o McNemar foi corrigido por Holm. Todas as estatisticas
dependem dos rotulos herdados da base. Nenhum resultado foi usado para escolher modelo,
hiperparametro ou limiar.

Saidas locais, ignoradas pelo Git:
- `results/analysis/ufmg_final_test_statistics_v1.json` (24.941 bytes), SHA-256
  `a6f7511013096082eabcf06f8aa3d78ecc276d50ba942747505e8e0a79caddd6`;
- `results/metrics/fixed_test/ufmg_final_test_statistics_v1.csv` (4.714 bytes), SHA-256
  `fafb46fa9a734582b09b645c339b094202ed7cfd3cf52d012a1d7c53b822ba85`.

Verificacao: 18 testes novos e a suite completa (67 testes) passaram com
`.\.venv-bert-cuda\Scripts\python.exe -m unittest discover -s tests`;
`scripts/check_repository_hygiene.py` e `git diff --check` sem problemas.

Reproducao: o mesmo comando, com as predicoes da Execucao 28 e o benchmark local, gera os mesmos
arquivos (semente 42).

## Execucao 40 - Verificacao do Formato das Letras Tratadas

Data da execucao: 2026-11-22. Tipo: verificacao descritiva dos dados. Nao houve treino, nenhuma
metrica foi recalculada e o teste nao foi usado para avaliar modelos.

Objetivo: verificar uma das evidencias que podem explicar o desempenho do BERTimbau: o formato do
texto tratado da base.

Dados: `data/processed/ufmg_benchmark_cv5.csv`, SHA-256
`E8768E031D94A1E36C00205D2C35E8A32C3B8D88D31892684A593784D30F868E`, coluna `lyrics` das 5.372
letras, usada somente para contagens agregadas. Nenhuma letra foi transcrita.

Procedimento (script pontual em Python e pandas, `.venv-bert-cuda`, saida apenas agregada):
proporcao de letras com algum caractere acentuado; com pontuacao (`.,!?;:"()[]`) e com apostrofo;
proporcao media de maiusculas entre os caracteres alfabeticos; ocorrencias de "em" ou "de" seguidos
de "o", "a", "os" ou "as" e das contracoes "no", "na", "nos", "nas", "do", "da", "dos" e "das";
ocorrencias de "voce" e "você" e de "nao" e "não".

Resultados:
- 116 das 5.372 letras (2,16%) tem algum caractere acentuado;
- nenhuma letra tem pontuacao ou apostrofo;
- em media, 0,31% dos caracteres alfabeticos sao maiusculos;
- ha 31.929 ocorrencias de "em/de + artigo" e nenhuma das contracoes listadas;
- "voce" aparece 9.909 vezes e "você", nenhuma; "nao", 17.714 vezes e "não", nenhuma.

Interpretacao: a coluna tratada da base remove acentos e pontuacao, quase nao tem maiusculas e
desfaz contracoes ("no" aparece como "em o"). Esse texto difere do portugues natural usado no
pre-treinamento do BERTimbau cased. As outras duas evidencias ja estavam registradas: o limite de
126 subtokens corta 42,37% das letras (Execucao 31), e a terceira e ultima epoca foi escolhida em
todos os folds do ajuste completo (Execucao 26). Os tres fatores nao foram testados isoladamente.

Observacao para a plataforma: a normalizacao da API remove acentos e pontuacao, mas nao desfaz
contracoes nem converte o texto para minusculas. Letras enviadas pela interface ainda podem
diferir do formato de treino. Nenhuma alteracao foi feita na plataforma nesta execucao.

Ambiente: Windows 11 Pro, Python 3.13.0, pandas 3.0.3; execucao em segundos, sem GPU.

## Execucao 41 - Termos de Maior Peso e Matriz de Confusao do Ensemble Final

Data da execucao: 2026-11-22. Tipo: analise de erros descritiva. Nao houve treino, nova inferencia,
recalibracao nem selecao: foram lidos os coeficientes dos cinco modelos ja treinados e as predicoes
salvas da Execucao 28.

Objetivo: apresentar os 10 termos de maior peso por genero na Regressao Logistica, comentar as
maiores confusoes da matriz do ensemble final e refazer a figura da matriz com numeros legiveis.

Dados:
- modelos `models/fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/logreg/artist/fold_{0..4}.joblib`
  (pipelines `tfidf` + `classifier`; vocabularios de 31.735, 33.668, 31.959, 34.385 e 32.891
  termos);
- predicoes `results/predictions/fixed_test/ufmg_final_test_ensemble_v1/logreg_tfidf/ensemble.csv`,
  SHA-256 `d5556dc2a92eda4478318158825f28eb7b25a73ff578998b1ec8da598f68b09c` (1.099 letras, sem
  letras no arquivo).

Procedimento (modulo novo `src/final_test_error_analysis.py`, testes em
`tests/test_final_test_error_analysis.py`):
1. Media dos coeficientes da Regressao Logistica por termo e genero nos cinco folds; termo ausente
   do vocabulario de um fold conta como peso zero. Ordenacao pelo coeficiente medio, com empate
   resolvido pela ordem alfabetica.
2. Matriz de confusao do ensemble normalizada por genero verdadeiro, com porcentagens inteiras e
   fonte de 15 pt nas celulas (14 pt nos rotulos), sem titulo interno; 300 dpi.

Comando executado na raiz do projeto:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.final_test_error_analysis
```

Ambiente: Windows 11 Pro, Python 3.13.0, scikit-learn 1.9.0, joblib 1.5.3, Matplotlib 3.11.1,
pandas 3.0.3; cerca de 8 s, sem GPU.

Termos de maior coeficiente medio (texto tratado da base, sem acentos):

| Genero | 10 termos |
| --- | --- |
| forro | voce, maria, oh oh, amar, voce voce, jogo, sentir, amor amor, amor, encontrar |
| gospel/religioso | ta, mulher, forro, bonde, to, baile, dj, ela, funk, em |
| mpb | senhor, jesus, deus, ti, es, adorar, entregar, ouvir, uncao, clamar |
| pop | deus, viver, ah, sintar, de coracao, precisar, medo, ketu, bm, amar |
| rap | deus, jesus, senhor, jeova, gloria, homem, santo, cristo, eterno, alma |
| rock | deus, senhor, ti, jesus, es, cristo, gloria, presenca, sangue, aleluia |
| romantico | to, ja, voce amor, conta, beijo, mundo, querer, nois, bitch, acontecer |
| samba | ta, chao, voce, refrao, parangole, bambaz, oz, pensar, oz bambaz, querer voce |
| sertanejo | brincar, amigo, pular, legal, crianca, la, comer, menino, turma, voar |

Alguns termos sao nomes de grupos presentes nas letras do treino ("ketu", "parangole", "oz
bambaz"); como o teste tem outros artistas, eles nao ajudam na avaliacao final.

Maiores confusoes no teste (proporcao das letras do genero verdadeiro), iguais as da figura antiga:
romantico -> sertanejo 26% (25 de 98); pop -> sertanejo 22% (15 de 67); samba -> gospel/religioso
29% (10 de 35); rap -> mpb 25% (45 de 178) e rap -> rock 25% (44 de 178); rock -> rap 25% (40 de
161); mpb -> rap 22% (39 de 178); gospel/religioso -> sertanejo 22% (34 de 156).

Verificacao complementar dos artistas dessas confusoes (juncao pelo texto exato da letra com
`data/external/ufmg/treino_avaliacao.csv`; apenas contagens): romantico -> sertanejo veio de O
Teatro Magico (13), Cheiro de Amor (6), Elizeth Cardoso (5) e Melvin Santhana (1); pop -> sertanejo,
de Wilson Simonal (7), System of a Down (3), Marco Brasil (3), Iron Maiden (1) e Twisted Sister (1);
samba -> gospel/religioso, somente de Harmonia do Samba (10); as confusoes entre rap, rock e MPB
envolvem sobretudo ministerios e igrejas (por exemplo, Missionario Shalom, Livres para Adorar e
Igreja Crista Maranata). Das 166 letras de sertanejo do teste, 136 (82%) sao de sete artistas de
musica infantil (A Turma do Balao Magico, Bia Bedran, Castelo Ra-Tim-Bum, Eliana, Lazy Town,
Palavra Cantada e Phineas e Ferb); as outras 30 sao de Gustavo Coimbra (20), Cansei de Ser Sexy
(7), Renan Freixes (2) e Benny Benassi (1).

Interpretacao: o classificador aprendeu o vocabulario associado aos rotulos da base, que
acompanham o artista (Execucoes 37 e 38). Os termos religiosos dominam rap, rock e MPB, os de
festa e funk dominam gospel/religioso, e os infantis dominam sertanejo; as maiores confusoes seguem
esse padrao.

Saidas locais, ignoradas pelo Git:
- `results/analysis/ufmg_final_test_error_analysis_v1.json` (17.442 bytes), SHA-256
  `5ae0e114bbcce6a079bc0539c507586024c771d7956de727ce70af2537cb2bfa`;
- `results/metrics/fixed_test/ufmg_final_test_error_analysis_v1_terms.csv` (3.430 bytes), SHA-256
  `7ff325571e036a81335ac8314db49cc482403fa96fa45d73ec92ce38261b0e53`;
- `results/figures/fixed_test/ufmg_final_test_ensemble_v1/logreg_tfidf/confusion_matrix_normalized_v2.png`
  (536.859 bytes), SHA-256 `2bdd6450e48fe8e2a59343150e0ac1a387d58c40ef64e08d9f5c96b2d1a44de1`.

Verificacao: 7 testes novos e a suite completa (74 testes) passaram; `scripts/check_repository_hygiene.py`
e `git diff --check` sem problemas.
