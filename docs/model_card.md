# Model Card - Classificador de Generos por Letras

## Modelo Principal

| Item | Valor |
| --- | --- |
| Nome | `baseline_tfidf_logreg_word_1_2_final` |
| Arquitetura | TF-IDF de palavras + Logistic Regression |
| N-gramas | unigramas e bigramas |
| Atributos maximos | 50.000 |
| Idioma | portugues |
| Entrada | letra de musica |
| Saida | um de 9 generos |
| Artefato | `models/baseline_tfidf_logreg_word_1_2_final.joblib` |

## Uso Pretendido

O modelo foi desenvolvido para experimentos academicos de classificacao de generos musicais brasileiros usando somente o texto das letras.

Usos adequados:

- reproducao dos experimentos do projeto;
- comparacao entre representacoes textuais;
- demonstracoes e prototipos academicos;
- apoio a analises agregadas do dataset.

O modelo nao deve ser usado como fonte definitiva para catalogacao comercial, atribuicao de autoria, recomendacao musical ou decisoes sobre artistas.

## Dados

O conjunto principal contem 13.320 letras, balanceadas em 1.480 exemplos para cada genero:

- forro;
- gospel/religioso;
- mpb;
- pop;
- rap;
- rock;
- romantico;
- samba;
- sertanejo.

Somente as colunas `lyrics` e `genre` participam do treinamento. Artista, titulo, emocoes e demais metadados nao sao usados como entrada.

Divisao:

| Conjunto | Exemplos |
| --- | ---: |
| Treino | 10.656 |
| Teste | 2.664 |

A divisao e estratificada e usa `random_state=42`.

## Desempenho

| Metrica | Valor |
| --- | ---: |
| Acuracia no teste | 0.2842 |
| Precisao macro | 0.2733 |
| Revocacao macro | 0.2842 |
| F1 macro no teste | 0.2744 |
| F1 macro medio em 5 folds | 0.2668 |
| Desvio do F1 macro em 5 folds | 0.0094 |

O modelo combinado de palavras e caracteres obteve F1 macro 0.2805 no teste externo, mas media inferior na validacao cruzada. Por isso, o modelo de palavras 1-2 permanece como recomendacao principal.

## Experimentos com BERTimbau

O BERTimbau foi avaliado no mesmo conjunto principal e com o mesmo teste de 2.664 letras. O primeiro experimento manteve as 12 camadas do encoder congeladas e treinou somente o classificador em CPU. O segundo liberou a ultima camada do encoder e o classificador, usando CUDA e precisao mista FP16.

| Configuracao | Acuracia | F1 macro | Melhor epoca | Tempo | Parametros treinaveis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoder congelado | 0.2301 | 0.2151 | 10 | 23,7 min | 6.921 |
| Ajuste parcial de uma camada | 0.2485 | 0.2117 | 4 | 42,3 min | 7.094.793 |

O ajuste parcial aumentou a acuracia em 0.0184, mas reduziu o F1 macro em 0.0034. Houve ganhos de F1 em `rap`, `pop`, `forro`, `samba` e `sertanejo`, enquanto `rock` caiu 0.1354. Como F1 macro e a metrica principal, o encoder congelado permanece como melhor configuracao neural e nenhum dos dois resultados altera a recomendacao do TF-IDF.

## Experimento Complementar Kaggle/Vagalume

Uma reproducao ampliada foi executada com letras em portugues do dataset Kaggle/Vagalume. O processamento removeu duplicatas, conflitos de rotulo e rodapes de scraping, alem de separar treino, validacao e teste por artista.

| Configuracao | Exemplos no protocolo | F1 macro teste | F1 macro CV |
| --- | ---: | ---: | ---: |
| 1.480 letras por genero | 13.320 | 0.4766 | 0.5263 |
| 2.440 letras por genero | 21.960 | 0.5048 | 0.5387 |
| Treino expandido, mesmo teste de 2.440 | 75.401 | 0.5460 | nao executada |
| Treino expandido, peso de pop 1,5 | 75.401 | 0.5482 | 0.5724 no split fixo |

O treino expandido usou 72.107 exemplos de treino e validacao e preservou exatamente os 3.294 exemplos de teste do protocolo balanceado. Inicialmente, o F1 macro aumentou 0.0412, mas `pop` caiu 0.0320. Uma busca com 13 candidatos foi feita somente no split de validacao balanceado. O peso de `pop` multiplicado por 1,5 elevou seu F1 no teste de 0.3443 para 0.3795 e o F1 macro de 0.5460 para 0.5482. A principal compensacao foi a queda de 0.0197 no F1 de `romantico`.

Esse resultado e complementar e nao redefine o modelo principal desta model card. No Kaggle/Vagalume, o genero e um metadado do artista, nao uma anotacao individual de cada musica. A diferenca de fonte e de criterio de rotulagem impede comparar esse numero diretamente com o experimento principal.

Na fonte UFMG original, a auditoria encontrou 15.575 letras identicas com rotulos conflitantes. Depois da limpeza e da separacao por artista, expandir o treino de 4.797 para 24.303 exemplos reduziu o F1 macro de 0.2777 para 0.2624. Esse resultado reforca que quantidade sem consistencia de rotulo nao garante ganho.

## Desempenho por Genero

| Genero | F1-score |
| --- | ---: |
| forro | 0.3107 |
| gospel/religioso | 0.2479 |
| mpb | 0.1727 |
| pop | 0.1765 |
| rap | 0.3826 |
| rock | 0.2802 |
| romantico | 0.1181 |
| samba | 0.3908 |
| sertanejo | 0.3902 |

## Limitacoes

- A acuracia e o F1 macro sao baixos para uso como classificador definitivo.
- Letras de generos distintos compartilham temas e vocabulario, especialmente amor, religiosidade e experiencias cotidianas.
- `romantico`, `mpb` e `pop` apresentam os menores resultados.
- O modelo nao recebe audio, ritmo, instrumentacao, epoca, regiao ou contexto do artista.
- A taxonomia de generos vem do dataset e pode conter rotulos subjetivos ou sobrepostos.
- A fonte UFMG original contem grande quantidade de duplicatas com rotulos conflitantes.
- No experimento Kaggle/Vagalume, rotulos no nivel do artista podem nao representar todas as musicas do artista.
- O sistema trunca ou abstrai informacoes estruturais que nao sejam capturadas pelos n-gramas.
- Resultados nao devem ser generalizados automaticamente para letras fora da distribuicao estudada.

## Principais Confusoes

Os pares com mais erros no teste sao:

| Par | Erros |
| --- | ---: |
| rap e rock | 132 |
| forro e sertanejo | 117 |
| forro e gospel/religioso | 112 |
| mpb e rap | 101 |
| forro e romantico | 86 |

O relatorio completo fica em:

```text
results/analysis/relatorio_erros_baseline_tfidf_logreg_word_1_2_final.json
```

## Uso

Gerar os dados processados e o modelo final:

```bash
python -m src.run_final_pipeline
```

Predizer:

```bash
python -m src.predict --text "texto da letra aqui"
```

Analisar erros:

```bash
python -m src.error_analysis
```

## Consideracoes Eticas

Generos musicais sao categorias culturais, historicas e frequentemente hibridas. Uma previsao incorreta nao deve ser interpretada como invalidacao da identidade declarada por artistas ou comunidades. O modelo reflete as escolhas, distribuicoes e possiveis vieses do dataset. Rotulos associados ao artista devem ser interpretados com cuidado adicional, pois nao descrevem necessariamente cada obra individual.
