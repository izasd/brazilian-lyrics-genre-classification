# Model Card - Classificador de Generos por Letras

## Modelo Principal

| Item | Valor |
| --- | --- |
| Nome | `ufmg_final_test_ensemble_v1/logreg_tfidf` |
| Arquitetura | 5 modelos TF-IDF de palavras + Regressao Logistica |
| Agregacao | soft voting pela media das probabilidades |
| N-gramas | unigramas e bigramas |
| Atributos maximos | 50.000 |
| Idioma | portugues |
| Entrada | letra de musica |
| Saida | um de 9 generos |
| Artefatos | `models/fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/logreg/artist/` |

Esta e a recomendacao cientifica final. A familia foi selecionada pela maior media no
desenvolvimento agrupado por artista (`0.2715`) e permaneceu lider na avaliacao unica do teste
congelado. Seu ensemble obteve F1 macro `0.2856`, sem usar o teste para escolher folds ou ajustar
hiperparametros. O artefato historico `baseline_tfidf_logreg_word_1_2_final` continua disponivel
para o prototipo antigo, mas nao representa o protocolo final.

## Catalogo da Plataforma

A plataforma web usa `docs/manifests/ufmg_web_model_catalog_v1.json`. Regressao Logistica, SVM
linear, CNN, BiLSTM com embeddings aprendidos desde a inicializacao aleatoria, BiLSTM com GloVe e
BERTimbau com fine-tuning completo sao opcoes executaveis e combinam os cinco folds por artista.
Regressao Logistica, CNN, as duas BiLSTMs e BERTimbau usam media de probabilidades; o SVM usa
media de margens de decisao, que nao devem ser interpretadas como probabilidades. As variantes
congelada e parcial do BERTimbau permanecem apenas no historico do benchmark.

## Uso Pretendido

O modelo foi desenvolvido para experimentos academicos de classificacao de generos musicais brasileiros usando somente o texto das letras.

Usos adequados:

- reproducao dos experimentos do projeto;
- comparacao entre representacoes textuais;
- demonstracoes e prototipos academicos;
- apoio a analises agregadas do dataset.

O modelo nao deve ser usado como fonte definitiva para catalogacao comercial, atribuicao de autoria, recomendacao musical ou decisoes sobre artistas.

## Dados

O benchmark final contem 5.372 letras de 652 artistas. O desenvolvimento possui 4.273 letras de
523 artistas e o teste congelado, 1.099 letras de outros 129 artistas. A separacao principal e
por artista, sem grupos compartilhados. Somente `lyrics` entra nos modelos; `genre` e o alvo e os
demais campos servem exclusivamente para divisao e auditoria.

### Base Historica

O conjunto historico contem 13.320 letras, balanceadas em 1.480 exemplos para cada genero:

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

## Desempenho Historico

| Metrica | Valor |
| --- | ---: |
| Acuracia no teste | 0.2842 |
| Precisao macro | 0.2733 |
| Revocacao macro | 0.2842 |
| F1 macro no teste | 0.2744 |
| F1 macro medio em 5 folds | 0.2668 |
| Desvio do F1 macro em 5 folds | 0.0094 |

O modelo combinado de palavras e caracteres obteve F1 macro 0.2805 no teste externo, mas media inferior na validacao cruzada. Por isso, o modelo de palavras 1-2 permanece como recomendacao principal.

## Experimentos Historicos com BERTimbau

O BERTimbau foi avaliado no mesmo conjunto principal e com o mesmo teste de 2.664 letras. O primeiro experimento manteve as 12 camadas do encoder congeladas e treinou somente o classificador em CPU. O segundo liberou a ultima camada do encoder e o classificador, usando CUDA e precisao mista FP16.

| Configuracao | Acuracia | F1 macro | Melhor epoca | Tempo | Parametros treinaveis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoder congelado | 0.2301 | 0.2151 | 10 | 23,7 min | 6.921 |
| Ajuste parcial de uma camada | 0.2485 | 0.2117 | 4 | 42,3 min | 7.094.793 |

O ajuste parcial aumentou a acuracia em 0.0184, mas reduziu o F1 macro em 0.0034. Houve ganhos de F1 em `rap`, `pop`, `forro`, `samba` e `sertanejo`, enquanto `rock` caiu 0.1354. Como F1 macro e a metrica principal, o encoder congelado permanece como melhor configuracao neural e nenhum dos dois resultados altera a recomendacao do TF-IDF.

## Benchmark Atual por Artista

O benchmark atual reconstruiu a fonte UFMG, removeu duplicatas e conflitos e separou artistas
antes da modelagem. O desenvolvimento possui 4.273 letras de 523 artistas em cinco folds fixos;
o teste externo possui 1.099 letras de outros 129 artistas. Somente `lyrics` entra nos modelos;
`group_id` e os folds servem exclusivamente para divisao e auditoria.

| Modelo | F1 macro medio | Desvio | F1 OOF | Acuracia OOF |
| --- | ---: | ---: | ---: | ---: |
| Regressao Logistica TF-IDF | **0.2715** | 0.0217 | 0.2721 | 0.3077 |
| SVM linear TF-IDF | 0.2515 | 0.0172 | 0.2529 | 0.2986 |
| **BERTimbau completo** | **0.2336** | **0.0141** | **0.2384** | **0.2996** |
| BERTimbau congelado | 0.2209 | 0.0174 | 0.2230 | 0.2467 |
| BERTimbau parcial | 0.2133 | 0.0175 | 0.2164 | 0.2595 |
| BiLSTM aleatoria | 0.1928 | 0.0092 | 0.1949 | 0.2176 |
| BiLSTM GloVe | 0.1898 | 0.0203 | 0.1946 | 0.2081 |
| CNN | 0.1842 | 0.0168 | 0.2004 | 0.2408 |

O fine-tuning completo treinou os 108.930.057 parametros por tres epocas, com 128 subtokens,
lote fisico 4, acumulacao 8, FP16 e gradient checkpointing. Ele superou o BERTimbau congelado
nos cinco folds, com ganho medio de `0.0127`, e passa a ser a configuracao Transformer
selecionada. Ainda nao supera os dois baselines classicos em F1 macro. Seus cinco checkpoints
ocupam 2,029 GiB e a rodada levou 2,93 horas na GTX 1660 SUPER.

No OOF do BERTimbau completo, `samba` obteve F1 `0.0076` e `romantico`, `0.0984`. Portanto, o
ganho medio nao elimina o desempenho muito baixo em classes minoritarias. Como todos os folds
selecionaram a terceira e ultima epoca, o limite de tres epocas tambem deve ser tratado como uma
limitacao, sem prolongar o treino depois de observar estas validacoes.

### Teste Final e Ensembles

O teste foi avaliado uma unica vez em 2026-10-02, depois do congelamento de configuracoes,
checkpoints e codigo. Os resultados individuais abaixo sao a media dos cinco modelos treinados;
o melhor fold observado no teste e somente descritivo.

| Modelo | F1 individual medio | Desvio | F1 ensemble | Acuracia ensemble | Delta ensemble |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Regressao Logistica TF-IDF** | **0.2665** | **0.0083** | **0.2856** | **0.3276** | **+0.0191** |
| SVM linear TF-IDF | 0.2584 | 0.0049 | 0.2611 | 0.3094 | +0.0028 |
| BERTimbau completo | 0.2460 | 0.0123 | 0.2400 | 0.3248 | -0.0061 |
| BERTimbau parcial | 0.2315 | 0.0103 | 0.2276 | 0.2939 | -0.0039 |
| BiLSTM GloVe | 0.1868 | 0.0295 | 0.2274 | 0.2448 | +0.0405 |
| BiLSTM aleatoria | 0.1966 | 0.0089 | 0.2225 | 0.2493 | +0.0260 |
| BERTimbau congelado | 0.2228 | 0.0066 | 0.2182 | 0.2566 | -0.0045 |
| CNN | 0.1807 | 0.0194 | 0.1848 | 0.2639 | +0.0041 |

O ensemble recomendado ocupou 17,5 MiB em cinco pipelines. Em lote, processou as 1.099 letras em
0,947 s (`0,000862` s por letra), alem de 4,208 s para carregar os cinco artefatos. O BERTimbau
completo levou 263,5 s para a inferencia serial dos cinco modelos, reservou no maximo 556 MiB de
VRAM e usa 2.078,7 MiB em checkpoints locais. As medidas de tamanho do relatorio nao incluem o
modelo-base BERTimbau de 438.445.406 bytes armazenado no cache e compartilhado pelas variantes.

F1 por classe do ensemble recomendado:

| Genero | F1 |
| --- | ---: |
| forro | 0.3750 |
| gospel/religioso | 0.4140 |
| mpb | 0.1993 |
| pop | 0.0811 |
| rap | 0.2919 |
| rock | 0.2349 |
| romantico | 0.1412 |
| samba | 0.2295 |
| sertanejo | 0.6038 |

A auditoria recalculou todas as metricas e confirmou 48 CSVs com 1.099 IDs unicos, zero letras e
agregacao numericamente identica. O manifesto publico e
`docs/manifests/ufmg_final_test_outputs_v1.json`.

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

## Desempenho Historico por Genero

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
- Na fonte UFMG, o genero e atribuido ao artista, e nao a cada musica: letras religiosas predominam nos rotulos rap, rock e MPB, e o rotulo sertanejo do teste e formado principalmente por musica infantil (Execucoes 37, 38 e 41 do registro). As metricas medem a concordancia com esses rotulos, e nao o reconhecimento dos generos musicais que eles nomeiam.
- Mesmo no protocolo UFMG limpo e agrupado, o BERTimbau completo quase nao reconheceu `samba`.
- No teste final, o ensemble recomendado ainda teve F1 `0.0811` em `pop` e `0.1412` em `romantico`.
- O teste final foi usado uma unica vez; seus resultados nao autorizam nova busca de configuracao.
- No experimento Kaggle/Vagalume, rotulos no nivel do artista podem nao representar todas as musicas do artista.
- O sistema trunca ou abstrai informacoes estruturais que nao sejam capturadas pelos n-gramas.
- Resultados nao devem ser generalizados automaticamente para letras fora da distribuicao estudada.

## Principais Confusoes Historicas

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

Quando os cinco checkpoints locais estao presentes, `best` usa o soft voting final. O alias
explicito e `final-ensemble`. A medicao interativa da Execucao 29 registrou carregamento de
`3,3110 s` e media de `0,004228 s` por previsao em 100 repeticoes, depois do carregamento:

```bash
python -m src.predict --model final-ensemble --benchmark-runs 100 --text "texto sintetico para teste"
```

O custo de carregamento ocorre uma vez por processo; uma API deve manter o ensemble em memoria,
em vez de recarrega-lo a cada requisicao.

Analisar erros:

```bash
python -m src.error_analysis
```

## Consideracoes Eticas

Generos musicais sao categorias culturais, historicas e frequentemente hibridas. Uma previsao incorreta nao deve ser interpretada como invalidacao da identidade declarada por artistas ou comunidades. O modelo reflete as escolhas, distribuicoes e possiveis vieses do dataset. Rotulos associados ao artista devem ser interpretados com cuidado adicional, pois nao descrevem necessariamente cada obra individual.
