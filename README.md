# Brazilian Lyrics Genre Classification

Sistema experimental para classificar generos musicais brasileiros usando apenas letras de musicas em portugues.

## Escopo

- Entrada do modelo: somente `lyrics`.
- Saida do modelo: `genre`.
- Metadados como artista, nome da musica, emocoes ou valor numerico nao devem ser usados no treinamento.
- O dataset final esperado fica em `data/raw/letras_generos_balanceado_sem_funk.csv`.
- A base principal remove `funk carioca` e usa 1.480 letras por genero, balanceada pelo tamanho da classe `samba`.

## Estrutura

```text
data/
  raw/
  processed/
models/
results/
  analysis/
  figures/
  metrics/
src/
```

## Instalacao

Crie um ambiente virtual e instale as dependencias:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Para treinar CNN ou LSTM com PyTorch:

```bash
pip install -r requirements-neural.txt
```

Para executar o BERTimbau:

```bash
pip install -r requirements-transformer.txt
```

## Preparar Dados

O arquivo de treino deve conter as colunas:

```csv
lyrics,genre
```

Gerar a base processada:

```bash
python -m src.data
```

O script remove nulos, letras muito curtas, duplicatas exatas e, por padrao, os generos `axe`, `funk carioca`, `pagode` e `trilha sonora` caso aparecam.

## Fluxo Final Recomendado

O fluxo leve de entrega prepara a base principal, treina os dois finalistas classicos, atualiza a recomendacao, executa a analise de erros e salva uma predicao de sanidade:

```bash
python -m src.run_final_pipeline
```

Para reutilizar o CSV processado existente:

```bash
python -m src.run_final_pipeline --skip-data
```

Principais saidas locais:

- `models/baseline_tfidf_logreg_word_1_2_final.joblib`;
- `results/metrics/comparacao_final_classicos.csv`;
- `results/analysis/recomendacao_modelo_final.json`;
- `results/analysis/relatorio_erros_baseline_tfidf_logreg_word_1_2_final.json`;
- `results/analysis/smoke_prediction_best.json`.

## Dataset Kaggle/Vagalume

A branch experimental usa o dataset [Song lyrics from 79 musical genres](https://www.kaggle.com/datasets/neisse/scrapped-lyrics-from-6-genres). Os arquivos originais devem ficar em:

```text
data/external/kaggle_vagalume/artists-data.csv
data/external/kaggle_vagalume/lyrics-data.csv
```

Preparar as letras em portugues, remover duplicatas e gerar uma divisao por artista:

```bash
python -m src.prepare_kaggle_vagalume
```

Saidas locais:

```text
data/processed/kaggle_vagalume_pt_completo.csv
data/processed/kaggle_vagalume_pt_balanceado.csv
data/processed/kaggle_vagalume_split_manifest.csv
results/analysis/kaggle_vagalume_preparation_report.json
```

O dataset balanceado possui as colunas `lyrics`, `genre`, `split` e `group_id`. Somente `lyrics` e usada como entrada do modelo. `split` e `group_id` controlam a separacao por artista e evitam que letras do mesmo artista aparecam em treino e teste.

A limpeza tambem remove rodapes de contribuicao do Vagalume, como `Enviado por`, antes da deduplicacao. A versao auditada possui 84.829 letras elegiveis e gera uma amostra balanceada de 21.960 letras, com 2.440 por genero.

Gerar uma versao limitada a 1.480 letras por genero:

```bash
python -m src.prepare_kaggle_vagalume --max-per-genre 1480 --balanced-output data/processed/kaggle_vagalume_pt_balanceado_1480.csv --report-output results/analysis/kaggle_vagalume_preparation_report_1480.json
```

Treinar o baseline com a divisao predefinida:

```bash
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_balanceado.csv --classifier logreg --experiment-name kaggle_vagalume_pt_2440_cv5 --folds 5
```

Resultados da versao auditada:

| Letras por genero | Acuracia no teste | F1 macro no teste | F1 macro CV |
| ---: | ---: | ---: | ---: |
| 1.480 | 0.4785 | 0.4766 | 0.5263 |
| 2.440 | 0.5067 | 0.5048 | 0.5387 |

O Kaggle/Vagalume permanece como experimento ampliado complementar. Seus rotulos de genero sao associados ao artista, e nao anotados individualmente por musica; por isso, o ganho de desempenho nao e suficiente para substituir metodologicamente a base principal do projeto.

Os CSVs do Kaggle, os dados processados, os modelos e os resultados permanecem fora do Git. O repositorio guarda os scripts e a documentacao necessarios para reproduzir o processamento.

## Benchmark UFMG com Folds Fixos

A base original do projeto vem do [dataset publicado pela UFMG](https://zenodo.org/records/12733931). Para recuperar os identificadores de artista, o arquivo `treino_avaliacao.csv` deve ficar em:

```text
data/external/ufmg/treino_avaliacao.csv
```

Preparar a UFMG com deduplicacao, remocao de conflitos e divisao por artista:

```bash
python -m src.prepare_ufmg
```

O protocolo comum solicitado para a comparacao dos modelos e gerado diretamente da fonte UFMG:

```bash
python -m src.prepare_ufmg_benchmark
```

O processo remove duplicatas e conflitos, limita cada artista a 20 letras e cada genero a no
maximo 800 letras, preservando ao menos uma letra de cada artista. O conjunto final possui 5.372
letras de 652 artistas. O teste externo e separado primeiro por artista e contem 1.099 letras de
129 artistas; o desenvolvimento fica com 4.273 letras de 523 artistas.

O desenvolvimento recebe dois protocolos de cinco folds com `random_state=42`:

- `artist_fold`: `StratifiedGroupKFold`, sem compartilhar artistas entre treino e validacao;
- `song_fold`: `StratifiedKFold`, para medir diretamente o efeito do vazamento por artista.

As linhas de teste recebem fold `-1` e permanecem fora de treinamento, early stopping e selecao
de hiperparametros. O CSV local com letras e salvo em
`data/processed/ufmg_benchmark_cv5.csv` e permanece ignorado pelo Git. O manifesto versionado
`docs/manifests/ufmg_benchmark_cv5.csv` contem somente hashes, genero, split e folds, sem letras.
O `group_id` serve exclusivamente para controlar as divisoes e nunca deve entrar como atributo
dos classificadores.

## Experimento com Treino Expandido

Gerar os protocolos que usam todo o treino disponivel e preservam exatamente o teste balanceado:

```bash
python -m src.prepare_expanded_protocol --full data/processed/ufmg_generos_completo.csv --balanced data/processed/ufmg_generos_balanceado_grupo.csv --output data/processed/ufmg_generos_treino_expandido.csv --report results/analysis/ufmg_expanded_report.json
python -m src.prepare_expanded_protocol
```

Treinar e consolidar a comparacao:

```bash
python -m src.train_baseline --data data/processed/ufmg_generos_balanceado_grupo.csv --classifier logreg --experiment-name ufmg_group_balanced --no-cv
python -m src.train_baseline --data data/processed/ufmg_generos_treino_expandido.csv --classifier logreg --experiment-name ufmg_group_expanded --no-cv
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_balanceado.csv --classifier logreg --experiment-name kaggle_vagalume_pt_volume_balanced --no-cv
python -m src.train_baseline --data data/processed/kaggle_vagalume_pt_treino_expandido.csv --classifier logreg --experiment-name kaggle_vagalume_pt_expanded_train --no-cv
python -m src.compare_volume_experiments
python -m src.investigate_kaggle_pop
```

Resultados com teste identico dentro de cada fonte:

| Fonte | Treino balanceado | F1 balanceado | Treino expandido | F1 expandido | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| UFMG estrita | 4.797 | 0.2777 | 24.303 | 0.2624 | -0.0153 |
| Kaggle/Vagalume | 18.666 | 0.5048 | 72.107 | 0.5460 | +0.0412 |

O ajuste posterior de `pop` comparou 13 configuracoes usando somente o split de validacao balanceado. O treino completo com peso de `pop` multiplicado por 1,5 foi avaliado uma unica vez no teste fixo:

| Configuracao Kaggle/Vagalume | F1 macro | F1 de pop |
| --- | ---: | ---: |
| Balanceada | 0.5048 | 0.3763 |
| Expandida | 0.5460 | 0.3443 |
| Expandida, peso de pop 1,5 | 0.5482 | 0.3795 |

Na UFMG, a auditoria encontrou 15.575 letras duplicadas com rotulos conflitantes. No Kaggle, o peso adicional recuperou `pop` sem perder o ganho global do treino expandido, embora o F1 de `romantico` tenha recuado 0.0197. O experimento demonstra que volume ajuda quando a fonte e o protocolo sao consistentes, mas nao compensa automaticamente desbalanceamento ou ruido de rotulo.

## Treinar Baseline TF-IDF

### Protocolo Atual com Folds Congelados

Executar Regressao Logistica e SVM nos mesmos folds fixos do benchmark UFMG:

```powershell
.\.venv\Scripts\python.exe -m src.train_fixed_cv_baselines --experiment-name ufmg_benchmark_cv5_baselines_v1 --classifiers logreg linearsvc --protocols artist song --folds 5 --random-state 42 --feature-set single --analyzer word --ngram-min 1 --ngram-max 2 --min-df 2 --max-df 0.95 --max-features 50000
```

O executor confere o CSV contra o manifesto, ajusta o TF-IDF somente no treino de cada fold e
salva checkpoints e predicoes OOF. O teste externo nao e avaliado nesta etapa. Resultados de
desenvolvimento:

| Modelo | Protocolo | F1 macro medio | Desvio | Delta sobre artista |
| --- | --- | ---: | ---: | ---: |
| Regressao Logistica | artista | 0.2715 | 0.0217 | - |
| Regressao Logistica | musica | 0.3407 | 0.0119 | +0.0692 |
| SVM linear | artista | 0.2515 | 0.0172 | - |
| SVM linear | musica | 0.3246 | 0.0154 | +0.0731 |

O ganho aparente nos folds por musica indica vazamento de caracteristicas do artista e reforca o
uso dos folds agrupados como referencia principal. A Regressao Logistica salva probabilidades; o
SVM salva escores de decisao nao calibrados. Os artefatos ficam em subdiretorios de
`models/fixed_cv_baselines/` e `results/*/fixed_cv_baselines/`, todos ignorados pelo Git.

### Treinador Historico

Os comandos abaixo reproduzem os experimentos anteriores, que geram suas proprias divisoes e nao
substituem o protocolo de folds congelados.

Treinamento rapido, sem validacao cruzada:

```bash
python -m src.train_baseline --no-cv
```

Treinamento com validacao cruzada k-fold:

```bash
python -m src.train_baseline --folds 5
```

Classificadores disponiveis:

```bash
python -m src.train_baseline --classifier logreg
python -m src.train_baseline --classifier linearsvc
python -m src.train_baseline --classifier nb
```

Exemplos de variacoes do TF-IDF:

```bash
python -m src.train_baseline --experiment-name word_1_1 --ngram-min 1 --ngram-max 1 --no-cv
python -m src.train_baseline --experiment-name word_1_3 --ngram-min 1 --ngram-max 3 --no-cv
python -m src.train_baseline --experiment-name char_wb_3_5_100k --analyzer char_wb --ngram-min 3 --ngram-max 5 --max-features 100000 --no-cv
python -m src.train_baseline --experiment-name word_char --feature-set word-char --no-cv
```

Artefatos gerados:

- modelo em `models/`;
- metricas em `results/metrics/`;
- matriz de confusao em `results/figures/`;
- comparacao de modelos em `results/metrics/comparacao_modelos.csv`.

## Ver Comparacao de Modelos

```bash
python -m src.evaluate --all
```

Gerar a comparacao final de desempenho, tempo e tamanho:

```bash
python -m src.final_comparison
```

Saidas:

- `results/metrics/comparacao_final_modelos.csv`
- `results/figures/comparacao_final_modelos.png`
- `results/analysis/recomendacao_modelo_final.json`

## Analisar Erros

Gerar os principais pares de generos confundidos pelo baseline principal:

```bash
python -m src.error_analysis
```

As tabelas sao salvas em `results/analysis/` e a matriz de confusao normalizada em `results/figures/`.

Para analisar o experimento Kaggle/Vagalume usando seu `split` de teste predefinido:

```bash
python -m src.error_analysis --data data/processed/kaggle_vagalume_pt_balanceado.csv --model baseline_tfidf_logreg_kaggle_vagalume_pt_2440_cv5
python -m src.lexical_analysis --data data/processed/kaggle_vagalume_pt_balanceado.csv --experiment-name kaggle_vagalume_pt_2440
```

## Registro de Experimentos

As etapas de treinamento, configuracoes e metricas ficam registradas em:

```text
docs/registro_treinamento.md
```

As caracteristicas, limitacoes e usos recomendados do modelo final ficam em:

```text
docs/model_card.md
```

## Analise Lexical

```bash
python -m src.lexical_analysis --data data/processed/letras_processadas_balanceado_sem_funk.csv
```

Saidas:

- `results/analysis/top_tfidf_terms_by_genre.csv`
- `results/analysis/top_frequency_terms_by_genre.csv`
- `results/figures/class_distribution.png`
- `results/figures/top_terms_<genero>.png`

## Predizer Genero de Nova Letra

Para a plataforma web, os modelos selecionaveis ficam descritos em
`docs/manifests/ufmg_web_model_catalog_v1.json`. O catalogo contem seis ensembles de cinco folds:
Regressao Logistica com TF-IDF (recomendado e padrao), SVM linear com TF-IDF, CNN, BiLSTM com
embeddings aprendidos, BiLSTM com GloVe e BERTimbau com fine-tuning completo. O SVM combina margens
de decisao, que nao representam probabilidades; os demais combinam probabilidades por soft voting.

Ative primeiro o ambiente virtual no PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Sem informar `--model`, o programa usa o ensemble final dos cinco folds da Regressao Logistica
quando todos os artefatos locais estao disponiveis. Em um ambiente sem esses artefatos, a CLI
mantem compatibilidade e procura o melhor baseline historico local:

```bash
python -m src.predict --text "texto da letra aqui"
```

A saida padrao exibe apenas o nome curto do modelo. Para mostrar o caminho completo e detalhes de resolucao:

```bash
python -m src.predict --verbose --text "texto da letra aqui"
```

Usar o modelo principal recomendado pela comparacao final:

```bash
python -m src.predict --model best --text "texto da letra aqui"
```

O alias explicito do ensemble e `final-ensemble`:

```bash
python -m src.predict --model final-ensemble --text "texto da letra aqui"
```

Medir separadamente o carregamento dos cinco artefatos e a latencia depois que eles ja estao em
memoria, sem salvar a letra informada:

```bash
python -m src.predict --model best --verbose --benchmark-runs 100 --benchmark-output results/analysis/ufmg_logreg_ensemble_interactive_benchmark_v1.json --text "texto sintetico para teste"
```

Na GTX 1660 SUPER local, usando CPU para esse modelo, a Execucao 29 mediu `3,3110 s` para carregar
os cinco pipelines e `0,004228 s` por previsao, em media, depois do carregamento. Os artefatos
somam 18.375.508 bytes (aproximadamente 17,5 MiB).

Ou por arquivo:

```bash
python -m src.predict --file exemplo_letra.txt
```

## Modelos Neurais

### Protocolo Atual com Folds Congelados

Executar CNN, BiLSTM com embeddings aleatorios e BiLSTM com GloVe nos mesmos cinco folds por
artista do benchmark UFMG:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_neural --experiment-name ufmg_benchmark_cv5_neural_balanced_v1 --configurations cnn bilstm_random bilstm_glove --folds 5 --random-state 42 --device cuda --class-weighting balanced --monitor-f1-for-all
```

Os pesos de classe sao calculados somente no treino de cada fold, o vocabulario tambem e ajustado
somente nessa particao e a melhor epoca e selecionada pelo F1 macro de validacao. O teste externo
permanece intocado. Resultados de desenvolvimento:

| Modelo | F1 sem pesos | F1 com pesos | Desvio com pesos | F1 OOF com pesos | Acuracia OOF |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.1814 | 0.1842 | 0.0168 | 0.2004 | 0.2408 |
| BiLSTM aleatoria | 0.1598 | 0.1928 | 0.0092 | 0.1949 | 0.2176 |
| BiLSTM com GloVe | 0.1834 | 0.1898 | 0.0203 | 0.1946 | 0.2081 |

A rodada sem pesos foi preservada como diagnostico: nela, as redes praticamente deixaram de
prever algumas classes minoritarias. Como F1 macro e a metrica principal, a configuracao com
pesos balanceados e selecao por F1 foi congelada como referencia neural para a futura avaliacao
do teste. Checkpoints, probabilidades OOF, metricas e figuras ficam em
`models/fixed_cv_neural/` e `results/*/fixed_cv_neural/`, fora do Git.

### BERTimbau Congelado nos Folds Fixos

O executor do protocolo comum extrai uma unica vez os vetores do encoder congelado para o
desenvolvimento e treina apenas a cabeca de classificacao dentro de cada fold. O cache nao inclui
o teste externo e permanece fora do Git.

Piloto validado no fold 0:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.train_fixed_cv_bertimbau --experiment-name ufmg_benchmark_cv5_bertimbau_frozen_balanced_pilot_fold0_v1 --folds 5 --fold-indices 0 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --encoder-batch-size 32 --classifier-batch-size 256 --epochs 20 --learning-rate 0.001 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 4 --class-weighting balanced
```

O fold atingiu F1 macro `0.2015` e acuracia `0.2155`, selecionando a epoca 11. Foram treinados
somente 6.921 dos 108.930.057 parametros. O pico de VRAM reservada foi 616 MiB durante a extracao
dos vetores, e o teste permaneceu intocado. Esse numero valida o pipeline, mas ainda nao representa
a media da validacao cruzada.

Os cinco folds foram executados com a mesma configuracao, sem `--fold-indices` e com um nome novo:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau --experiment-name ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1 --folds 5 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --encoder-batch-size 32 --classifier-batch-size 256 --epochs 20 --learning-rate 0.001 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 4 --class-weighting balanced
```

O F1 macro medio foi `0.2209 +/- 0.0174` e o F1 OOF consolidado, `0.2230`. Cada um dos cinco
folds usou somente artistas de desenvolvimento, com zero sobreposicao entre treino e validacao;
o teste de 1.099 letras continua reservado. O resultado supera CNN e BiLSTM neste benchmark,
mas nao a Regressao Logistica (`0.2715`) nem o SVM (`0.2515`).

### BERTimbau Parcial e Fine-Tuning Completo nos Folds Fixos

O ajuste parcial de uma camada e o fine-tuning completo usam os mesmos folds por artista, pesos
balanceados calculados somente no treino e selecao por F1 macro da validacao. Executar o ajuste
completo congelado:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -u -m src.train_fixed_cv_bertimbau_full --experiment-name ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v2 --folds 5 --fold-indices 0 1 2 3 4 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 4 --gradient-accumulation-steps 8 --epochs 3 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

Resultados no desenvolvimento, sem avaliar o teste externo:

| Configuracao | F1 macro medio | Desvio | F1 OOF | Acuracia OOF | Parametros treinaveis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoder congelado | 0.2209 | 0.0174 | 0.2230 | 0.2467 | 6.921 |
| Ultima camada ajustada | 0.2133 | 0.0175 | 0.2164 | 0.2595 | 7.094.793 |
| **Fine-tuning completo** | **0.2336** | **0.0141** | **0.2384** | **0.2996** | **108.930.057** |

O ajuste completo superou o encoder congelado nos cinco folds e passa a ser a configuracao
Transformer selecionada. A rodada levou 2,93 horas na GTX 1660 SUPER, reservou no maximo
2.030 MiB pelo PyTorch e gerou 2,029 GiB em cinco checkpoints. Ainda ficou abaixo da Regressao
Logistica (`0.2715`) e do SVM (`0.2515`) em F1 macro medio. O teste final de 1.099 letras continua
fechado durante treinamento e selecao; os numeros acima nao sao metricas de teste.

### Avaliacao Final e Ensembles

O executor final esta implementado em `src.evaluate_fixed_test`. A configuracao versionada
`docs/manifests/ufmg_final_evaluation_v1.json` fixa os cinco folds e oito configuracoes: Regressao
Logistica, SVM linear, CNN, duas BiLSTMs e as tres variantes do BERTimbau. O arquivo
`docs/manifests/ufmg_final_evaluation_artifacts_v1.json` lacra por SHA-256 os checkpoints,
relatorios de treino, codigo de inferencia e arquivos de dependencias.

Validar o lacre sem carregar o benchmark:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --validate-lock
```

Carregar o fold 0 de cada configuracao e testar a inferencia somente com texto sintetico:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --preflight-artifacts --device auto
```

Para uma nova versao de artefatos, gerar outro lacre sem sobrescrever o atual:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --prepare-lock --config docs/manifests/ufmg_final_evaluation_v2.json --lock docs/manifests/ufmg_final_evaluation_artifacts_v2.json
```

Modelos probabilisticos usam soft voting pela media aritmetica das probabilidades. O SVM usa a
media dos escores brutos de decisao, declarada explicitamente como tal. Resultados dos modelos de
cada fold serao apenas descritivos; o teste nao pode selecionar modelo, fold ou hiperparametro.

O comando abaixo foi executado uma unica vez em 2026-10-02. Ele exige uma confirmacao literal
para reduzir o risco de acesso acidental e nao deve ser repetido sob o mesmo nome de experimento:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.evaluate_fixed_test --execute-final-test --confirm-final-test FINAL_TEST_LOCKED --device cuda --experiment-name ufmg_final_test_ensemble_v1
```

Na Execucao 27, o lacre validou 100 artefatos (2,356 GiB) e o preflight real passou nas oito
configuracoes com saida `[1, 9]`. Nenhuma linha do benchmark ou do teste final foi carregada.

Na Execucao 28, o teste congelado foi aberto uma unica vez. Resultados:

| Configuracao | F1 medio dos 5 modelos | Desvio | F1 do ensemble | Acuracia do ensemble | Delta vs. media |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Regressao Logistica TF-IDF** | **0.2665** | **0.0083** | **0.2856** | **0.3276** | **+0.0191** |
| SVM linear TF-IDF | 0.2584 | 0.0049 | 0.2611 | 0.3094 | +0.0028 |
| BERTimbau completo | 0.2460 | 0.0123 | 0.2400 | 0.3248 | -0.0061 |
| BERTimbau parcial | 0.2315 | 0.0103 | 0.2276 | 0.2939 | -0.0039 |
| BiLSTM GloVe | 0.1868 | 0.0295 | 0.2274 | 0.2448 | +0.0405 |
| BiLSTM aleatoria | 0.1966 | 0.0089 | 0.2225 | 0.2493 | +0.0260 |
| BERTimbau congelado | 0.2228 | 0.0066 | 0.2182 | 0.2566 | -0.0045 |
| CNN | 0.1807 | 0.0194 | 0.1848 | 0.2639 | +0.0041 |

A familia selecionada no desenvolvimento permaneceu em primeiro lugar. O soft voting da
Regressao Logistica superou a media dos cinco modelos em `0.0191` e o melhor fold individual em
`0.0098`. O BERTimbau completo continuou sendo o melhor Transformer, mas a media de suas
probabilidades reduziu o F1 em `0.0061` em relacao a media dos modelos individuais.

A auditoria independente recalculou as metricas e os ensembles em 48 CSVs, todos com 1.099 IDs
unicos e sem a coluna `lyrics`. Tambem validou 48 matrizes de confusao, erro maximo de soma de
probabilidades de `1,60e-7` e erro maximo de reagrupamento de `6,66e-16`. O manifesto agregado e
`docs/manifests/ufmg_final_test_outputs_v1.json`; os arquivos detalhados continuam locais em
`results/`.

### Treinadores Historicos

Os modulos `src.train_cnn` e `src.train_lstm` implementam modelos PyTorch. O dispositivo e escolhido automaticamente, usando CPU quando CUDA nao esta disponivel.

Treinar CNN:

```bash
python -m src.train_cnn --epochs 8
```

Treinar LSTM:

```bash
python -m src.train_lstm --epochs 8
```

Treinar LSTM com GloVe NILC pre-treinado:

```bash
python -m src.train_lstm --experiment-name lstm_pytorch_nilc_glove_100d --pretrained-embeddings nilc-glove-100d --embedding-dim 100 --epochs 8
```

Treinar a configuracao regularizada, selecionando pelo F1 macro:

```bash
python -m src.train_lstm --experiment-name lstm_pytorch_nilc_glove_100d_tuned --pretrained-embeddings nilc-glove-100d --embedding-dim 100 --hidden-dim 64 --dropout 0.6 --weight-decay 0.02 --label-smoothing 0.05 --gradient-clip 1.0 --monitor valid_f1_macro --patience 3 --epochs 10
```

Predizer com a CNN:

```bash
python -m src.predict --model cnn_pytorch --text "texto da letra aqui"
```

Predizer com a LSTM bidirecional:

```bash
python -m src.predict --model lstm_pytorch --text "texto da letra aqui"
```

Treinar BERTimbau com o encoder congelado:

```bash
python -m src.train_bertimbau --experiment-name bertimbau_base_frozen --epochs 20 --batch-size 64 --classifier-batch-size 256 --max-len 128 --learning-rate 0.001 --trainable-encoder-layers 0 --cache-frozen-features --patience 4 --device cpu
```

Para usar a GPU NVIDIA em um ambiente isolado no Windows:

```powershell
python -m venv .venv-bert-cuda
.\.venv-bert-cuda\Scripts\python.exe -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv-bert-cuda\Scripts\python.exe -m pip install -r requirements-transformer.txt
```

Treinar apenas a ultima camada do encoder em CUDA com precisao mista:

```powershell
.\.venv-bert-cuda\Scripts\python.exe -m src.train_bertimbau --experiment-name bertimbau_base_partial_1_cuda --epochs 5 --batch-size 32 --gradient-accumulation-steps 1 --max-len 128 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --trainable-encoder-layers 1 --mixed-precision fp16 --device cuda --log-every-steps 50
```

| Configuracao BERTimbau | Acuracia | F1 macro | Tempo | Parametros treinaveis | Dispositivo |
| --- | ---: | ---: | ---: | ---: | --- |
| Encoder congelado | 0.2301 | 0.2151 | 23,7 min | 6.921 | CPU |
| Ultima camada ajustada | 0.2485 | 0.2117 | 42,3 min | 7.094.793 | CUDA/FP16 |

O ajuste parcial foi selecionado na epoca 4, com F1 macro de validacao 0.2331. Ele elevou a acuracia de teste em 0.0184, mas reduziu o F1 macro em 0.0034; a principal perda ocorreu em `rock`. Assim, o BERTimbau congelado continua sendo o melhor neural pela metrica principal. O treinamento tambem aceita `--gradient-checkpointing` para configuracoes que precisem reduzir o uso de memoria.

Predizer com BERTimbau:

```bash
python -m src.predict --model bertimbau_base_frozen --text "texto da letra aqui"
```

O script permite liberar mais camadas com `--trainable-encoder-layers N`, mas cada camada adicional aumenta o custo e deve ser tratada como um novo experimento, sem usar o teste para escolher a configuracao.

Proximas etapas sugeridas:

1. Manter o fine-tuning completo congelado como configuracao Transformer selecionada.
2. Preservar e revisar o lacre validado do executor de teste e ensemble.
3. Preservar a avaliacao unica concluida, sem repetir ou ajustar modelos pelo teste.
4. Levar as tabelas consolidadas e a discussao de custos para o TCC.

## Recomendacao

No benchmark final por artista, a recomendacao cientifica e o ensemble dos cinco modelos de
Regressao Logistica com TF-IDF de palavras 1-2. A familia foi escolhida no desenvolvimento e
permaneceu lider no teste congelado, com F1 macro `0.2856`. O ensemble exige cinco artefatos
somando 17,5 MiB e levou 0,947 s para processar em serie as 1.099 letras, sem contar 4,208 s de
carregamento inicial.

Na comparacao original, o modelo recomendado tambem era TF-IDF de palavras 1-2 com Regressao
Logistica. Aquele resultado usava outra divisao e permanece apenas como referencia historica.

O TF-IDF combinado de palavras e caracteres obteve o maior F1 macro no teste externo, mas teve media inferior na validacao cruzada e custo maior. O BERTimbau congelado foi o melhor neural, ainda abaixo dos modelos classicos.

No experimento complementar Kaggle/Vagalume, o treino balanceado chegou a F1 macro 0.5048, o treino expandido atingiu 0.5460 e o ajuste de peso de `pop` chegou a 0.5482 no mesmo teste. Esses numeros nao substituem diretamente o resultado principal porque a fonte, a rotulagem por artista e a divisao por grupos sao diferentes.

O resultado historico sera preservado, mas a conclusao final do TCC deve usar o protocolo comum
por artista e distinguir claramente desenvolvimento, teste congelado e ensemble.

## Validacao de Sanidade

Antes de publicar alteracoes, execute:

```bash
python -m src.prepare_ufmg_benchmark
python -m compileall src tests
python -m unittest discover -s tests -v
python -m src.run_final_pipeline --skip-data
python -m src.predict --text "Eu canto o amor e a saudade no meu coracao"
python -m src.error_analysis --top 5
```

## Integracao Continua

O workflow `.github/workflows/ci.yml` executa:

- verificacoes centrais em Python 3.11 e 3.13;
- `compileall`, imports e ajuda da CLI;
- suite completa em Python 3.13 com PyTorch para CPU e Transformers;
- bloqueio de datasets, modelos, resultados, documentos privados e arquivos comuns de
  credenciais rastreados pelo Git.

Executar localmente a barreira de publicacao:

```bash
python scripts/check_repository_hygiene.py
```

Os CSVs historicos em `data/raw/` continuam disponiveis apenas no computador local e sao
ignorados pelo Git. Remover arquivos da versao atual nao os apaga do historico de commits; uma
eventual reescrita desse historico exige decisao separada sobre licenca e compatibilidade com os
clones existentes.

## Observacao Sobre Reprodutibilidade

O benchmark UFMG atual usa `random_state=42`, teste externo por artista e dois conjuntos fixos de
cinco folds: agrupados por artista para a comparacao principal e estratificados por musica para o
diagnostico de vazamento. O Kaggle/Vagalume tambem usa grupos de artista para impedir que o mesmo
artista atravesse treino, validacao e teste.

Dados processados, modelos, figuras, metricas e relatorios sao artefatos locais ignorados pelo Git. JSONs historicos podem registrar caminhos absolutos da maquina em que foram gerados; o pipeline nao depende desses caminhos para executar novamente.
