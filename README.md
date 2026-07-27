# Brazilian Lyrics Genre Classification

Sistema experimental para classificar generos musicais brasileiros usando apenas letras de musicas em portugues. O projeto segue o briefing do TCC em `prompt_codex_sistema_classificacao.md`.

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

## Experimento com Treino Expandido

A base original do projeto vem do [dataset publicado pela UFMG](https://zenodo.org/records/12733931). Para recuperar os identificadores de artista, o arquivo `treino_avaliacao.csv` deve ficar em:

```text
data/external/ufmg/treino_avaliacao.csv
```

Preparar a UFMG com deduplicacao, remocao de conflitos e divisao por artista:

```bash
python -m src.prepare_ufmg
```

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

Ative primeiro o ambiente virtual no PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Sem informar `--model`, o programa usa a recomendacao final quando disponivel ou o melhor baseline encontrado localmente:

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

Ou por arquivo:

```bash
python -m src.predict --file exemplo_letra.txt
```

## Modelos Neurais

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

1. Avaliar manualmente uma amostra dos rotulos por musica do Kaggle/Vagalume.
2. Compilar e revisar a versao final do TCC.
3. Avaliar combinacao com atributos de audio em trabalhos futuros.

## Recomendacao Final

O modelo principal recomendado e o TF-IDF de palavras 1-2 com Logistic Regression. Ele apresentou o melhor F1 macro medio na validacao cruzada, treinou em 11,7 segundos e gerou um artefato de 5,3 MB.

O TF-IDF combinado de palavras e caracteres obteve o maior F1 macro no teste externo, mas teve media inferior na validacao cruzada e custo maior. O BERTimbau congelado foi o melhor neural, ainda abaixo dos modelos classicos.

No experimento complementar Kaggle/Vagalume, o treino balanceado chegou a F1 macro 0.5048, o treino expandido atingiu 0.5460 e o ajuste de peso de `pop` chegou a 0.5482 no mesmo teste. Esses numeros nao substituem diretamente o resultado principal porque a fonte, a rotulagem por artista e a divisao por grupos sao diferentes.

## Validacao de Sanidade

Antes de publicar alteracoes, execute:

```bash
python -m compileall src tests
python -m unittest discover -s tests -v
python -m src.run_final_pipeline --skip-data
python -m src.predict --text "Eu canto o amor e a saudade no meu coracao"
python -m src.error_analysis --top 5
```

## Observacao Sobre Reprodutibilidade

O baseline da base principal usa `random_state=42`, separacao estratificada treino/teste e, quando habilitada, validacao cruzada estratificada. O Kaggle/Vagalume usa grupos de artista para impedir que o mesmo artista atravesse treino, validacao e teste.

Dados processados, modelos, figuras, metricas e relatorios sao artefatos locais ignorados pelo Git. JSONs historicos podem registrar caminhos absolutos da maquina em que foram gerados; o pipeline nao depende desses caminhos para executar novamente.
