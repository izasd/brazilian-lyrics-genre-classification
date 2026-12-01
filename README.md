# LyricPulse AI - Experimentos de Classificacao de Generos por Letras

Repositorio dos experimentos do Trabalho de Conclusao de Curso *LyricPulse AI: classificacao
automatica de generos musicais brasileiros a partir de letras* (Bacharelado em Sistemas de
Informacao, Instituto Federal do Espirito Santo, Campus Cachoeiro de Itapemirim, 2026).

O projeto classifica nove generos musicais brasileiros (forro, gospel/religioso, MPB, pop, rap,
rock, romantico, samba e sertanejo) usando **somente o texto das letras** em portugues. Aqui ficam
a preparacao dos dados, o treinamento, a avaliacao, as analises e a CLI de inferencia. A plataforma
web, com API REST e painel, fica no repositorio
[LyricPulse-AI](https://github.com/izasd/LyricPulse-AI).

## Resultados principais

Teste congelado com 1.099 letras de 129 artistas que nao aparecem no desenvolvimento. Cada linha
e um ensemble dos cinco modelos treinados nos folds por artista:

| Configuracao | F1 macro | IC 95% do F1 | Acuracia | Top-3 |
| --- | ---: | :---: | ---: | ---: |
| **Regressao Logistica TF-IDF** | **0.2856** | [0.2569; 0.3132] | **0.3276** | 0.6570 |
| SVM linear TF-IDF | 0.2611 | [0.2340; 0.2885] | 0.3094 | 0.6042 |
| BERTimbau com fine-tuning completo | 0.2400 | [0.2194; 0.2604] | 0.3248 | 0.6870 |
| BERTimbau com ajuste parcial | 0.2276 | [0.2065; 0.2497] | 0.2939 | 0.6570 |
| BiLSTM com GloVe | 0.2274 | [0.2027; 0.2524] | 0.2448 | 0.6187 |
| BiLSTM com embeddings aleatorios | 0.2225 | [0.1965; 0.2460] | 0.2493 | 0.6069 |
| BERTimbau congelado | 0.2182 | [0.1971; 0.2406] | 0.2566 | 0.6133 |
| CNN | 0.1848 | [0.1642; 0.2063] | 0.2639 | 0.6388 |

- A Regressao Logistica foi escolhida pelo F1 macro medio no desenvolvimento (`0.2715`) antes da
  abertura do teste, que foi avaliado uma unica vez (Execucao 28 do registro).
- Os intervalos vem de um bootstrap pareado com 1.000 reamostragens (Execucao 39). Sortear o
  genero na proporcao das classes produziria F1 macro de cerca de `0.11`.
- Em acuracia, pelo teste de McNemar com ajuste de Holm, a Regressao Logistica nao difere do SVM
  nem das versoes parcial e completa do BERTimbau.
- Na fonte UFMG, o genero e atribuido ao artista, e nao a cada musica. Por isso, parte das letras
  tem rotulo que nao corresponde ao conteudo (Execucoes 37, 38 e 41). As metricas medem a
  concordancia com os rotulos da base; a comparacao entre os modelos continua valida, pois todos
  usaram os mesmos rotulos, letras e folds.

## Dados

A fonte e o *Conjunto de Dados de Series Temporais de Musicas Brasileiras*, de Viana e Moro,
publicado no [Zenodo](https://zenodo.org/records/12733931) sob licenca CC BY 4.0. **As letras nao
sao redistribuidas neste repositorio.** Para reproduzir os experimentos, baixe o arquivo
`treino_avaliacao.csv` e coloque-o em:

```text
data/external/ufmg/treino_avaliacao.csv
```

O repositorio guarda apenas manifestos sem letras. O principal e
`docs/manifests/ufmg_benchmark_cv5.csv`, com o hash de cada letra (`lyric_id`), o identificador
anonimizado do artista (`group_id`), o genero, a particao e os folds.

Regras usadas em todo o projeto:

- a entrada dos modelos e somente `lyrics`; o alvo e `genre`;
- artista, titulo, emocoes e demais metadados nunca entram como atributos;
- `group_id` serve apenas para formar e auditar as divisoes;
- dados, modelos e resultados ficam fora do Git.

## Instalacao

Com Python 3.11 ou superior:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Para as redes neurais e o BERTimbau, instale tambem o PyTorch e o Transformers. Os experimentos
usaram uma GPU NVIDIA com CUDA 12.6:

```bash
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-transformer.txt -c constraints-windows-py313.txt
```

Para CPU, troque o indice por `https://download.pytorch.org/whl/cpu`. O arquivo
`constraints-windows-py313.txt` registra as versoes exatas usadas nos experimentos. O BERTimbau
(`neuralmind/bert-base-portuguese-cased`) e os vetores GloVe do NILC (`nilc-nlp/glove-100d`) sao
baixados do Hugging Face na primeira execucao.

## Reproduzir o protocolo do TCC

Os comandos abaixo sao os registrados em `docs/registro_treinamento.md`. Todos usam
`random_state=42` e os mesmos folds.

### 1. Benchmark por artista

```bash
python -m src.prepare_ufmg_benchmark
```

O script remove duplicatas, letras invalidas e letras identicas com generos conflitantes, limita
cada artista a 20 letras e cada genero a 800 e separa o teste por artista. Resultado: 5.372 letras
de 652 artistas, com 4.273 no desenvolvimento (523 artistas) e 1.099 no teste (129 artistas). O
desenvolvimento recebe cinco folds por artista (`StratifiedGroupKFold`) e cinco folds por musica
(`StratifiedKFold`), estes usados so para medir o efeito de artistas compartilhados. O CSV com as
letras fica em `data/processed/ufmg_benchmark_cv5.csv`, fora do Git.

### 2. Baselines TF-IDF

```bash
python -m src.train_fixed_cv_baselines --experiment-name ufmg_benchmark_cv5_baselines_v1 --classifiers logreg linearsvc --protocols artist song --folds 5 --random-state 42 --feature-set single --analyzer word --ngram-min 1 --ngram-max 2 --min-df 2 --max-df 0.95 --max-features 50000
```

O TF-IDF e ajustado somente no treino de cada fold. Na validacao por musica, o F1 macro sobe cerca
de `0.07` em relacao a validacao por artista, efeito de artistas compartilhados entre treino e
validacao.

### 3. CNN e BiLSTMs

```bash
python -m src.train_fixed_cv_neural --experiment-name ufmg_benchmark_cv5_neural_balanced_v1 --configurations cnn bilstm_random bilstm_glove --folds 5 --random-state 42 --device cuda --class-weighting balanced --monitor-f1-for-all
```

### 4. BERTimbau

A configuracao usada na plataforma e no TCC e o fine-tuning completo:

```bash
python -u -m src.train_fixed_cv_bertimbau_full --experiment-name ufmg_benchmark_artist_cv5_bertimbau_full_balanced_seed42_v2 --folds 5 --fold-indices 0 1 2 3 4 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 4 --gradient-accumulation-steps 8 --epochs 3 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

As versoes congelada e parcial fazem parte da comparacao do teste, mas nao sao mais usadas em novos
desenvolvimentos:

```bash
python -u -m src.train_fixed_cv_bertimbau --experiment-name ufmg_benchmark_cv5_bertimbau_frozen_balanced_v1 --folds 5 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --encoder-batch-size 32 --classifier-batch-size 256 --epochs 20 --learning-rate 0.001 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 4 --class-weighting balanced
python -u -m src.train_fixed_cv_bertimbau_partial --experiment-name ufmg_benchmark_cv5_bertimbau_partial_balanced_v1 --folds 5 --random-state 42 --device cuda --mixed-precision fp16 --max-len 128 --batch-size 32 --gradient-accumulation-steps 1 --epochs 5 --learning-rate 2e-5 --weight-decay 0.01 --warmup-ratio 0.1 --gradient-clip 1.0 --patience 2 --class-weighting balanced
```

O fine-tuning completo levou cerca de 2,9 horas nos cinco folds em uma GTX 1660 SUPER de 6 GB.

### 5. Avaliacao unica do teste

A configuracao `docs/manifests/ufmg_final_evaluation_v1.json` fixa as oito configuracoes, e
`docs/manifests/ufmg_final_evaluation_artifacts_v1.json` lacra os artefatos por SHA-256:

```bash
python -m src.evaluate_fixed_test --validate-lock
python -m src.evaluate_fixed_test --preflight-artifacts --device auto
```

O teste foi aberto uma unica vez, em 2026-10-02, com o comando abaixo. Ele exige confirmacao
literal e nao deve ser repetido com o mesmo nome de experimento:

```bash
python -m src.evaluate_fixed_test --execute-final-test --confirm-final-test FINAL_TEST_LOCKED --device cuda --experiment-name ufmg_final_test_ensemble_v1
python -m src.audit_fixed_test --experiment-name ufmg_final_test_ensemble_v1
```

Nas configuracoes probabilisticas, o ensemble e a media das probabilidades dos cinco modelos. No
SVM, que nao foi calibrado, e a media das margens de decisao.

### 6. Analises sobre as predicoes salvas

Nenhuma delas treina modelos ou usa o teste para escolher configuracoes:

```bash
python -m src.final_test_statistics
python -m src.final_test_error_analysis
```

- `final_test_statistics`: bootstrap pareado por letra e por artista, McNemar com ajuste de Holm,
  piso do acaso e acuracia top-3.
- `final_test_error_analysis`: termos de maior peso por genero na Regressao Logistica e matriz de
  confusao normalizada.

### 7. Experimento complementar de volume

Compara, na fonte UFMG, um treino balanceado com um treino expandido sobre o mesmo teste:

```bash
python -m src.prepare_ufmg
python -m src.prepare_expanded_protocol --full data/processed/ufmg_generos_completo.csv --balanced data/processed/ufmg_generos_balanceado_grupo.csv --output data/processed/ufmg_generos_treino_expandido.csv --report results/analysis/ufmg_expanded_report.json
python -m src.train_baseline --data data/processed/ufmg_generos_balanceado_grupo.csv --classifier logreg --experiment-name ufmg_group_balanced --no-cv
python -m src.train_baseline --data data/processed/ufmg_generos_treino_expandido.csv --classifier logreg --experiment-name ufmg_group_expanded --no-cv
```

O F1 macro foi `0.2777` com 4.797 letras e `0.2624` com 24.303. O treino expandido e
desbalanceado. O script `python -m src.compare_volume_experiments` consolida esta comparacao junto
com o experimento historico Kaggle/Vagalume e exige as metricas das duas fontes.

## Predizer o genero de uma letra

A CLI usa o ensemble final dos cinco modelos da Regressao Logistica:

```bash
python -m src.predict --model final-ensemble --text "texto da letra aqui"
python -m src.predict --model final-ensemble --file letra.txt
```

Os modelos treinados nao sao distribuidos; e preciso treina-los antes (passos 1 e 2). O catalogo
`docs/manifests/ufmg_web_model_catalog_v1.json` descreve os seis ensembles usados pela plataforma
web.

## Estrutura

```text
docs/
  registro_treinamento.md   registro de todas as execucoes, com comandos, ambiente e resultados
  model_card.md             uso pretendido, desempenho e limitacoes do modelo recomendado
  manifests/                manifestos sem letras: benchmark, folds, catalogo e avaliacao final
src/                        codigo dos experimentos
tests/                      testes automatizados
scripts/                    barreira de publicacao (check_repository_hygiene.py)
data/, models/, results/    artefatos locais, ignorados pelo Git
```

Modulos de `src/`:

| Grupo | Modulos |
| --- | --- |
| Protocolo do TCC | `prepare_ufmg_benchmark`, `train_fixed_cv_baselines`, `train_fixed_cv_neural`, `train_fixed_cv_bertimbau`, `train_fixed_cv_bertimbau_partial`, `train_fixed_cv_bertimbau_full`, `evaluate_fixed_test`, `audit_fixed_test`, `final_test_statistics`, `final_test_error_analysis`, `predict` |
| Experimento de volume | `prepare_ufmg`, `prepare_expanded_protocol`, `compare_volume_experiments` |
| Apoio | `config`, `io_utils`, `preprocessing`, `evaluate`, `neural_models`, `train_baseline` |
| Historico | `data`, `run_final_pipeline`, `train_cnn`, `train_lstm`, `train_bertimbau`, `final_comparison`, `error_analysis`, `lexical_analysis`, `prepare_kaggle_vagalume`, `investigate_kaggle_pop` |

## Experimentos historicos

Antes do protocolo comum, o projeto usou uma amostra balanceada de 13.320 letras dividida por
musica, sem identificador de artista, e um experimento complementar com o dataset Kaggle/Vagalume.
Esses resultados nao sao comparaveis ao benchmark por artista e ficaram fora da versao final do
TCC. Os modulos do grupo "Historico" foram mantidos para reproduzir essas execucoes, descritas no
registro (Execucoes 1 a 17). Seus dados nao fazem parte do repositorio.

## Testes e integracao continua

```bash
python -m unittest discover -s tests -v
python scripts/check_repository_hygiene.py
```

A suite completa exige PyTorch e Transformers. O workflow `.github/workflows/ci.yml` executa:

- a barreira de publicacao, que rejeita dados, modelos, resultados, documentos privados e arquivos
  de credenciais rastreados pelo Git;
- os testes centrais em Python 3.11 e 3.13;
- a suite completa em Python 3.13 com PyTorch para CPU.

## Licenca

- **Codigo:** licenca MIT (arquivo `LICENSE`).
- **Dados:** a base UFMG e distribuida pelos autores sob CC BY 4.0 e nao esta incluida aqui.
- **Modelos:** os modelos treinados nao sao distribuidos.

## Como citar

DELCARO, Izabelli de Souza. *LyricPulse AI: classificacao automatica de generos musicais
brasileiros a partir de letras*. 2026. Trabalho de Conclusao de Curso (Bacharelado em Sistemas de
Informacao) - Instituto Federal do Espirito Santo, Campus Cachoeiro de Itapemirim, 2026.
