# Avaliação de Estratégias de Transferência de Aprendizado com Redes Neurais Convolucionais para Classificação de Nódulos Pulmonares

Este repositório reúne os experimentos do meu Trabalho de Conclusão de Curso sobre **transferência de aprendizado na classificação de nódulos em radiografias de tórax**. O estudo utiliza a ResNet50 e as bases NIH Chest X-ray 14 e JSRT para comparar estratégias de treinamento e diferentes configurações do classificador.

## Contexto e objetivo

A identificação de nódulos em radiografias é uma tarefa complexa, inserida no contexto da investigação do câncer de pulmão. Essa dificuldade motiva o estudo de métodos de Visão Computacional capazes de extrair características das imagens e auxiliar sua análise.

Redes Neurais Convolucionais (*Convolutional Neural Networks* — CNNs) são utilizadas nessa área, mas seu treinamento depende da disponibilidade de dados. A transferência de aprendizado permite aproveitar características aprendidas previamente por uma rede, reduzindo a necessidade de treiná-la do início para uma nova tarefa.

Neste trabalho, comparo as abordagens de **Feature Extraction** e **Fine-Tuning**, partindo de uma **ResNet50 pré-treinada no ImageNet**. Também investigo como a **adição de camadas intermediárias ao classificador** afeta o desempenho. O objetivo é analisar essas escolhas tanto no treinamento com o NIH quanto no reaproveitamento dos modelos na JSRT.

A tarefa consiste em classificar cada radiografia quanto à presença de nódulos. Na JSRT, os casos benignos e malignos são agrupados na classe positiva.

## Experimentos

Organizei a comparação em duas estratégias de transferência de aprendizado:

- **Feature Extraction:** os pesos da ResNet50 permanecem congelados, e apenas o classificador é treinado para a nova tarefa.
- **Fine-Tuning:** além do classificador, parte das camadas da ResNet50 tem seus pesos ajustados durante o treinamento com as radiografias.

Para avaliar a influência das camadas intermediárias, utilizo uma arquitetura com Global Average Pooling (GAP) seguido da saída binária e outra que acrescenta uma camada densa de 256 neurônios, ativação ReLU e Dropout. A combinação das duas arquiteturas com as estratégias de treinamento resulta em quatro modelos:

| Modelo | Arquitetura do classificador | Estratégia no NIH |
| --- | --- | --- |
| A — GAP Base | GAP → saída | Feature extraction |
| B — GAP Tuned | GAP → saída | Fine-tuning |
| C — Dense 256 Base | GAP → Dense 256 → ReLU → Dropout → saída | Feature extraction |
| D — Dense 256 Tuned | GAP → Dense 256 → ReLU → Dropout → saída | Fine-tuning |

![Diagrama dos experimentos com as duas arquiteturas nas bases NIH e JSRT](TCC-FrameColorido.svg)

[Abrir o diagrama em tamanho original](TCC-FrameColorido.svg).

O estudo tem duas etapas:

1. **NIH Chest X-ray 14:** treinamento e avaliação dos quatro modelos, usando imagens com rótulos `Nodule` e `No Finding`.
2. **JSRT:** reaproveitamento dos extratores de características obtidos no NIH, mantendo seus pesos congelados e treinando novos classificadores com validação cruzada de 5 folds.

As imagens passam por melhoria de contraste com CLAHE e são redimensionadas para 512 × 512 pixels. Durante o treinamento, são aplicadas transformações de aumento de dados, como variações de brilho, rotação e translação. A avaliação considera ROC AUC, acurácia, precisão, revocação (*recall*), F1-Score e matrizes de confusão.

## Resultados e limitações

No conjunto de teste do **NIH**, o modelo D, que combina Fine-Tuning e a camada densa intermediária, apresentou os maiores valores de precisão, F1-Score e ROC AUC entre os quatro modelos. A revocação, porém, foi maior no modelo B.

| Modelo | Precisão | Revocação | F1-Score | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| A — GAP Base | 0,72 | 0,56 | 0,63 | 0,721 |
| B — GAP Tuned | 0,74 | 0,67 | 0,70 | 0,796 |
| C — Dense 256 Base | 0,75 | 0,56 | 0,64 | 0,753 |
| D — Dense 256 Tuned | 0,86 | 0,63 | 0,73 | 0,838 |

Precisão, revocação e F1-Score se referem à classe **nódulo**, com limiar de classificação de 0,5. Os valores estão registrados no [notebook de avaliação NIH](Pipeline_Notebooks/NIH-Evaluation/nih_evaluation.ipynb).

Nesses experimentos, o Fine-Tuning apresentou ganhos em relação ao Feature Extraction nas duas arquiteturas. A inclusão da camada densa também trouxe ganhos de precisão e AUC, mas não melhorou todas as métricas: entre os modelos ajustados, o D teve menor revocação que o B. Apesar da precisão de 0,86, sua revocação de 0,63 indica que uma parcela relevante das imagens com nódulo não foi identificada.

Na **JSRT**, os resultados foram insatisfatórios, com AUCs entre 0,484 e 0,681 na [validação cruzada](Pipeline_Notebooks/JSRT-Evaluation/jsrt_evaluation.ipynb). O modelo D manteve a maior AUC, mas o desempenho obtido no NIH não se repetiu na segunda base. Como os protocolos de avaliação são diferentes, esses valores devem ser interpretados dentro de cada experimento.

Alguns fatores podem ter limitado o desempenho dos modelos:

- **Redimensionamento:** a redução das imagens para 512 × 512 pixels pode eliminar detalhes relevantes, especialmente de nódulos pequenos.
- **Número de amostras:** utilizei aproximadamente 5 mil imagens do NIH Chest X-ray 14, um subconjunto da base que limita a quantidade e a diversidade dos exemplos disponíveis para os experimentos.
- **Scanner domain shift:** diferenças entre equipamentos e condições de aquisição ou digitalização podem alterar características das imagens entre NIH e JSRT, dificultando a transferência dos padrões aprendidos.

Esses fatores são possíveis limitações; os experimentos não isolam a contribuição de cada um para os resultados observados.

## Organização do repositório

```text
├── Pre_Processing/                     # Preparação das imagens e dos CSVs
├── Exploratory_Data_Analysis-Images/    # Exploração das imagens e aumento de dados
├── ResNet_Factory/                     # Construção e configuração da ResNet50
├── Utils/                              # Carregamento de dados e matriz de confusão
├── Pipeline_Notebooks/
│   ├── NIH/Data Engineering/           # Seleção dos dados e divisão dos conjuntos
│   ├── Nodule_Nih_Training/             # Treinamento dos quatro modelos
│   ├── NIH-Evaluation/                 # Avaliação no conjunto de teste NIH
│   └── JSRT-Evaluation/                # Transferência e avaliação na JSRT
├── Plots/                              # Gráficos de métricas
├── datasets/                           # Imagens e metadados locais
├── Trained_Backbones/                  # Modelos salvos localmente
└── Result_Logs/                        # Históricos dos experimentos locais
```

`datasets/`, `Trained_Backbones/` e `Result_Logs/` não são versionados no Git.

## Ferramentas e bibliotecas

- **Python 3.12+**, **uv** e **JupyterLab** para o ambiente e a execução dos notebooks.
- **TensorFlow/Keras** para a ResNet50, treinamento e carregamento das imagens.
- **OpenCV** para o pré-processamento com CLAHE.
- **NumPy** e **pandas** para manipulação de dados.
- **scikit-learn** para divisão dos conjuntos, validação cruzada e métricas.
- **Matplotlib** para os gráficos.

As dependências estão em [`pyproject.toml`](pyproject.toml), incluindo Keras Tuner, e as versões fixadas estão em `uv.lock`.

## Como rodar

### 1. Preparar o ambiente

Com Python e uv instalados, execute na raiz do repositório:

```bash
uv sync --locked
uv run --with jupyterlab --with ipykernel jupyter lab
```

O projeto inclui as dependências CUDA do TensorFlow; o uso de GPU exige hardware e driver compatíveis.

### 2. Preparar os dados

Obtenha as bases NIH Chest X-ray 14 e JSRT e organize as imagens e os metadados em `datasets/`. Os scripts esperam:

- **NIH:** `datasets/nihChest/adaptedNih.csv`, com a coluna `path` apontando para as imagens a partir de `datasets/nihChest/`.
- **JSRT:** `datasets/jsrt/jsrt_metadata.csv`, com `study_id` identificando os arquivos em `datasets/jsrt/images/images/` e `state` indicando `benign`, `malignant` ou `non-nodule`.

Esses CSVs são adaptados para o projeto. Os notebooks de [`NIH/Data Engineering/`](Pipeline_Notebooks/NIH/Data%20Engineering/) mostram a seleção e a divisão dos dados. O treinamento espera `train.csv`, `validation.csv` e `test_10.csv` em `datasets/nihChest/new_nodule_nih/`, com as colunas `path` e `Finding Labels`; ajuste os nomes das saídas da preparação para esses arquivos.

Para aplicar CLAHE às imagens já convertidas para PNG, execute na raiz:

```bash
uv run python Pre_Processing/nih-processing-clahe.py
uv run python Pre_Processing/jsrt-processing-clahe.py
```

As imagens processadas ficam em `datasets/nihChest/processed-nih/` e `datasets/jsrt/images/processed/`.

### 3. Executar os notebooks

1. Abra os quatro notebooks `Training_*.ipynb` em [`Nodule_Nih_Training/`](Pipeline_Notebooks/Nodule_Nih_Training/) e execute as células em ordem.
2. Confira os caminhos de saída e os nomes dos modelos `.keras`. A avaliação espera `Gap_Base.keras`, `Gap_Tuned.keras`, `Dense_256_Base.keras` e `Dense_256_Tuned.keras` em `Trained_Backbones/V4/`; alinhe os arquivos salvos ou ajuste as células de carregamento.
3. Execute [`nih_evaluation.ipynb`](Pipeline_Notebooks/NIH-Evaluation/nih_evaluation.ipynb) e depois [`jsrt_evaluation.ipynb`](Pipeline_Notebooks/JSRT-Evaluation/jsrt_evaluation.ipynb).

**Antes de executar:** os notebooks usam caminhos relativos à pasta do próprio notebook. Alguns arquivos de treinamento ainda apontam três níveis acima (`../../../`), embora agora estejam a dois níveis da raiz. Ajuste `sys.path`, caminhos de dados e pastas de saída nas células iniciais. Confira também o tamanho do lote conforme a memória disponível.

O fluxo está nos notebooks; `main.py` contém apenas uma mensagem de exemplo.

## Autoria

Igor Shoiti Tutida Suguieda - Trabalho de Conclusão de Curso (TCC) apresentado para obtenção do título de Bacharel em Ciência da Computação pela Universidade Estadual de Londrina (UEL)

## Licença

Este projeto está licenciado sob a [licença MIT](LICENSE).
