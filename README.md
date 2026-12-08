# Reconhecimento de Libras 🤟

Reconhecimento em tempo real do **alfabeto da Língua Brasileira de Sinais (Libras)** pela webcam, usando visão computacional e aprendizado de máquina.

O sistema detecta a mão com o **MediaPipe**, extrai 21 pontos (landmarks), normaliza essas coordenadas e classifica a letra com um modelo treinado em dois conjuntos de dados: um **dataset próprio**, coletado com uma ferramenta construída neste projeto, e um **dataset público** com várias pessoas.

> 🚧 **Status:** v2 — reconhece as **21 letras estáticas** do alfabeto (A, B, C, D, E, F, G, I, K, L, M, N, O, P, Q, R, S, T, U, V, W), com **95,7% de acurácia** no teste. As letras que faltam (H, J, X, Y, Z e Ç, a maioria com movimento) estão no [Roadmap](#roadmap).

<!-- Demo: adicionar um GIF do ao_vivo.py funcionando -->
<!-- ![Demonstração](docs/demo.gif) -->

---

## Como funciona

```
Webcam → MediaPipe (21 pontos da mão) → Normalização → Rede neural (MLP) → Letra na tela
```

1. **Detecção da mão:** o MediaPipe Hand Landmarker encontra a mão e devolve 21 pontos, cada um com coordenadas `x`, `y` e `z`, totalizando 63 valores por exemplo.
2. **Normalização:** para que o modelo olhe apenas o *formato* da mão, e não onde ela está ou quão perto da câmera:
   - **Translação:** o pulso (ponto 0) vira a origem `(0, 0, 0)`.
   - **Escala:** todas as coordenadas são divididas pela distância do pulso até a base do dedo médio (ponto 9).
3. **Classificação:** um modelo do scikit-learn recebe os 63 valores normalizados e prevê a letra.
4. **Confiança:** se a probabilidade da letra prevista fica abaixo de um limiar, o sistema mostra **"?"** em vez de chutar.

Trabalhar com landmarks, em vez da imagem crua, torna o modelo independente de fundo, iluminação e cor da pele, e muito mais leve.

## Dados

| Fonte | Exemplos | Letras | Pessoas |
|---|---|---|---|
| **Coleta própria** (`estatico/coleta.py`) | 800 | 10 (A, B, C, D, E, I, L, M, N, U) — 80 de cada | 1 |
| **Dataset público** ([Alfabeto em libras](https://universe.roboflow.com/elainesilva/alfabeto-em-libras-qrvnw), v6) | 1.387 | 21 | várias |
| **Total** | **2.187** | **21** | |

**Extração do dataset público:** das 1.735 fotos, 2 tinham rótulo vazio e, em 346, o MediaPipe não encontrou a mão. O aproveitamento variou por letra: 100% em F e T, mas apenas 53% em M (dedos escondidos atrás de outros são mais difíceis de detectar). As classes `D1` e `D2` do dataset foram unificadas em `D`.

## Pipeline

| Etapa | Script | Entrada → Saída |
|---|---|---|
| 1a. Coleta própria | `estatico/coleta.py` | Webcam → `dados/brutos/dados.csv` |
| 1b. Extração do dataset público | `estatico/extrair_externos.py` | Fotos do Roboflow → `dados/brutos/roboflow.csv` |
| 2. Pré-processamento | `estatico/preprocessar.py` | Todos os CSVs de `brutos/` → `processados/` |
| 3. Treino e avaliação | `estatico/treinar.py` | Processados → `modelos/modelo.joblib` |
| 4. Uso ao vivo | `estatico/ao_vivo.py` | Webcam + modelo → letra na tela |
| Experimento | `estatico/generalizacao.py` | Mede o desempenho em uma pessoa que o modelo nunca viu |

A normalização fica em uma única função (`estatico/normalizacao.py`), usada tanto no pré-processamento quanto no uso ao vivo. Isso garante que o modelo receba, em produção, os dados exatamente como no treino (evitando *training-serving skew*).

### Decisões de projeto

- **Dados brutos imutáveis:** os dados coletados não são editados por conveniência; as versões tratadas são geradas por código a partir deles. A única exceção foi a correção de um erro de coleta conhecido (ver [o caso da letra E](#o-caso-da-letra-e)), registrada no histórico do Git.
- **Data augmentation por espelhamento:** cada exemplo de treino ganha um "gêmeo" com o eixo `x` invertido, simulando a outra mão (destro/canhoto) e câmeras espelhadas ou não.
- **Sem vazamento de dados:** a divisão treino/validação/teste acontece **antes** do espelhamento, que é aplicado **somente ao treino**. O teste contém apenas exemplos reais que o modelo nunca viu, nem em versão espelhada.
- **Divisão estratificada** (60% treino, 20% validação, 20% teste), mantendo a proporção de cada letra.
- **Escolha do modelo pela validação:** quatro modelos são comparados e o melhor na validação é escolhido automaticamente. O teste é usado uma única vez, no modelo escolhido.

## Resultados

### Modelo final (21 letras)

Comparação na validação:

| Modelo | Validação |
|---|---|
| KNN (k=5) — *baseline* | 88,4% |
| Random Forest | 88,6% |
| HistGradientBoosting | 89,3% |
| **MLP (rede neural)** | **94,5%** |

**Teste final com o MLP (438 exemplos nunca vistos): 95,7% de acurácia.**

As letras mais difíceis são as que têm formas parecidas: **N** (recall de 83%, confundido com M) e **K** (83%).

### Generalização: o modelo funciona em quem ele nunca viu?

Com dados de uma pessoa só, a acurácia passava de 99%, o que provavelmente indicava que o modelo tinha "decorado" aquela mão. Para medir isso, `generalizacao.py` separa **metade da coleta própria como teste** e compara três formas de treinar, todas avaliadas no mesmo teste (400 exemplos, 10 letras):

| Treino | KNN | Random Forest | Grad. Boosting | MLP |
|---|---|---|---|---|
| Só a coleta própria (mesma pessoa) | 97,2% | 95,2% | 94,2% | 99,0% |
| **Só o dataset público (outras pessoas)** | **86,2%** | **86,0%** | **80,2%** | **80,8%** |
| Dataset público + coleta própria | 97,8% | 94,8% | 94,0% | 99,2% |

A linha do meio é a medida mais honesta de generalização: um modelo treinado só com outras pessoas reconhece cerca de **8 a 9 em cada 10** letras de uma pessoa nova.

O ponto fraco está no **M e no N**: os modelos treinados só com o dataset público quase nunca reconhecem o M da coleta própria (confundem com N ou E). Uma hipótese é o viés da extração: só 53% das fotos de M do dataset público tiveram a mão detectada, então o modelo aprendeu o M apenas com as poses mais fáceis. A outra é uma diferença na forma do sinal, como aconteceu com o E. Investigar isso é um próximo passo.

### O caso da letra E

Na primeira versão do experimento, o modelo treinado só com o dataset público acertava apenas **15 de 40** letras E da coleta própria, confundindo a maioria com A.

Comparando as fotos dos dois conjuntos, ficou claro que o problema **não era o modelo, e sim os dados**: o E da coleta própria tinha sido feito com a mão fechada, parecido com o A, enquanto no dataset público os dedos ficam dobrados com as pontas encostando no polegar. Depois de remover os exemplos errados e coletar o E novamente na forma correta:

| | Antes | Depois |
|---|---|---|
| Acerto no E | 15/40 (38%) | **39/40 (97%)** |
| Melhor acurácia, treinando só com o dataset público (8–9 letras, na época) | 87,5% | **92,2%** |

Nenhum hiperparâmetro foi alterado: a melhora veio inteiramente da correção dos dados.

> ⚠️ **Limitações:** a coleta própria é de uma única pessoa, e o teste de generalização usa essa mesma pessoa. O dataset público perdeu 20% das fotos na extração, de forma desigual entre as letras, o que pode enviesar o modelo a favor das poses mais fáceis de detectar. Uma avaliação com outras pessoas, que não aparecem em nenhum dos dois conjuntos, ainda está pendente.

## Como rodar

**Requisitos:** Python 3.12 e uma webcam.

```bash
git clone https://github.com/IanzZm/reconhecimento-libras.git
cd reconhecimento-libras

python -m venv .venv
# Windows (cmd): .venv\Scripts\activate.bat
# Linux/macOS:   source .venv/bin/activate

pip install -r requirements.txt
```

Baixe o modelo de detecção de mãos do MediaPipe para a raiz do projeto:

```bash
curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

**Usar o modelo já treinado:**

```bash
python estatico/ao_vivo.py
```

Faça a letra em Libras para a câmera. Aperte `q` para sair.

**Recriar tudo do zero (opcional):**

1. Baixe o dataset [Alfabeto em libras](https://universe.roboflow.com/elainesilva/alfabeto-em-libras-qrvnw) (versão 6, formato **YOLOv8**) e descompacte em `dados/externos/alfabeto-libras-v6/`. As fotos não são incluídas neste repositório.
2. Rode, em ordem:

```bash
python estatico/coleta.py            # opcional: faça a letra e segure a tecla correspondente; q para sair
python estatico/extrair_externos.py
python estatico/preprocessar.py
python estatico/treinar.py
python estatico/generalizacao.py     # opcional: experimento de generalização
```

> 💡 Os scripts usam `cv2.VideoCapture(1)`. Se sua câmera não abrir, troque para `0`.

## Estrutura

```
├── estatico/                # letras estáticas (v1 e v2)
│   ├── coleta.py            # ferramenta de coleta do dataset próprio
│   ├── extrair_externos.py  # extrai landmarks das fotos do dataset público
│   ├── preprocessar.py      # normaliza todos os CSVs de dados/brutos
│   ├── normalizacao.py      # função de normalização compartilhada
│   ├── treinar.py           # divisão, augmentation, comparação de modelos e avaliação
│   ├── generalizacao.py     # experimento de generalização para uma pessoa nova
│   └── ao_vivo.py           # reconhecimento em tempo real
├── movimento/               # letras com movimento (v3, em desenvolvimento)
├── prototipos/              # primeiros testes com webcam e MediaPipe
├── dados/
│   ├── brutos/              # landmarks coletados e extraídos
│   ├── processados/         # landmarks normalizados
│   └── externos/            # fotos do dataset público (não versionadas)
└── modelos/                 # modelo treinado (.joblib)
```

Todos os scripts devem ser executados **a partir da raiz do projeto** (ex.: `python estatico/treinar.py`), pois os caminhos de dados e modelos são relativos a ela.

## Roadmap

- [x] **v1:** pipeline completo com as letras A, B e C
- [x] Mostrar "?" quando a confiança da previsão é baixa
- [x] Incorporar um dataset público
- [x] Experimento de generalização para uma pessoa nova
- [x] **v2:** todas as 21 letras estáticas
- [ ] Investigar a confusão entre M e N na generalização
- [ ] Avaliação com pessoas que não aparecem em nenhum dos dois conjuntos
- [ ] Rastreamento de experimentos com MLflow
- [ ] Letras que faltam (H, J, X, Y, Z, Ç), usando sequências de quadros para as que têm movimento
- [ ] Sinais básicos (ex.: "bom dia", "tudo bem")

## Créditos

Dataset público: **Alfabeto em libras**, por ElaineSilva, disponível no [Roboflow Universe](https://universe.roboflow.com/elainesilva/alfabeto-em-libras-qrvnw) sob a licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Tecnologias

Python · OpenCV · MediaPipe · pandas · scikit-learn · joblib

## Autor

**Ian Lucas Melo Trindade** — estudante de Tecnologia da Informação (UFRN)
[GitHub](https://github.com/IanzZm)
