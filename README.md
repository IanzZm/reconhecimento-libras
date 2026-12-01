# Reconhecimento de Libras 🤟

Reconhecimento em tempo real do **alfabeto da Língua Brasileira de Sinais (Libras)** pela webcam, usando visão computacional e aprendizado de máquina.

O sistema detecta a mão com o **MediaPipe**, extrai 21 pontos (landmarks), normaliza essas coordenadas e classifica a letra com um modelo treinado em um **dataset próprio**, coletado com uma ferramenta construída neste projeto.

> 🚧 **Status:** v1 — reconhece as letras estáticas **A, B e C**. Próximas versões em [Roadmap](#roadmap).

<!-- Demo: adicionar um GIF do ao_vivo.py funcionando -->
<!-- ![Demonstração](docs/demo.gif) -->

---

## Como funciona

```
Webcam → MediaPipe (21 pontos da mão) → Normalização → Random Forest → Letra na tela
```

1. **Detecção da mão:** o MediaPipe Hand Landmarker encontra a mão e devolve 21 pontos, cada um com coordenadas `x`, `y` e `z`, totalizando 63 valores por exemplo.
2. **Normalização:** para que o modelo olhe apenas o *formato* da mão, e não onde ela está ou quão perto da câmera:
   - **Translação:** o pulso (ponto 0) vira a origem `(0, 0, 0)`.
   - **Escala:** todas as coordenadas são divididas pela distância do pulso até a base do dedo médio (ponto 9).
3. **Classificação:** um modelo do scikit-learn recebe os 63 valores normalizados e prevê a letra.

Trabalhar com landmarks, em vez da imagem crua, torna o modelo independente de fundo, iluminação e cor da pele, e muito mais leve.

## Pipeline de dados

| Etapa | Script | Entrada → Saída |
|---|---|---|
| 1. Coleta | `coleta.py` | Webcam → `dados/brutos/dados.csv` |
| 2. Pré-processamento | `preprocessar.py` | Brutos → `dados/processados/dados.csv` |
| 3. Treino e avaliação | `treinar.py` | Processados → `modelos/random_forest.joblib` |
| 4. Uso ao vivo | `ao_vivo.py` | Webcam + modelo → letra na tela |

A normalização fica em uma única função (`normalizacao.py`), usada tanto no pré-processamento quanto no uso ao vivo. Isso garante que o modelo receba, em produção, os dados exatamente como no treino (evitando *training-serving skew*).

### Decisões de projeto

- **Dados brutos imutáveis:** a coleta nunca é alterada; as versões tratadas são geradas por código a partir dela.
- **Data augmentation por espelhamento:** cada exemplo de treino ganha um "gêmeo" com o eixo `x` invertido, simulando a outra mão (destro/canhoto) e câmeras espelhadas ou não.
- **Sem vazamento de dados:** a divisão treino/validação/teste acontece **antes** do espelhamento, que é aplicado **somente ao treino**. Assim, o teste contém apenas exemplos reais que o modelo nunca viu, nem em versão espelhada.
- **Divisão estratificada** (60% treino, 20% validação, 20% teste), mantendo a proporção de cada letra.

## Resultados (v1)

Dataset: 150 exemplos (50 por letra), coletados por uma pessoa. Treino com espelhamento: 180 exemplos.

**Comparação de modelos na validação (30 exemplos):**

| Modelo | Acurácia |
|---|---|
| KNN (k=5) — *baseline* | 96,7% |
| **Random Forest** | **100%** |
| HistGradientBoosting | 96,7% |
| MLP (rede neural) | 96,7% |

**Teste final com o Random Forest (30 exemplos nunca vistos):** 100% de acurácia, sem nenhuma confusão entre letras.

> ⚠️ **Leitura honesta:** os resultados são otimistas. Todos os exemplos vêm da mesma pessoa e da mesma sessão, e A, B e C são letras bem distintas entre si. A diferença entre os modelos na validação é de apenas 1 exemplo. O próximo passo de avaliação é testar com outras pessoas e com letras mais parecidas entre si.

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
python ao_vivo.py
```

Faça a letra em Libras para a câmera. Aperte `q` para sair.

**Recriar tudo do zero (opcional):**

```bash
python coleta.py        # faça a letra e segure a tecla a, b ou c para salvar exemplos; q para sair
python preprocessar.py
python treinar.py
```

> 💡 Os scripts usam `cv2.VideoCapture(1)`. Se sua câmera não abrir, troque para `0`.

## Estrutura

```
├── coleta.py            # ferramenta de coleta do dataset
├── preprocessar.py      # normalização dos dados brutos
├── normalizacao.py      # função de normalização compartilhada
├── treinar.py           # divisão, augmentation, comparação de modelos e avaliação
├── ao_vivo.py           # reconhecimento em tempo real
├── dados/
│   ├── brutos/          # coleta original (nunca editada)
│   └── processados/     # dados normalizados
└── modelos/             # modelo treinado (.joblib)
```

## Roadmap

- [x] **v1:** pipeline completo com as letras A, B e C
- [ ] Mostrar a confiança da previsão e exibir "?" quando o modelo estiver em dúvida
- [ ] Ampliar para todas as letras estáticas do alfabeto
- [ ] Incorporar um dataset público para generalizar além de uma pessoa
- [ ] Rastreamento de experimentos com MLflow
- [ ] Avaliação com pessoas que não participaram da coleta
- [ ] Letras com movimento (ex.: J, Z) usando sequências de quadros
- [ ] Sinais básicos (ex.: "bom dia", "tudo bem")

## Tecnologias

Python · OpenCV · MediaPipe · pandas · scikit-learn · joblib

## Autor

**Ian Lucas Melo Trindade** — estudante de Tecnologia da Informação (UFRN)
[GitHub](https://github.com/IanzZm)
