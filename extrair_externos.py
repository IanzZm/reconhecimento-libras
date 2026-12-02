import csv
import glob

import cv2
import mediapipe as mp

CLASSES_ROBOFLOW = ['A', 'B', 'C', 'D1', 'D2', 'E', 'F', 'G', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W']

CAMINHO_SAIDA = "dados/brutos/roboflow.csv"

cabecalho = ["letra"]
for i in range(21):
    cabecalho += [f"x{i}", f"y{i}", f"z{i}"]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

opcoes = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE,
    num_hands=1)

detector = HandLandmarker.create_from_options(opcoes)

fotos = glob.glob("dados/externos/alfabeto-libras-v6/*/images/*.jpg")

pulados = 0
sem_mao = 0
contagem = {}
linhas = []

for n, foto in enumerate(fotos, start=1):
    label = foto.replace("images", "labels").replace(".jpg", ".txt")

    with open(label, "r", encoding="utf-8") as arquivo:
        pedacos = arquivo.read().split()

    if not pedacos:
        pulados += 1
        continue

    num = int(pedacos[0])
    letra = CLASSES_ROBOFLOW[num][0].lower()

    imagem = cv2.imread(foto)
    rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    imagem_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    resultado = detector.detect(imagem_mp)

    if not resultado.hand_landmarks:
        sem_mao += 1
        continue

    linha = [letra]
    for ponto in resultado.hand_landmarks[0]:
        linha += [ponto.x, ponto.y, ponto.z]
    linhas.append(linha)

    contagem[letra] = contagem.get(letra, 0) + 1

    if n % 200 == 0:
        print(f"{n}/{len(fotos)} fotos processadas...")

with open(CAMINHO_SAIDA, "w", newline="") as arquivo:
    escritor = csv.writer(arquivo)
    escritor.writerow(cabecalho)
    escritor.writerows(linhas)

print("total:", len(fotos), "| label vazio:", pulados, "| sem mão:", sem_mao, "| salvos:", len(linhas))
print(dict(sorted(contagem.items())))
print("letras:", len(contagem))
