import cv2
import mediapipe as mp
import time
import csv
import os

LETRAS_MOVIMENTO = "hjkxyz"

CAMINHO_CSV = "dados/movimento/brutos/movimento.csv"

cabecalho = ["letra"]
for q in range(30):
    for i in range(21):
        cabecalho += [f"q{q}_x{i}", f"q{q}_y{i}", f"q{q}_z{i}"]

if not os.path.exists(CAMINHO_CSV) or os.path.getsize(CAMINHO_CSV) == 0:
    with open(CAMINHO_CSV, "w", newline="") as arquivo:
        csv.writer(arquivo).writerow(cabecalho)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode



opcoes = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence= 0.7)

detector = HandLandmarker.create_from_options(opcoes)

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not open video file.")
else:
    print("Video file opened successfully!")

gravando = False
contagem = {}

while True:
    ret, frame = cap.read()
    
    if ret:
        altura, largura, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagem_mp = mp.Image(mp.ImageFormat.SRGB, rgb)
        resultado = detector.detect_for_video(imagem_mp, int(time.time() * 1000))

        if resultado.hand_landmarks:
            for mao in resultado.hand_landmarks:
                for num, ponto in enumerate(mao):
                    
                    pixel_x = int(ponto.x * largura)
                    pixel_y = int(ponto.y * altura)

                    

                    if num == 8 or num == 4:
                        cv2.circle(frame, (pixel_x, pixel_y), 6, (255, 0, 0), -1)
                        
                    else:
                        cv2.circle(frame, (pixel_x, pixel_y), 4, (0, 0, 255), -1)
       
        if gravando and resultado.hand_landmarks:
            quadro = []
            for num, ponto in enumerate(resultado.hand_landmarks[0]):
                quadro.append(ponto.x)
                quadro.append(ponto.y)
                quadro.append(ponto.z)
            sequencia.append(quadro)

            if len(sequencia) == 30:
                linha = [letra_atual]
                for quadro in sequencia:
                    linha += quadro

                with open(CAMINHO_CSV, "a", newline="") as arquivo:
                    csv.writer(arquivo).writerow(linha)

                contagem[letra_atual] = contagem.get(letra_atual, 0) + 1

                gravando = False
                print(len(sequencia), len(sequencia[0]), letra_atual, len(linha))

        texto = " | ".join(f"{l}: {contagem.get(l, 0)}" for l in LETRAS_MOVIMENTO)
        cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if gravando:
            cv2.putText(frame, f"GRAVANDO {letra_atual.upper()} {len(sequencia)}/30", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("First", frame)
        
    else:
        break

    tecla = cv2.waitKey(1) & 0xFF

    if (chr(tecla) in LETRAS_MOVIMENTO):
        print("acionou")
        letra_atual = chr(tecla)
        gravando = True
        sequencia = []
        print("gravando")

           
           
                            
            



    
    if (tecla == ord("q")):
        cv2.destroyAllWindows()
        break