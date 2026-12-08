import cv2
import mediapipe as mp
import time
import csv
import os

LETRAS = "abcdeilumn"

CAMINHO_CSV = "dados/brutos/dados.csv"

cabecalho = ["letra"]
for i in range(21):
    cabecalho += [f"x{i}", f"y{i}", f"z{i}"]

if not os.path.exists(CAMINHO_CSV):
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
        texto = " | ".join(f"{l}: {contagem.get(l, 0)}" for l in LETRAS)
        cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("First", frame)
        
    else:
        break

    tecla = cv2.waitKey(1) & 0xFF

    if (chr(tecla) in LETRAS):
        print("acionou")
        exemplo = []
        if resultado.hand_landmarks :
            exemplo.append(chr(tecla))
            for num, ponto in enumerate(resultado.hand_landmarks[0]):   
                    exemplo.append(ponto.x)
                    exemplo.append(ponto.y)
                    exemplo.append(ponto.z)
            
            print("feito")

            with open(CAMINHO_CSV, "a", newline="") as arquivo:
                escritor = csv.writer(arquivo)
                escritor.writerow(exemplo)           

            letra = chr(tecla)
            contagem[letra] = contagem.get(letra, 0) + 1
            print(contagem)
                            
            



    
    if (tecla == ord("q")):
        cv2.destroyAllWindows()
        break



print(imagem_mp.width, imagem_mp.height)
cap.release()

