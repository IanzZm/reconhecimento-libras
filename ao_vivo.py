import cv2
import mediapipe as mp
import time
import joblib
import pandas as pd
from normalizacao import normalizar

LIMIAR = 0.8

NOMES = []
for i in range(21):
    NOMES += [f"x{i}", f"y{i}", f"z{i}"]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

opcoes = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7)

detector = HandLandmarker.create_from_options(opcoes)


modelo = joblib.load("modelos/random_forest.joblib")

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not open video file.")
else:
    print("Video file opened successfully!")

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

            
            pontos = []
            for num, ponto in enumerate(resultado.hand_landmarks[0]):   
                    pontos.append(ponto.x)
                    pontos.append(ponto.y)
                    pontos.append(ponto.z)
            tabela = pd.DataFrame([pontos], columns=NOMES)
            tabela_normalizada = normalizar(tabela)
            letra = modelo.predict(tabela_normalizada)
            prob = modelo.predict_proba(tabela_normalizada)
            if prob.max() > LIMIAR:
                cv2.putText(frame, letra[0].upper(), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            else:
                cv2.putText(frame, "?", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            
                
        cv2.imshow("Libras ao vivo", frame)

    else:
        break

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        cv2.destroyAllWindows()
        break

cap.release()
