import cv2


cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not open video file.")
else:
    print("Video file opened successfully!")


while True:
    ret, frame = cap.read()
    if ret:
        cv2.imshow("First", frame)
    else:
        break

    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        cv2.destroyAllWindows()
        break

        


cap.release()