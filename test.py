import cv2

cap = cv2.VideoCapture("rtmp://192.168.0.101/livestream")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No frame")
        break

    cv2.imshow("DJI Feed", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()