from ultralytics import YOLO
import cv2
import mediapipe as mp 

cam = cv2.VideoCapture(0)
model = YOLO('best.pt')
face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1,
                                    refine_landmarks=True, 
                                   min_detection_confidence=0.5,
                                     min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
while True:
    rel, frame = cam.read()
    if not rel:
        break
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_tesselation_style())

    results = model(frame, stream=True)

    for r in results:
        if r.probs is not None:
            top1_index = r.probs.top1
            top1_confidence = r.probs.top1conf

            if top1_confidence > 0.3:
                emotion_name = model.names[top1_index]
                text = f'{emotion_name}: {top1_confidence:.2f}'
                cv2.putText(frame, text, (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow('WIN_WIN', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
    
