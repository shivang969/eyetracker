import cv2 as cv
import pygame as pg
import numpy as np
pg.init()
screen_width, screen_height = 1000, 480
screen=pg.display.set_mode((screen_width, screen_height))
pg.display.set_caption('Face Detection')
try:
   eye_image=pg.image.load('opencv-course/Resources/sharingon_eye.png')
   pupil_img=pg.image.load('opencv-course/Resources/sharingon_eye_pupil.png')
except pg.error as e:
   print(f"Error loading images: {e}")
   pg.quit()
   exit()
   
eye_image=pg.transform.scale(eye_image, (300, 300))
pupil_img=pg.transform.scale(pupil_img, (150, 150))
# now for the eye postion huh
eye_position1 = (screen_width*0.25,screen_height/2)
eye_position2 = (screen_width*0.75,screen_height/2)

PUPIL_movement_range=60
facecascade = cv.CascadeClassifier('opencv-course/Resources/haar_cascades_frontal_face.xml')
cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video.")
    pg.quit()
    exit()
    

ret, frame = cap.read()
if not ret:
    print("Error: Could not read frame from video.")
    cap.release()
    pg.quit()
    exit()
frame_height, frame_width = frame.shape[:2]
frame_center_x, frame_center_y = frame_width // 2, frame_height // 2

running=True
while running:
    for event in pg.event.get():
        if event.type == pg.QUIT:
            running = False

    ret, frame = cap.read()
    if not ret:
       print("Error: Could not read frame from video.")
       break    
   
    frame=cv.flip(frame, 1)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces_rect = facecascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    #default pupil offset 
    pupil_offset_x = 0
    pupil_offset_y = 0
    if len(faces_rect) > 0:
        (x, y, w, h) = faces_rect[0]
        face_center_x = x + w // 2
        face_center_y = y + h // 2
        
        dx= -(face_center_x - frame_center_x)/frame_center_x
        dy= (face_center_y - frame_center_y)/frame_center_y
    
        pupil_offset_x = int(dx * PUPIL_movement_range)
        pupil_offset_y = int(dy * PUPIL_movement_range)
        cv.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), thickness=2)
        cv.putText(frame, 'Face Detected', (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    screen.fill((0, 0, 0))
    eye_1_rect= eye_image.get_rect(center=eye_position1)
    eye_2_rect= eye_image.get_rect(center=eye_position2)

#calculate pupil positions
    pupil_position1 = (eye_position1[0] + pupil_offset_x,eye_position1[1] + pupil_offset_y)
    pupil_position2 = (eye_position2[0] + pupil_offset_x,eye_position2[1] + pupil_offset_y)
    pupil_rect1 = pupil_img.get_rect(center=pupil_position1)
    pupil_rect2 = pupil_img.get_rect(center=pupil_position2)

    screen.blit(eye_image, eye_1_rect)
    screen.blit(eye_image, eye_2_rect)
    screen.blit(pupil_img, pupil_rect1)
    screen.blit(pupil_img, pupil_rect2)
    pg.display.flip()
    cv.imshow('Face Detection', frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        running = False
cap.release()
cv.destroyAllWindows()
pg.quit()   