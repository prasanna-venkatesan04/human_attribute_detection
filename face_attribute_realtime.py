import os
import cv2
import dlib
import numpy as np
import pandas as pd
from deepface import DeepFace
from facenet_pytorch import MTCNN
from scipy.spatial import distance
import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading

# Global variable for face ID across all images/videos (used for single/bulk, not real-time)
global_face_id = 1

# Initialize MTCNN and Dlib (use CPU since CUDA isn’t feasible with GT 610)
mtcnn = MTCNN(keep_all=True, device='cpu')  # Use CPU for consistency
dlib_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Eye Aspect Ratio (EAR) for open/closed eyes
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Mouth Aspect Ratio (MAR) for smiling
def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[2], mouth[10])
    B = distance.euclidean(mouth[4], mouth[8])
    C = distance.euclidean(mouth[0], mouth[6])
    mar = (A + B) / (2.0 * C)
    return mar

# Simple head pose estimation (yaw based on nose position)
def estimate_head_pose(landmarks):
    nose_x = landmarks[30][0]  # Nose tip
    left_eye_x = landmarks[36][0]
    right_eye_x = landmarks[45][0]
    face_center = (left_eye_x + right_eye_x) / 2
    yaw = (nose_x - face_center) / (right_eye_x - left_eye_x) * 100  # Normalized yaw
    return "Left" if yaw < -10 else "Right" if yaw > 10 else "Forward"

# Analyze image or frame and extract max attributes
def analyze_frame(frame, is_image=False):
    global global_face_id
    if is_image:
        frame_path = frame
        frame = cv2.imread(frame_path)
        if frame is None:
            print(f"Error: Could not read image from {frame_path}")
            return None, None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect faces with MTCNN
    boxes, _, landmarks_mtcnn = mtcnn.detect(frame_rgb, landmarks=True)
    
    if boxes is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for i, box in enumerate(boxes):
            x, y, x2, y2 = [int(coord) for coord in box]
            x, y, x2, y2 = max(0, x), max(0, y), min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            # Use Dlib for detailed landmarks
            rect = dlib.rectangle(x, y, x2, y2)
            shape = dlib_predictor(gray, rect)
            landmarks = [(shape.part(j).x, shape.part(j).y) for j in range(68)]
            
            # Eye attributes with debug print
            left_eye = [landmarks[j] for j in [36, 37, 38, 39, 40, 41]]
            right_eye = [landmarks[j] for j in [42, 43, 44, 45, 46, 47]]
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            eyes_open = avg_ear > 0.10
            print(f"Image: {'live' if not is_image else os.path.basename(frame_path)}, Face {global_face_id if is_image else i+1} - EAR: {avg_ear:.3f}, Eyes Open: {eyes_open}")
            
            # Mouth attributes with debug print
            mouth = [landmarks[j] for j in [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]]
            mar = mouth_aspect_ratio(mouth)
            smiling = mar > 0.15
            print(f"Image: {'live' if not is_image else os.path.basename(frame_path)}, Face {global_face_id if is_image else i+1} - MAR: {mar:.3f}, Smiling: {smiling}")
            
            # Head pose
            head_pose = estimate_head_pose(landmarks)
            
            # DeepFace analysis
            face_img = frame[y:y2, x:x2]
            try:
                result = DeepFace.analyze(face_img, actions=['age', 'gender', 'race', 'emotion'], enforce_detection=False)[0]
                attributes = {
                    'age': result['age'],
                    'gender': result['dominant_gender'],
                    'gender_man_prob': result['gender'].get('Man', 0),
                    'gender_woman_prob': result['gender'].get('Woman', 0),
                    'race': result['dominant_race'],
                    'race_asian_prob': result['race'].get('asian', 0),
                    'race_white_prob': result['race'].get('white', 0),
                    'race_black_prob': result['race'].get('black', 0),
                    'race_latino_prob': result['race'].get('latino hispanic', 0),
                    'race_middle_eastern_prob': result['race'].get('middle eastern', 0),
                    'race_indian_prob': result['race'].get('indian', 0),
                    'emotion': result['dominant_emotion'],
                    'emotion_angry_prob': result['emotion'].get('angry', 0),
                    'emotion_disgust_prob': result['emotion'].get('disgust', 0),
                    'emotion_fear_prob': result['emotion'].get('fear', 0),
                    'emotion_happy_prob': result['emotion'].get('happy', 0),
                    'emotion_sad_prob': result['emotion'].get('sad', 0),
                    'emotion_surprise_prob': result['emotion'].get('surprise', 0),
                    'emotion_neutral_prob': result['emotion'].get('neutral', 0),
                    'eyes_open': eyes_open,
                    'smiling': smiling,
                    'head_pose': head_pose,
                    'face_id': global_face_id if is_image else i+1
                }
                if not is_image:
                    # Overlay attributes on frame for real-time
                    lines = [
                        f"Age: {attributes['age']}",
                        f"Gender: {attributes['gender']}",
                        f"Race: {attributes['race']}",
                        f"Emotion: {attributes['emotion']}",
                        f"Eyes: {attributes['eyes_open']}",
                        f"Smiling: {attributes['smiling']}",
                        f"Pose: {attributes['head_pose']}"
                    ]
                    text_y = y - 10
                    for line in lines:
                        cv2.putText(frame, line, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        text_y -= 20
                    cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
                if is_image:
                    global_face_id += 1
                return attributes, frame
            except Exception as e:
                print(f"Error analyzing face {global_face_id if is_image else i+1}: {e}")
                return None, frame
    
    return None, frame

# Analyze image for single/bulk processing
def analyze_image(image_path):
    attributes, _ = analyze_frame(image_path, is_image=True)
    if attributes:
        attributes['image'] = os.path.basename(image_path)
        return [attributes]
    return []

# Real-time detection function (runs in a separate thread, CPU-only)
def real_time_detection():
    cap = cv2.VideoCapture(0)  # Use default webcam (0); change to 1 or higher if multiple cameras
    if not cap.isOpened():
        messagebox.showerror("Error", "Webcam not found or cannot be opened!")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        _, frame_with_attributes = analyze_frame(frame, is_image=False)
        cv2.imshow("Real-Time Face Attributes", frame_with_attributes)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to quit
            break
    
    cap.release()
    cv2.destroyAllWindows()

# GUI setup
root = tk.Tk()
root.title("Face Attribute Detection System")
root.geometry("800x600")

def single_face_processing():
    global global_face_id
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
    if file_path:
        status_label.config(text="Analyzing single image...")
        root.update()
        global_face_id = 1  # Reset for single image
        attributes = analyze_image(file_path)
        
        result_text.delete(1.0, tk.END)
        result_tree.delete(*result_tree.get_children())
        
        if attributes:
            attr = attributes[0]
            display_text = (
                f"Image: {attr['image']}\n"
                f"Age: {attr['age']}\n"
                f"Gender: {attr['gender']} (Man: {attr['gender_man_prob']}%, Woman: {attr['gender_woman_prob']}%)\n"
                f"Race: {attr['race']} (Asian: {attr['race_asian_prob']}%, White: {attr['race_white_prob']}%, "
                f"Black: {attr['race_black_prob']}%, Latino: {attr['race_latino_prob']}%, "
                f"Middle Eastern: {attr['race_middle_eastern_prob']}%, Indian: {attr['race_indian_prob']}%)\n"
                f"Emotion: {attr['emotion']} (Angry: {attr['emotion_angry_prob']}%, Disgust: {attr['emotion_disgust_prob']}%, "
                f"Fear: {attr['emotion_fear_prob']}%, Happy: {attr['emotion_happy_prob']}%, Sad: {attr['emotion_sad_prob']}%, "
                f"Surprise: {attr['emotion_surprise_prob']}%, Neutral: {attr['emotion_neutral_prob']}%)\n"
                f"Eyes Open: {attr['eyes_open']}\n"
                f"Smiling: {attr['smiling']}\n"
                f"Head Pose: {attr['head_pose']}"
            )
            result_text.insert(tk.END, display_text)
            status_label.config(text="Done!")
        else:
            status_label.config(text="No face detected or analysis failed.")

def bulk_face_processing():
    global global_face_id
    folder_path = filedialog.askdirectory()
    if folder_path:
        status_label.config(text="Analyzing folder...")
        root.update()
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        all_attributes = []
        
        result_text.delete(1.0, tk.END)
        result_tree.delete(*result_tree.get_children())
        
        global_face_id = 1  # Reset for bulk processing
        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)
            attributes = analyze_image(image_path)
            all_attributes.extend(attributes)
        
        if all_attributes:
            for attr in all_attributes:
                result_tree.insert("", "end", values=(
                    attr['image'], attr['face_id'], attr['age'], attr['gender'],
                    attr['gender_man_prob'], attr['gender_woman_prob'], attr['race'],
                    attr['race_asian_prob'], attr['race_white_prob'], attr['race_black_prob'],
                    attr['race_latino_prob'], attr['race_middle_eastern_prob'], attr['race_indian_prob'],
                    attr['emotion'], attr['emotion_angry_prob'], attr['emotion_disgust_prob'],
                    attr['emotion_fear_prob'], attr['emotion_happy_prob'], attr['emotion_sad_prob'],
                    attr['emotion_surprise_prob'], attr['emotion_neutral_prob'],
                    attr['eyes_open'], attr['smiling'], attr['head_pose']
                ))
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            excel_file = f'face_attributes_{timestamp}.xlsx'
            df = pd.DataFrame(all_attributes)
            df.to_excel(excel_file, index=False)
            status_label.config(text=f"Done! Results saved to {excel_file}")
        else:
            status_label.config(text="No faces detected or analysis failed.")

def start_real_time():
    threading.Thread(target=real_time_detection, daemon=True).start()

# UI elements
single_button = tk.Button(root, text="Single Face Processing", command=single_face_processing)
single_button.pack(pady=5)

bulk_button = tk.Button(root, text="Bulk Face Processing", command=bulk_face_processing)
bulk_button.pack(pady=5)

real_time_button = tk.Button(root, text="Real-Time Detection", command=start_real_time)
real_time_button.pack(pady=5)

status_label = tk.Label(root, text="Ready", wraplength=700)
status_label.pack(pady=10)

result_text = tk.Text(root, height=15, width=80)
result_text.pack(pady=5)

# Result table for bulk processing with horizontal and vertical scroll
scroll_frame = tk.Frame(root)
scroll_frame.pack(pady=5, fill="both", expand=True)

h_scroll = tk.Scrollbar(scroll_frame, orient="horizontal")
v_scroll = tk.Scrollbar(scroll_frame, orient="vertical")

columns = ("Image", "Face ID", "Age", "Gender", "Man Prob", "Woman Prob", "Race", 
          "Asian Prob", "White Prob", "Black Prob", "Latino Prob", "M. Eastern Prob", "Indian Prob",
          "Emotion", "Angry Prob", "Disgust Prob", "Fear Prob", "Happy Prob", "Sad Prob", 
          "Surprise Prob", "Neutral Prob", "Eyes Open", "Smiling", "Head Pose")

result_tree = ttk.Treeview(scroll_frame, columns=columns, show="headings", height=10,
                          xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)

h_scroll.config(command=result_tree.xview)
v_scroll.config(command=result_tree.yview)

h_scroll.pack(side="bottom", fill="x")
v_scroll.pack(side="right", fill="y")
result_tree.pack(side="left", fill="both", expand=True)

for col in columns:
    result_tree.heading(col, text=col)
    result_tree.column(col, width=70)

root.mainloop()