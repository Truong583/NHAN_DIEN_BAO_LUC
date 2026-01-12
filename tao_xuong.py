import os
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
import logging

logging.getLogger("ultralytics").setLevel(logging.WARNING)

DATASET_PATH = "RWF-2000"
OUTPUT_PATH = "Dataset_Anh_Xuong"
IMG_SIZE = (640, 640)
MODEL_PATH = "yolo11m-pose.pt"
TARGET_FRAMES = 30

SKELETON_EDGES_OPTIMIZED = [
    (5,7), (7,9), (6,8), (8,10),
    (11,13), (13,15), (12,14), (14,16),
    (5,6), (5,11), (6,12), (11,12),
    (0, 5), (0, 6)
]

print("LOADING MODEL...")
model = YOLO(MODEL_PATH)

def get_frames_toi_uu(video_path, target_count=30):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total <= 0: 
        cap.release()
        return []
        
    indices = np.linspace(0, total-1, target_count, dtype=int)
    frames = []
    
    for i in range(total):
        ret, frame = cap.read()
        if not ret: break
        
        if i in indices:
            gaussian = cv2.GaussianBlur(frame, (0, 0), 3.0)
            frame_sharp = cv2.addWeighted(frame, 1.5, gaussian, -0.5, 0)
            frame_small = cv2.resize(frame_sharp, IMG_SIZE)
            frames.append(frame_small)
            
            if len(frames) == target_count: break
            
    cap.release()
    
    while len(frames) < target_count and len(frames) > 0:
        frames.append(frames[-1])
        
    return frames

def tao_anh_xuong_gradient(frames):
    canvas = np.zeros((IMG_SIZE[1], IMG_SIZE[0], 3), dtype=np.uint8)
    
    if not frames: return canvas

    results_list = model(frames, verbose=False, conf=0.1)
    
    for i, result in enumerate(results_list):
        alpha = (i + 1) / len(frames) 
        mau_sac = int(255 * alpha)
        color = (mau_sac, mau_sac, mau_sac)
        
        do_day = 2 if i > (len(frames) - 5) else 1 

        if result.keypoints is not None:
            kpts = result.keypoints.xyn.cpu().numpy()
            
            for person in kpts:
                for p1, p2 in SKELETON_EDGES_OPTIMIZED:
                    pt1, pt2 = person[p1], person[p2]
                    
                    if pt1[0] > 0 and pt2[0] > 0:
                        x1 = int(pt1[0] * IMG_SIZE[0])
                        y1 = int(pt1[1] * IMG_SIZE[1])
                        x2 = int(pt2[0] * IMG_SIZE[0])
                        y2 = int(pt2[1] * IMG_SIZE[1])
                        
                        cv2.line(canvas, (x1, y1), (x2, y2), color, do_day)
    return canvas

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Directory {DATASET_PATH} not found.")
        return

    processed_count = 0
    skipped_count = 0
    error_count = 0

    for subset in ['val', 'train']: 
        for label in ['Fight', 'NonFight']:
            path_in = os.path.join(DATASET_PATH, subset, label)
            path_out = os.path.join(OUTPUT_PATH, subset, label)
            
            os.makedirs(path_out, exist_ok=True)
            
            if not os.path.exists(path_in): continue
                
            videos = os.listdir(path_in)
            print(f"Processing: {subset}/{label} - {len(videos)} videos")
            
            for vid in tqdm(videos):
                try:
                    save_name = vid.split('.')[0] + ".jpg"
                    save_path = os.path.join(path_out, save_name)
                    
                    if os.path.exists(save_path):
                        skipped_count += 1
                        continue 

                    full_path = os.path.join(path_in, vid)
                    frames = get_frames_toi_uu(full_path, TARGET_FRAMES)
                    
                    if not frames: 
                        error_count += 1
                        continue
                    
                    img_xuong = tao_anh_xuong_gradient(frames)
                    
                    cv2.imwrite(save_path, img_xuong)
                    processed_count += 1
                    
                except Exception:
                    error_count += 1

    print(f"Done. Processed: {processed_count}. Skipped: {skipped_count}. Errors: {error_count}")

if __name__ == "__main__":
    main()