import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2, numpy as np
from ultralytics import YOLO

MODEL_PATH = r"D:/Download/last (3).pt"
VIDEO_W, VIDEO_H = 900, 600
VEHICLE_IDS = [2, 3, 5, 7]

model = YOLO(MODEL_PATH)

root = tk.Tk()
root.title("Nhận diện & Đếm xe siêu cấp vip pro")
root.geometry(f"{VIDEO_W}x{VIDEO_H + 80}")

lbl = tk.Label(root, bg="black"); lbl.pack()

btns = tk.Frame(root); btns.pack(pady=5)
btn_open  = tk.Button(btns, text="Mở video", width=12)
btn_pause = tk.Button(btns, text="Tạm dừng", width=12)   
btn_stop  = tk.Button(btns, text="Dừng", width=12)
btn_new   = tk.Button(btns, text="Lưu vùng", width=12)
btn_clear = tk.Button(btns, text="Xóa vùng", width=12)
for b in (btn_open, btn_pause, btn_stop, btn_new, btn_clear):
    b.pack(side=tk.LEFT, padx=5)

lbl_info = tk.Label(root, text="Chưa có vùng. Click chuột trái lên khung để thêm điểm.")
lbl_info.pack(pady=2)

cap, running, paused, after_id = None, False, False, None
zones, current_zone = [], []
frame_count = 0

def open_video():
    global cap, running, paused, frame_count
    path = filedialog.askopenfilename(
        title="Chọn video",
        filetypes=[("Video", "*.mp4;*.avi;*.mkv;*.mov;*.wmv"), ("All files", "*.*")]
    )
    if not path: return
    stop()
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không mở được video."); return
    running, paused, frame_count = True, False, 0
    btn_pause.config(text="Tạm dừng")
    update_frame()

def toggle_pause():
    global paused
    if not running: return        
    paused = not paused
    btn_pause.config(text="Tiếp tục" if paused else "Tạm dừng")

def stop():
    global running, paused, cap, after_id
    running = paused = False
    if after_id: root.after_cancel(after_id); after_id = None
    if cap: cap.release(); cap = None
    lbl.config(image=""); lbl_info.config(text="Đã dừng. Tổng kết sẽ hiện ở đây.")
    btn_pause.config(text="Tạm dừng")

def finish_zone(_=None):
    if len(current_zone) >= 3:
        zones.append(current_zone.copy()); current_zone.clear()
        lbl_info.config(text=f"Đã chốt vùng #{len(zones)}. Vẽ tiếp hoặc mở video.")
    else:
        messagebox.showinfo("Nhắc", "Cần ít nhất 3 điểm để tạo vùng.")

def clear_zones():
    zones.clear(); current_zone.clear()
    lbl_info.config(text="Đã xóa các vùng. Click chuột trái để vẽ lại.")

def on_click(event):
    if 0 <= event.x < VIDEO_W and 0 <= event.y < VIDEO_H:
        current_zone.append((event.x, event.y))

def draw_zones(img):
    for i, poly in enumerate(zones, 1):
        pts = np.array(poly, np.int32)
        cv2.polylines(img, [pts], True, (0,0,255), 2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(img, f"Zone {i}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    if current_zone:
        pts = np.array(current_zone, np.int32)
        cv2.polylines(img, [pts], False, (0,255,0), 2)
        for p in pts: cv2.circle(img, tuple(p), 3, (0,255,0), -1)

def point_in_zone(pt, poly):
    return cv2.pointPolygonTest(np.array(poly, np.int32), pt, False) >= 0

def update_frame():
    global after_id, frame_count
    if not (running and cap): return
 
    if paused:
        after_id = root.after(100, update_frame)    
        return 

    ok, frame = cap.read()
    if not ok: stop(); return
    frame_count += 1
    frame = cv2.resize(frame, (VIDEO_W, VIDEO_H))

    result = model(frame, verbose=False)[0]
    zone_counts = [0]*len(zones)
    for box in result.boxes:
        if int(box.cls[0]) not in VEHICLE_IDS: continue
        x1,y1,x2,y2 = box.xyxy[0].cpu().tolist()
        cx, cy = (x1+x2)/2, (y1+y2)/2
        for i, poly in enumerate(zones):
            if point_in_zone((cx, cy), poly): zone_counts[i] += 1

    plotted = cv2.resize(result.plot(labels=False, conf=False), (VIDEO_W, VIDEO_H))
    draw_zones(plotted)

    if zones:
        for i,cnt in enumerate(zone_counts,1):
            cv2.putText(plotted, f"Zone {i}: {cnt}", (20, 30+30*i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
        lbl_info.config(text=" | ".join(f"Zone {i}: {c} xe" for i,c in enumerate(zone_counts,1)))
    else:
        lbl_info.config(text="Chưa có vùng. Click chuột trái để thêm điểm, rồi bấm 'Lưu vùng'.")

    imgtk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)))
    lbl.imgtk = imgtk; lbl.config(image=imgtk)
    after_id = root.after(20, update_frame)

lbl.bind("<Button-1>", on_click)
lbl.bind("<Button-3>", finish_zone)
btn_open .config(command=open_video)
btn_pause.config(command=toggle_pause)
btn_stop .config(command=stop)
btn_new  .config(command=finish_zone)
btn_clear.config(command=clear_zones)

root.mainloop()
