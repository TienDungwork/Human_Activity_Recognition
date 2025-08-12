import torch
import torch.nn as nn
import timm
from torchvision import transforms
import cv2
import numpy as np
from threading import Thread, Lock
import time

# Định nghĩa transform cho frame webcam
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Định nghĩa label map (dựa trên dataset)
label_map = {
    0: 'calling', 1: 'clapping', 2: 'cycling', 3: 'dancing', 4: 'drinking',
    5: 'eating', 6: 'fighting', 7: 'hugging', 8: 'laughing', 9: 'listening_to_music',
    10: 'running', 11: 'sitting', 12: 'sleeping', 13: 'texting', 14: 'using_laptop'
}

# Tải mô hình đã huấn luyện
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=15)
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model = model.to(device)
model.eval()

# Biến toàn cục để lưu trữ frame và kết quả dự đoán
latest_frame = None
latest_prediction = "None"
latest_confidence = 0.0
lock = Lock()
running = True
predict_interval = 0.1  # Dự đoán mỗi 0.1 giây (~10 FPS)

# Hàm dự đoán từ frame
def model_inference():
    global latest_prediction, latest_confidence, running
    last_predict_time = 0
    while running:
        current_time = time.time()
        if current_time - last_predict_time < predict_interval:
            time.sleep(0.01)
            continue

        with lock:
            if latest_frame is None:
                continue
            frame_rgb = latest_frame.copy()

        # Chuẩn bị frame cho mô hình
        input_tensor = transform(frame_rgb).unsqueeze(0).to(device)

        # Dự đoán với mô hình
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()

        # Cập nhật kết quả dự đoán
        with lock:
            latest_prediction = label_map[predicted_class]
            latest_confidence = confidence

        last_predict_time = current_time

# Hàm chính để đọc và hiển thị webcam
def webcam_stream():
    global latest_frame, running
    cap = cv2.VideoCapture(0)  # Mở webcam
    if not cap.isOpened():
        print("Error: Không thể mở webcam")
        return

    # Tăng FPS bằng cách giảm độ phân giải
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while running:
        ret, frame = cap.read()
        if not ret:
            print("Error: Không thể đọc frame từ webcam")
            break

        # Chuyển đổi frame sang RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Cập nhật frame mới nhất
        with lock:
            latest_frame = frame_rgb

        # Hiển thị nhãn dự đoán trên frame
        label_text = f"{latest_prediction}: {latest_confidence:.2f}"
        cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Hiển thị frame
        cv2.imshow('Action Recognition', frame)

        # Thoát nếu nhấn phím Esc (mã 27)
        if cv2.waitKey(1) & 0xFF == 27:
            running = False

    cap.release()
    cv2.destroyAllWindows()

# Khởi động luồng dự đoán
inference_thread = Thread(target=model_inference)
inference_thread.start()

# Chạy luồng webcam trong luồng chính
webcam_stream()

# Đảm bảo dừng luồng dự đoán
running = False
inference_thread.join()