import os
import torch
from pathlib import Path
from roboflow import Roboflow
from ultralytics import YOLO
from sklearn.metrics import classification_report

def main():
    print("=== 1. Mengunduh Dataset dari Roboflow ===")
    rf = Roboflow(api_key="Q1flzyg1J8Z2OMweLXf3")
    project = rf.workspace("weapon-mpr3p").project("ddr-dataset-yyvzp")
    version = project.version(1)
    dataset = version.download("folder")
    
    print("\n=== 2. Memulai Training YOLO (1 Epoch untuk Coba-coba) ===")
    # Deteksi perangkat secara otomatis, gunakan CPU jika GPU tidak tersedia
    device_to_use = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Menggunakan device: {device_to_use}")
    
    model = YOLO('yolo11n-cls.pt')
    
    results = model.train(
        data=dataset.location,
        epochs=1, # Diubah menjadi 1 untuk coba/testing
        imgsz=224,
        batch=16, # Diperkecil supaya aman di memori CPU/RAM standar
        name="ddr-224-nano-1epoch",
        device=device_to_use, 
        workers=2,
        cache=False, # Disable cache untuk menghindari out of memory di RAM
    )
    
    print("\n=== 3. Evaluasi Akurasi (Testing) ===")
    best_model_path = "runs/classify/ddr-224-nano-1epoch/weights/best.pt"
    
    if not os.path.exists(best_model_path):
        print("Model weights tidak ditemukan. Training mungkin gagal.")
        return
        
    model_eval = YOLO(best_model_path)
    test_path = Path(dataset.location) / "test"
    
    y_true = []
    y_pred = []
    
    print("Memproses gambar pada folder test...")
    # Label manual untuk sinkronisasi
    for class_id, class_name in enumerate(sorted(os.listdir(test_path))):
        class_folder = test_path / class_name
        if not class_folder.is_dir(): continue
        for img_path in class_folder.glob("*.*"): 
            result = model_eval(img_path, verbose=False)[0]
            pred_class = result.probs.top1
            
            y_pred.append(pred_class)
            y_true.append(class_id)
            
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_true, y_pred, digits=4))

if __name__ == "__main__":
    main()
