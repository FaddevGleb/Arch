from ultralytics import YOLO
import numpy as np

model = YOLO('best (18).pt')

def infer_image_bbox(image):
    res_list = []
    h_img, w_img = image.shape[:2]

    result = model.predict(source=image, imgsz=1056, device=0, conf=0.15, iou=0.4)

    result_numpy = []
    
    for res in result:
        result_numpy.append(res.cpu().numpy())

    if len(result_numpy) > 0:
        for res in result_numpy:
            boxes = res.boxes
            for box in boxes:
                _label = int(box.cls[0].item()) if hasattr(box, 'cls') else 0
                if _label != 0:
                    continue
                if box.conf is None or box.conf[0].item() is None:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                xc = ((x1 + x2) / 2) / w_img
                yc = ((y1 + y2) / 2) / h_img
                w = (x2 - x1) / w_img
                h = (y2 - y1) / h_img

                conf = box.conf[0].item()
    
                res_list.append({
                    'xc': xc,
                    'yc': yc,
                    'w': w,
                    'h': h,
                    'label': 0,
                    'score': conf,
                    'w_img': w_img,
                    'h_img': h_img
                })
                
    return res_list

def predict(images):
    results = []
    if isinstance(images, np.ndarray):
        images = [images]

    for image in images:        
        image_results = infer_image_bbox(image)
        results.append(image_results)
    
    return results
