#
# 使用 ultralytics YOLO 在相機或影片上進行物件偵測
# python detect.py --source 0
# python detect.py --source path/to/video.mp4 --weights runs/detect/train2/weights/best.pt --conf 0.3
#

import cv2
import sys
import argparse
import os


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Camera/Video detection with ultralytics YOLO"
    )
    p.add_argument(
        "--source", default="0", help="Camera index or video/file path (default: 0)"
    )
    p.add_argument(
        "--weights",
        default="runs/detect/train2/weights/best.pt",
        help="Path to weights file (default: runs/detect/train2/weights/best.pt)",
    )
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = p.parse_args(argv[1:])
    # try convert source to int (camera index)
    try:
        args.source = int(args.source)
    except Exception:
        pass
    return args


def open_capture(src):
    capture = cv2.VideoCapture(src)
    if not capture.isOpened():
        sys.stderr.write(f"Failed to open video source: {src}\n")
        sys.stderr.write(
            "Hints: In WSL2, /dev/video* 可能不存在。請在 Windows 啟用相機權限，並使用 WSLg。\n"
        )
        sys.exit(1)
    # Apply Logitech C270 recommended settings
    try:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass
    return capture


def draw_boxes(frame, model, result):
    """
    在 frame 上畫 boxes, labels, conf
    model: 已載入的 YOLO 物件 (用於取得 class names)
    result: ultralytics inference 結果的第一個元素
    """
    try:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return frame
        # 取得 numpy array
        xyxy = boxes.xyxy.cpu().numpy()  # shape (N,4)
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
    except Exception:
        # 若物件結構不同，直接返回原圖
        return frame

    for (x1, y1, x2, y2), cid, conf in zip(xyxy, cls_ids, confs):
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        name = model.names.get(cid, str(cid)) if hasattr(model, "names") else str(cid)
        label = f"{name} {conf:.2f}"
        t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.rectangle(
            frame, (x1, y1 - t_size[1] - 6), (x1 + t_size[0] + 6, y1), color, -1
        )
        cv2.putText(
            frame, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )
    return frame


def main(argv):
    args = parse_args(argv)
    source = open_capture(args.source)

    # 載入模型
    try:
        from ultralytics import YOLO
    except Exception:
        sys.stderr.write("請安裝 ultralytics: pip install ultralytics\n")
        sys.exit(1)

    if not os.path.exists(args.weights):
        sys.stderr.write(f"指定的權重檔不存在: {args.weights}\n")
        sys.exit(1)

    model = YOLO(args.weights)
    win_name = "Camera Preview"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            has_frame, frame = source.read()
            if not has_frame:
                break

            # 推論（ultralytics 可以直接接受 numpy frame）
            try:
                results = model(frame, conf=args.conf)
                result = results[0]
                frame = draw_boxes(frame, model, result)
            except Exception as e:
                # 若推論失敗，仍顯示原始影格並將錯誤輸出到 stderr
                sys.stderr.write(f"Inference error: {e}\n")

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv)
