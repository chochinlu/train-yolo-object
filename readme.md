# Train YOLO object for detecting models

Install:

```
conda install -c pytorch -c nvidia -c conda-forge pytorch torchvision pytorch-cuda=12.4 ultralytics
```

Train:

```
yolo detect train data=data.yaml model=yolo11s.pt epochs=60 imgsz=640
```
