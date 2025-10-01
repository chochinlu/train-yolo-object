# YOLO 物件偵測模型訓練與偵測流程

本專案提供一個完整的工具集，用於訓練自訂的 YOLO 物件偵測模型。流程涵蓋了從資料準備、設定檔自動產生、資料集分割、模型訓練到最終的即時偵測。

## 功能特色

- **自動化設定**：`gen_config.py` 會根據您的類別檔案 (`classes.txt`) 自動產生 YOLO 所需的 `data.yaml` 設定檔。
- **資料集分割**：`train_val_split.py` 可將您的資料集隨機分割為訓練集和驗證集。
- **整合式訓練腳本**：`train.py` 將資料分割、設定檔產生和模型訓練整合為單一指令，並提供彈性參數以自訂訓練過程。
- **即時偵測**：`detect.py` 可使用訓練好的模型，在即時相機畫面或影片檔案上進行物件偵測。

## 環境安裝

建議使用 Conda 來建立獨立的環境，並安裝所有必要的套件。

```bash
# 安裝 PyTorch, CUDA, 和 ultralytics
conda install -c pytorch -c nvidia -c conda-forge pytorch torchvision pytorch-cuda=12.4 ultralytics
```

## 使用流程

請依照以下步驟來完成模型的訓練與偵測。

### 步驟 1：準備您的資料

1.  **建立資料夾**：
    在專案根目錄下，主要的資料都將圍繞 `custom_data` 資料夾進行。請建立以下結構：

    ```
    /custom_data
        ├── images/      <-- 將您所有的圖片 (e.g., .jpg, .png) 放在這裡
        ├── labels/      <-- 將您所有的 YOLO 格式標籤檔 (.txt) 放在這裡
        └── classes.txt  <-- 建立一個純文字檔，每行一個類別名稱
    ```

2.  **建立類別檔案 (`classes.txt`)**：
    這個檔案定義了您要偵測的物件類別。例如：

    ```
    corn_silk_tea
    mocca
    nescafe_dark_roast_cold_brew
    nescafe_mid_roast_cold_brew
    ucc_drip_coffee
    ```

### 步驟 2：執行整合式訓練腳本

`train.py` 腳本會自動處理資料分割、設定檔產生和模型訓練。

#### 基本訓練

直接執行以下指令，將會使用預設參數進行完整的訓練流程：

```bash
python train.py
```

這會依序執行：

1.  執行 `train_val_split.py`，將 `custom_data` 的資料分割並存放到 `data/train` 和 `data/validation`。
2.  執行 `gen_config.py`，產生 `data.yaml`。
3.  使用 `yolov11s.pt` 預訓練模型開始訓練。

#### 自訂參數訓練

您可以透過傳遞參數來自訂訓練過程：

```bash
python train.py --model yolo11s.pt --epochs 50 --batch 8 --device cuda
```

### 步驟 3：進行物件偵測

訓練完成後，最佳的模型權重會儲存在 `runs/train/exp/weights/best.pt`。您可以使用 `detect.py` 來進行偵測。

#### 使用網路攝影機即時偵測

```bash
# 使用預設權重和第 0 號相機
python detect.py --source 0

# 指定您剛訓練好的權重
python detect.py --source 0 --weights runs/train/exp/weights/best.pt --conf 0.4
```

#### 偵測影片檔案

```bash
python detect.py --source /path/to/your/video.mp4 --weights runs/train/exp/weights/best.pt
```

---

## 腳本參數詳解

### `train.py`

整合式訓練腳本。

| 參數           | 預設值        | 說明                                            |
| :------------- | :------------ | :---------------------------------------------- |
| `--datapath`   | `custom_data` | 包含 `images` 和 `labels` 的來源資料夾路徑。    |
| `--train_pct`  | `0.8`         | 訓練集所佔的比例 (例如 0.8 表示 80%)。          |
| `--model`      | `yolov11s.pt` | 用於訓練的預訓練模型檔案。                      |
| `--epochs`     | `60`          | 訓練的總輪數。                                  |
| `--imgsz`      | `640`         | 訓練時輸入圖片的尺寸。                          |
| `--batch`      | `16`          | 每個批次的圖片數量。                            |
| `--device`     | `cuda`        | 訓練裝置，可為 `cpu` 或 `cuda`。                |
| `--skip_split` | (無)          | 若設定此旗標，將跳過資料分割步驟。              |
| `--skip_train` | (無)          | 若設定此旗標，將跳過模型訓練。                  |
| `--validate`   | (無)          | 執行驗證，會自動尋找最新訓練的 `best.pt` 模型。 |

### `detect.py`

用於即時或影片偵測。

| 參數        | 預設值                               | 說明                                               |
| :---------- | :----------------------------------- | :------------------------------------------------- |
| `--source`  | `0`                                  | 偵測來源。可以是相機索引 (如 `0`) 或影片檔案路徑。 |
| `--weights` | `runs/detect/train2/weights/best.pt` | 模型權重檔案的路徑。                               |
| `--conf`    | `0.25`                               | 物件偵測的信心度閾值，低於此值的偵測結果將被過濾。 |

### 獨立腳本

您也可以獨立執行 `gen_config.py` 和 `train_val_split.py`，以進行更細緻的操作。

- **`python gen_config.py`**: 根據 `custom_data/classes.txt` 產生 `data.yaml`。
- **`python train_val_split.py --datapath custom_data --train_pct 0.8`**: 將資料分割到 `data/` 目錄下。
