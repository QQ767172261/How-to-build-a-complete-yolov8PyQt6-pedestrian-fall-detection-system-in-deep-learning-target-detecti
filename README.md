深度学习目标检测中 如何构建一个完整的yolov8+PyQt6行人跌倒检测系统。集成三个不同的YOLOv8模型（Yolov8, Yolov8-Ghost, Yolov8-CCFM）

Yolov8 行人跌倒检测系统

@[toc]

实现项目所需要的_项目文件：
①项目源码
②yolov8相关代码 可用此代码训练yolov8模型
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/29d895cbe45a40beb6e27dec077ea93b.png)

实现项目系统功能:

①行人跌倒检测（图像、视频、摄像头检测）
②显示检测速度以及画面检测行人是否跌倒
③特制轻量级yolov8模型权重，在1080ti显卡下能做到100Hz的实时检测
④支持可调节iou，conf![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5faba2d0b07a4f3eb72505ae478f8801.png)


实现：——系统界面支持保存检测图像以及检测视频
所用技术:
那么就需要_三个模型，一个是Yolov8，一个是yolov8-ghost，一个是yolov8_CCFM，三个模型都经过了剪枝处理，推理速度快。利用PyQt6写界面

运行本项目需要配置好pytorch环境，以及安装opencv,timm,psutil,PyQt6等少量依赖![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/baafe378b90a4f2ea29c128e9c9eb863.png)


2、PyQt6源码

## 以下文字及代码仅供参考

为了构建一个完整的行人跌倒检测系统，我们将详细描述从数据预处理到环境部署、数据集准备、模型定义、训练、评估以及结果分析与可视化等各个步骤。以下是详细的指南和代码示例。

### 1. 数据预处理

#### 数据集准备

确保你的数据集按照YOLO格式组织，并包含以下内容：

- 图像文件夹 (`images/`)
- 标签文件夹 (`labels/`)
- 数据集配置文件 (`dataset.yaml`)

每个图像对应一个同名的`.txt`文件作为标注文件，其中包含物体的位置信息（边界框坐标）和类别ID。标签文件应包括行人正常站立和跌倒两种状态。

```yaml
# dataset.yaml
train: ./dataset/images/train
val: ./dataset/images/valid

nc: 2  # Number of classes (standing, fallen)
names: ['standing', 'fallen']
```

#### 图像预处理

编写脚本对图像进行预处理，如调整大小、归一化等。

```python
import cv2
import os

def preprocess_image(image_path, output_size=(640, 640)):
    image = cv2.imread(image_path)
    resized_image = cv2.resize(image, output_size)
    normalized_image = resized_image / 255.0
    return normalized_image

def preprocess_dataset(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            preprocessed_image = preprocess_image(input_path)
            cv2.imwrite(output_path, preprocessed_image * 255)  # Save as uint8

# 示例调用
preprocess_dataset('path/to/raw_images', 'path/to/preprocessed_images')
```

### 2. 环境部署

确保安装了所有必要的依赖库：

```bash
pip install -r requirements.txt
```

`requirements.txt`内容示例：

```
torch>=1.9.0
opencv-python
timm
psutil
PyQt6
numpy
matplotlib
```

### 3. 数据集准备

将数据集划分为训练集和验证集，并为每个集合创建相应的标签文件。

```python
import random
import shutil
import os

def split_dataset(src_dir, dst_train_dir, dst_val_dir, val_ratio=0.2):
    images = [f for f in os.listdir(os.path.join(src_dir, 'images')) if f.endswith(('png', 'jpg', 'jpeg'))]
    labels = [f for f in os.listdir(os.path.join(src_dir, 'labels')) if f.endswith('txt')]

    random.shuffle(images)
    split_idx = int(len(images) * (1 - val_ratio))

    for i, img in enumerate(images):
        label = img.replace('.jpg', '.txt').replace('.png', '.txt')
        if i < split_idx:
            shutil.copy(os.path.join(src_dir, 'images', img), os.path.join(dst_train_dir, 'images', img))
            shutil.copy(os.path.join(src_dir, 'labels', label), os.path.join(dst_train_dir, 'labels', label))
        else:
            shutil.copy(os.path.join(src_dir, 'images', img), os.path.join(dst_val_dir, 'images', img))
            shutil.copy(os.path.join(src_dir, 'labels', label), os.path.join(dst_val_dir, 'labels', label))

# 示例调用
split_dataset('path/to/dataset', 'path/to/train', 'path/to/val')
```

### 4. 模型定义

#### YOLOv8 模型定义 (`yolov8_detector.py`)

```python
from ultralytics import YOLO

class YOLOv8Detector:
    def __init__(self, model_path='models/yolov8_best.pt', conf_thres=0.5, iou_thres=0.45):
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def detect(self, image, conf_thres=None, iou_thres=None):
        results = self.model(image, conf=conf_thres or self.conf_thres, iou=iou_thres or self.iou_thres)
        return results[0].boxes.cpu().numpy()

    def draw_boxes(self, image, boxes, labels=None):
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if labels:
                label = labels[int(box.cls)]
                cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return image
```

### 5. 训练模型

编写训练脚本来启动训练过程。

```python
from yolov8_detector import YOLOv8Detector

def train_model():
    detector = YOLOv8Detector(model_path='models/yolov8n.yaml')  # 使用预定义配置或自定义模型
    results = detector.model.train(data='dataset.yaml', epochs=100, imgsz=640)

if __name__ == '__main__':
    train_model()
```

### 6. 评估模型

编写评估脚本来测试模型性能，并计算mAP等指标。

```python
from yolov8_detector import YOLOv8Detector

def evaluate_model():
    detector = YOLOv8Detector(model_path='runs/detect/train/weights/best.pt')  # 加载最佳模型权重
    results = detector.model.val(data='dataset.yaml')
    print(results)

if __name__ == '__main__':
    evaluate_model()
```

### 7. 结果分析与可视化

编写脚本以分析和可视化检测结果。

```python
import matplotlib.pyplot as plt
import numpy as np
import cv2

def plot_detection_results(image_paths, detection_results):
    fig, axes = plt.subplots(len(image_paths), 1, figsize=(10, len(image_paths) * 5))
    if len(image_paths) == 1:
        axes = [axes]

    for ax, image_path, result in zip(axes, image_paths, detection_results):
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        for det in result:
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        ax.imshow(image)
        ax.axis('off')

    plt.tight_layout()
    plt.show()

# 示例调用
image_paths = ['path/to/image1.jpg', 'path/to/image2.jpg']
detection_results = [detector.detect(cv2.imread(path)) for path in image_paths]
plot_detection_results(image_paths, detection_results)
```

### 8. 集成与部署

使用PyQt6构建图形用户界面，并集成上述功能模块。

#### PyQt6 图形用户界面 (`gui.py`)

```python
import sys
from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QLineEdit
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QTimer
import cv2
import numpy as np
from yolov8_detector import YOLOv8Detector  # 假设这是你的YOLOv8检测器类

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("行人跌倒检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        self.layout = QVBoxLayout(self.central_widget)

        self.image_label = QLabel(self)
        self.layout.addWidget(self.image_label)

        self.load_video_button = QPushButton('选择视频', self)
        self.load_video_button.clicked.connect(self.open_file_dialog)
        self.layout.addWidget(self.load_video_button)

        self.start_camera_button = QPushButton('打开摄像头', self)
        self.start_camera_button.clicked.connect(self.start_camera)
        self.layout.addWidget(self.start_camera_button)

        self.iou_input = QLineEdit(self)
        self.iou_input.setPlaceholderText('输入IOU阈值')
        self.layout.addWidget(self.iou_input)

        self.conf_input = QLineEdit(self)
        self.conf_input.setPlaceholderText('输入置信度阈值')
        self.layout.addWidget(self.conf_input)

        self.save_button = QPushButton('保存结果', self)
        self.save_button.clicked.connect(self.save_result)
        self.layout.addWidget(self.save_button)

        self.detector = YOLOv8Detector(model_path='models/yolov8_best.pt')

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.video_capture = None
        self.current_frame = None

    def open_file_dialog(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi)")
        if file_name:
            self.start_video(file_name)

    def start_camera(self):
        self.start_video(0)

    def start_video(self, source):
        self.video_capture = cv2.VideoCapture(source)
        self.timer.start(30)  # 设置定时器间隔，单位为毫秒

    def update_frame(self):
        ret, frame = self.video_capture.read()
        if ret:
            iou_thres = float(self.iou_input.text()) if self.iou_input.text() else 0.45
            conf_thres = float(self.conf_input.text()) if self.conf_input.text() else 0.5
            results = self.detector.detect(frame, conf_thres=conf_thres, iou_thres=iou_thres)
            frame_with_boxes = self.detector.draw_boxes(frame, results)

            rgb_image = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            p = convert_to_Qt_format.scaled(800, 600, Qt.AspectRatioMode.KeepAspectRatio)
            self.image_label.setPixmap(QPixmap.fromImage(p))
            self.current_frame = frame_with_boxes
        else:
            self.timer.stop()

    def save_result(self):
        if self.current_frame is not None:
            file_name, _ = QFileDialog.getSaveFileName(self, "保存图片", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
            if file_name:
                cv2.imwrite(file_name, self.current_frame)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
```

### 注意事项

- **蓝牌和绿牌检测**：虽然这里讨论的是行人跌倒检测，但如果你有其他特定需求（如车牌识别），请根据实际情况调整模型训练和检测逻辑。
- **模型优化**：考虑到三个特制轻量级YOLOv8模型（Yolov8, Yolov8-Ghost, Yolov8-CCFM），可以在实际部署时选择最适合应用场景的模型。
- **性能调整**：允许用户调节IOU阈值和置信度阈值，以适应不同场景下的检测精度需求。
- **保存功能**：在`update_frame`方法中添加逻辑，支持保存检测后的图像及视频。
- **多线程处理**：对于长时间运行的任务，例如从摄像头读取数据或保存视频，可以考虑使用多线程或多进程技术来避免阻塞主线程。

构建一个完整的行人跌倒检测系统。

为了创建一个行人跌倒检测系统，使用PyQt6作为图形用户界面，并集成三个不同的YOLOv8模型（Yolov8, Yolov8-Ghost, Yolov8-CCFM），你可以按照以下步骤进行。这里我们将重点放在如何选择模型、加载模型以及在GUI中实现切换模型的功能上。

### PyQt6 GUI 集成多个模型

#### `gui.py`

```python
import sys
from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QLineEdit, QComboBox
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QTimer
import cv2
import numpy as np
from yolov8_detector import YOLOv8Detector  # 假设这是你的YOLOv8检测器类

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("行人跌倒检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        self.layout = QVBoxLayout(self.central_widget)

        self.image_label = QLabel(self)
        self.layout.addWidget(self.image_label)

        self.model_selector = QComboBox(self)
        self.model_selector.addItems(['Yolov8', 'Yolov8-Ghost', 'Yolov8-CCFM'])
        self.model_selector.currentIndexChanged.connect(self.change_model)
        self.layout.addWidget(self.model_selector)

        self.load_video_button = QPushButton('选择视频', self)
        self.load_video_button.clicked.connect(self.open_file_dialog)
        self.layout.addWidget(self.load_video_button)

        self.start_camera_button = QPushButton('打开摄像头', self)
        self.start_camera_button.clicked.connect(self.start_camera)
        self.layout.addWidget(self.start_camera_button)

        self.iou_input = QLineEdit(self)
        self.iou_input.setPlaceholderText('输入IOU阈值')
        self.layout.addWidget(self.iou_input)

        self.conf_input = QLineEdit(self)
        self.conf_input.setPlaceholderText('输入置信度阈值')
        self.layout.addWidget(self.conf_input)

        self.save_button = QPushButton('保存结果', self)
        self.save_button.clicked.connect(self.save_result)
        self.layout.addWidget(self.save_button)

        self.models = {
            'Yolov8': 'models/yolov8_best.pt',
            'Yolov8-Ghost': 'models/yolov8_ghost_best.pt',
            'Yolov8-CCFM': 'models/yolov8_ccfm_best.pt'
        }
        self.detector = YOLOv8Detector(model_path=self.models['Yolov8'])  # 默认加载第一个模型

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.video_capture = None
        self.current_frame = None

    def change_model(self, index):
        selected_model = self.model_selector.itemText(index)
        self.detector = YOLOv8Detector(model_path=self.models[selected_model])

    def open_file_dialog(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi)")
        if file_name:
            self.start_video(file_name)

    def start_camera(self):
        self.start_video(0)

    def start_video(self, source):
        self.video_capture = cv2.VideoCapture(source)
        self.timer.start(30)  # 设置定时器间隔，单位为毫秒

    def update_frame(self):
        ret, frame = self.video_capture.read()
        if ret:
            iou_thres = float(self.iou_input.text()) if self.iou_input.text() else 0.45
            conf_thres = float(self.conf_input.text()) if self.conf_input.text() else 0.5
            results = self.detector.detect(frame, conf_thres=conf_thres, iou_thres=iou_thres)
            frame_with_boxes = self.detector.draw_boxes(frame, results)

            rgb_image = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            p = convert_to_Qt_format.scaled(800, 600, Qt.AspectRatioMode.KeepAspectRatio)
            self.image_label.setPixmap(QPixmap.fromImage(p))
            self.current_frame = frame_with_boxes
        else:
            self.timer.stop()

    def save_result(self):
        if self.current_frame is not None:
            file_name, _ = QFileDialog.getSaveFileName(self, "保存图片", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
            if file_name:
                cv2.imwrite(file_name, self.current_frame)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
```

### 模型定义 (`yolov8_detector.py`)

确保每个模型都有对应的权重文件（`.pt`），并且路径已经在上面的代码中正确设置。以下是简化版的YOLOv8检测器类示例：

```python
from ultralytics import YOLO

class YOLOv8Detector:
    def __init__(self, model_path='models/yolov8_best.pt', conf_thres=0.5, iou_thres=0.45):
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def detect(self, image, conf_thres=None, iou_thres=None):
        results = self.model(image, conf=conf_thres or self.conf_thres, iou=iou_thres or self.iou_thres)
        return results[0].boxes.cpu().numpy()

    def draw_boxes(self, image, boxes, labels=None):
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if labels:
                label = labels[int(box.cls)]
                cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return image
```

### 注意事项

- **模型路径**：请根据实际情况调整模型路径。
- **模型剪枝**：既然你提到所有模型都经过了剪枝处理，那么你需要确保这些优化后的模型已经准备好，并且可以在上述代码中正确加载。
- **性能优化**：对于长时间运行的任务，例如从摄像头读取数据或保存视频，可以考虑使用多线程或多进程技术来避免阻塞主线程。
- **错误处理**：添加适当的错误处理机制以增强程序的健壮性。
- **用户反馈**：当模型切换时，可以给用户提供一些视觉或文本上的反馈，告知他们当前使用的模型。


