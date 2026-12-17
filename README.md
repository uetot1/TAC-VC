# TAC-VC

**Nén video cho ba tác vụ thị giác máy trên cùng một luồng bit.** TAC-VC tinh chỉnh bộ mã hóa liên khung DMC của DCVC-RT. Ở đầu thu, cùng một chuỗi ảnh giải mã phục vụ phát hiện đối tượng, phân đoạn thực thể và theo dõi bằng ByteTrack.

| Tác vụ | Đầu ra | Đánh giá |
| --- | --- | --- |
| Detection · YOLOv5s | Hộp, lớp, điểm tin cậy | Box AP50 và AP50:95 trên SFU |
| Instance Segmentation · YOLOv5s-seg | Mặt nạ từng đối tượng | Mask AP50 và AP50:95 trên KITTI-MOTS |
| Tracking · YOLOv5s + ByteTrack | Hộp và ID qua thời gian | HOTA và IDF1 theo IoU hộp trên KITTI-MOTS |

[Chạy thử](#chạy-thử-trên-cpu) · [Huấn luyện và đánh giá](EXPERIMENTS.md) · [Hàm mất mát](multitask_exp/multitask_system.py) · [ByteTrack](01_code/tracking_bytetrack/byte_adapter.py)

## Cài đặt

Các lệnh dưới đây chạy từ thư mục gốc bằng PowerShell, Python 3.12. Trên Windows, cài MSVC Build Tools với **Desktop development with C++** nếu cần biên dịch `cython-bbox` hoặc bộ mã hóa entropy.

```powershell
git clone https://github.com/uetot1/TAC-VC.git
cd TAC-VC
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip wheel "setuptools<81" numpy Cython
python -m pip install -r requirements.txt
```

Để dùng GPU với CUDA 12.1, chạy lệnh sau **trước** khi cài `requirements.txt` trong môi trường mới.

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

## Chạy thử trên CPU

### Kiểm tra mã nguồn ngay sau khi cài

Các lệnh sau dùng dữ liệu tổng hợp, không cần tải checkpoint. Bài kiểm thử đa tác vụ chạy DMCI và DMC với trọng số khởi tạo ngẫu nhiên, dùng mạng đặc trưng nhỏ thay YOLO để kiểm tra lan truyền ngược và trạng thái cố định của đầu chiếu.

```powershell
python -m unittest discover -s tests
python -m unittest discover -s 01_code -p test_training_profiles.py
python 01_code/tracking_bytetrack/byte_adapter.py
python 01_code/test_video.py score-track --self-check
python 01_code/test_video.py det --mode selfcheck
```

### Xem ba tác vụ trên ảnh của bạn

Tải hai trọng số chính thức của [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/releases/tag/v7.0). Demo kiểm tra SHA-256 khi nạp. Chỉ sử dụng checkpoint từ nguồn tin cậy.

```powershell
New-Item -ItemType Directory -Force weights
curl.exe -fL https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt -o weights/yolov5s.pt
curl.exe -fL https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s-seg.pt -o weights/yolov5s-seg.pt
```

Đặt các ảnh PNG liên tiếp, cùng kích thước vào `data/frames/`, ví dụ `000000.png`, `000001.png`. Dùng tốc độ khung hình của video nguồn và chọn một thư mục đầu ra mới cho mỗi lần chạy.

```powershell
python demo.py --frames data/frames --fps 10 --limit 8 --out outputs/demo
```

Mở **`outputs/demo/ket_qua_ba_tac_vu.png`** để xem ảnh đầu vào, hộp, mặt nạ và quỹ đạo. Tệp `inference/tracks.jsonl` lưu kết quả từng khung. Demo minh họa hai lớp người và ô tô, dùng lại các hộp YOLOv5s của nhánh theo dõi với ngưỡng hiển thị 0,25. Demo nhận PNG có sẵn và không thực hiện nén hay đo AP. Để chạy trọn quy trình từ video nguồn, xem [hướng dẫn thí nghiệm](EXPERIMENTS.md).

## Mã nguồn chính

| Đường dẫn | Vai trò |
| --- | --- |
| [01_code](01_code) | Điểm vào CLI huấn luyện, đánh giá và tính BD-rate |
| [dcvc_rt/src](dcvc_rt/src) | DMCI cho I-frame, DMC cho P-frame, bộ đệm tham chiếu và mã hóa entropy |
| [svc_machine](svc_machine) | Khởi tạo theo đặc trưng phát hiện |
| [multitask_exp](multitask_exp) | Dữ liệu, hàm mất mát, huấn luyện đa tác vụ và đánh giá mặt nạ |
| [01_code/tracking_bytetrack](01_code/tracking_bytetrack) | Suy luận ByteTrack, chấm hộp bằng TrackEval và đo tốc độ codec |
| [evaluate_vcm.py](evaluate_vcm.py) | Mã hóa, giải mã bitstream thật và tính Box AP |
| [tests](tests) | Kiểm tra codec, giao thức và gradient của hàm mất mát |

Trong bước tinh chỉnh cuối, hệ số cho phát hiện, phân đoạn và theo dõi lần lượt là **0,4 / 0,4 / 0,2** sau quy đổi thang đo. Đầu chiếu H64 và nhãn ID tạo tín hiệu học theo thời gian. Khi suy luận, ByteTrack chỉ nhận hộp, điểm tin cậy và lớp từ YOLOv5s. Nhãn chuẩn được đọc riêng ở bước chấm điểm.

## Phạm vi và nguồn tham chiếu

Repo chứa mã nguồn, cấu hình mẫu và kiểm thử. Dữ liệu, checkpoint đã huấn luyện, kết quả, tài liệu khóa luận và tệp biên dịch nằm ngoài Git. [Hướng dẫn thí nghiệm](EXPERIMENTS.md) mô tả cách tạo checkpoint TAC-VC từ các trọng số nền.

Các thành phần kế thừa giữ thông tin nguồn và giấy phép tương ứng. Xem [DCVC-RT](dcvc_rt/UPSTREAM.md), [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0) ([GPL-3.0 cho phần YOLO trong models và utils](models/LICENSE)), [ByteTrack](01_code/tracking_bytetrack/BYTETRACK_PIN.json), [TrackEval](01_code/tracking_bytetrack/TRACKEVAL_PIN.json), [VNVC](VNVC/LICENSE), [ryg_rans](third_party/ryg_rans/PIN.json) và [SVC Base](legacy_svc_base/README.md).
