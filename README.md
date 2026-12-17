<h1 align="center">TAC-VC</h1>
<p align="center">
  <strong>Task-Aware Compression for Video Coding</strong><br>
  Một luồng video cho phát hiện, phân đoạn thực thể và theo dõi đa đối tượng
</p>

<p align="center">
  <a href="#kiến-trúc">Kiến trúc</a> ·
  <a href="#kết-quả">Kết quả</a> ·
  <a href="#đường-cong-tốc-độ-bit-và-độ-chính-xác">Đường cong</a> ·
  <a href="#minh-họa">Minh họa</a> ·
  <a href="#cài-đặt">Cài đặt</a> ·
  <a href="#chạy-thử-trên-cpu">Demo</a> ·
  <a href="EXPERIMENTS.md">Thí nghiệm</a>
</p>

[![Kiến trúc TAC-VC trên nền DCVC-RT. DMCI mã hóa I-frame, DMC mã hóa P-frame và ba nhánh thị giác dùng chung ảnh giải mã.](docs/figures/architecture.png)](docs/figures/architecture.png)

<p align="center"><em>Hình 1. Hai phía giữ cùng tham chiếu trong DPB. Ba tác vụ ở đầu thu dùng chung chuỗi ảnh tái tạo.</em></p>

TAC-VC tinh chỉnh bộ nén liên khung DMC để giữ những chi tiết giúp máy nhận ra đối tượng, xác định đường biên và duy trì quỹ đạo. So với VTM-17.0, TAC-VC tiết kiệm trung bình **37,14%** theo Box AP50, **34,86%** theo Mask AP50 và **30,71%** theo HOTA trên các tập kiểm thử tương ứng.

## Kiến trúc

<p align="center">
  <a href="docs/figures/training-inference.png"><img src="docs/figures/training-inference.png" width="660" alt="Huấn luyện DMC bằng đặc trưng và nhãn ID ở nửa trên. Suy luận từ ảnh giải mã với ByteTrack ở nửa dưới."></a>
  <br><em>Hình 2. Luồng huấn luyện ở trên và luồng suy luận, đánh giá ở dưới.</em>
</p>

**Huấn luyện.** Hai mạng thị giác cố định trích đặc trưng từ ảnh gốc và ảnh tái tạo. Sai khác giữa hai tập đặc trưng cho biết quá trình nén làm thay đổi thông tin phục vụ phát hiện và phân đoạn đến mức nào. Trên hai khung liên tiếp, mặt nạ chuẩn và lớp chiếu H64 tạo biểu diễn cho từng đối tượng. Nhãn ID giúp xác định các cặp cùng đối tượng để tính mất mát theo thời gian. Ở bước cuối, chỉ DMC được cập nhật theo chi phí bit và [ba thành phần mất mát](multitask_exp/multitask_system.py) với [trọng số 0,4 / 0,4 / 0,2](multitask_exp/train_tracking_multitask.py) sau quy đổi thang đo.

**Suy luận.** Đầu thu giải mã video một lần. YOLOv5s dự đoán hộp và lớp, còn YOLOv5s-seg tạo mặt nạ cho từng đối tượng. Để duy trì ID qua các khung, [ByteTrack](01_code/tracking_bytetrack/byte_adapter.py) nhận hộp, lớp và điểm tin cậy từ một phiên YOLOv5s riêng. [TrackEval](01_code/tracking_bytetrack/score_boxes.py) chỉ đọc nhãn chuẩn sau suy luận và chấm quỹ đạo theo độ chồng lấn giữa các hộp.

## Kết quả

**BD-rate trung bình so với VTM-17.0.** Giá trị càng âm, bộ nén càng tiết kiệm bit ở cùng mức chất lượng tác vụ. Mỗi hàng là trung bình trên các chuỗi của tập kiểm thử ghi trong bảng.

| Tác vụ | Tập kiểm thử | Thước đo | DCVC-RT | VNVC | **TAC-VC** |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Phát hiện | SFU C/D · 8 chuỗi | Box AP50 | −28,43% | −30,68% | **−37,14%** |
| Phát hiện | SFU C/D · 8 chuỗi | Box AP50:95 | −29,87% | −32,32% | **−37,38%** |
| Phân đoạn | KITTI-MOTS · 9 chuỗi | Mask AP50 | −22,63% | −28,14% | **−34,86%** |
| Phân đoạn | KITTI-MOTS · 9 chuỗi | Mask AP50:95 | −23,12% | −28,39% | **−34,62%** |
| Theo dõi | KITTI-MOTS · 9 chuỗi | HOTA | −18,87% | −24,95% | **−30,71%** |
| Theo dõi | KITTI-MOTS · 9 chuỗi | IDF1 | −19,24% | −23,85% | **−30,52%** |

*Số liệu và hình minh họa trích từ Chương 3 và 4 của khóa luận TAC-VC. [Xem quy trình đánh giá](EXPERIMENTS.md).*

## Đường cong tốc độ bit và độ chính xác

Trục ngang biểu thị số bit trên mỗi điểm ảnh (BPP). Tại cùng BPP, đường cao hơn cho thấy độ chính xác tốt hơn. **Đường màu tím có dấu sao** biểu diễn TAC-VC. Các ô nhỏ phóng to dải 0,05–0,16 BPP. SVC\* dùng BPP ước lượng. Nhấn vào từng hình để xem bản lớn.

### Detection · Box AP50

[![BPP và Box AP50 trên PartyScene, RaceHorses lớp C, BlowingBubbles và RaceHorses lớp D](docs/figures/box-ap50.png)](docs/figures/box-ap50.png)

**Hình 3.** Trên RaceHorses, đường TAC-VC nằm bên trái đường VTM-17.0 ở cả hai độ phân giải trong vùng bitrate thấp. BD-rate so với VTM-17.0 đạt **−54,83%** ở Class C và **−53,29%** ở Class D.

### Instance Segmentation · Mask AP50

[![BPP và Mask AP50 trên KITTI-MOTS 0002, 0008, 0013 và 0014](docs/figures/mask-ap50.png)](docs/figures/mask-ap50.png)

**Hình 4.** Ở vùng bitrate thấp, Mask AP50 của TAC-VC tăng sớm trên các chuỗi 0002, 0013 và 0014. Trên chuỗi 0014, BD-rate theo Mask AP50 đạt **−46,91%** so với VTM-17.0.

### Tracking · HOTA và IDF1

[![BPP và HOTA khi chạy ByteTrack trên KITTI-MOTS 0002, 0008, 0013 và 0014](docs/figures/hota.png)](docs/figures/hota.png)

**Hình 5.** HOTA phản ánh cả chất lượng phát hiện và khả năng liên kết đối tượng. Trên KITTI 0013, TAC-VC đạt BD-rate **−47,83%** theo HOTA và **−49,85%** theo IDF1 so với VTM-17.0.

<details>
<summary><strong>Xem thêm đường cong BPP–IDF1 trên cùng bốn chuỗi</strong></summary>

[![BPP và IDF1 khi chạy ByteTrack trên KITTI-MOTS 0002, 0008, 0013 và 0014](docs/figures/idf1.png)](docs/figures/idf1.png)

**Hình 6.** IDF1 đo khả năng giữ đúng danh tính đối tượng qua thời gian. Mỗi điểm trên đường cong ứng với một mức nén của cùng chuỗi video.

</details>

## Minh họa

Các ví dụ dưới đây đặt cùng một vùng ảnh cạnh nhau để so sánh dự đoán của bốn bộ nén. Mức BPP ghi trên từng ảnh có thể khác nhau. Bảng BD-rate phía trên tổng hợp kết quả trên toàn bộ chuỗi.

### Phát hiện người ở xa

[![Khung 380 của BQSquare. Vòng vàng A đánh dấu người gần mép phải, hộp xanh lá là dự đoán khớp.](docs/figures/detection.jpg)](docs/figures/detection.jpg)

**Hình 7 · BQSquare, khung 380.** Người ở vị trí A chỉ chiếm khoảng 12 × 45 pixel. Trên ảnh TAC-VC, YOLOv5s phát hiện đúng người này với IoU **0,767** ở ngưỡng tin cậy 0,25.

### Phân đoạn xe nhỏ

<p align="center">
  <a href="docs/figures/segmentation.jpg"><img src="docs/figures/segmentation.jpg" width="740" alt="KITTI 0014, khung 43. Cột phải phóng to xe trong vòng vàng A. Mặt nạ xanh lá ở hàng TAC-VC khớp xe."></a>
</p>

**Hình 8 · KITTI 0014, khung 43.** Cột bên phải phóng to chiếc xe 28 × 18 pixel tại A. Mặt nạ trên ảnh TAC-VC đạt IoU **0,600** ở mức **0,0231 BPP** tính trên đoạn video 128 khung.

### Duy trì quỹ đạo qua nhiều khung

[![So sánh quỹ đạo xe ở khung 57, 61 và 65. TAC-VC giữ ID 5 ở cả ba thời điểm.](docs/figures/tracking.png)](docs/figures/tracking.png)

**Hình 9 · Khung 57, 61 và 65.** Trên ảnh TAC-VC, ByteTrack đã nhận ra chiếc xe ở khung 57 và giữ **ID 5** tại cả ba thời điểm. Hộp vàng nét đứt là nhãn chuẩn, hộp xanh là dự đoán khớp với IoU từ 0,5. `MISS` nghĩa là chưa có quỹ đạo khớp. Mỗi cột có hệ ID riêng.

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

## Phạm vi và nguồn tham chiếu

Kho mã nguồn có [các hình trích từ khóa luận](docs/figures), cấu hình mẫu và kiểm thử. Bộ dữ liệu, checkpoint đã huấn luyện, kết quả thô, toàn văn khóa luận và tệp biên dịch được lưu riêng. [Hướng dẫn thí nghiệm](EXPERIMENTS.md) mô tả cách tạo checkpoint TAC-VC từ các trọng số nền.

Các thành phần kế thừa giữ thông tin nguồn và giấy phép tương ứng. Xem [DCVC-RT](dcvc_rt/UPSTREAM.md), [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0) ([GPL-3.0 cho phần YOLO trong models và utils](models/LICENSE)), [ByteTrack](01_code/tracking_bytetrack/BYTETRACK_PIN.json), [TrackEval](01_code/tracking_bytetrack/TRACKEVAL_PIN.json), [VNVC](VNVC/LICENSE), [ryg_rans](third_party/ryg_rans/PIN.json) và [SVC Base](legacy_svc_base/README.md).
