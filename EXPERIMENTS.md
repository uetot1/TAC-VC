# Huấn luyện và đánh giá TAC-VC

Cài môi trường và tải hai tệp YOLO theo [README](README.md). Các ví dụ PowerShell chạy tại thư mục gốc. Chọn tên mới cho mỗi lần thử để giữ kết quả cũ.

## Dữ liệu và trọng số

| Thư mục | Nội dung cần chuẩn bị |
| --- | --- |
| `weights/` | `yolov5s.pt` và `yolov5s-seg.pt` bản v7.0 |
| `checkpoints/dcvc_rt/` | `cvpr2025_image.pth.tar` và `cvpr2025_video.pth.tar` từ [Microsoft DCVC-RT](https://github.com/microsoft/DCVC/tree/819c219/DCVC-family/DCVC-RT) |
| `data/vimeo/` | Vimeo-90K Septuplet gồm `sequences/`, `sep_trainlist.txt`, `sep_testlist.txt`. Mỗi clip có `im1.png` đến `im7.png` |
| `data/kitti/images/`, `data/kitti/instances/` | Ảnh RGB và nhãn ID PNG 16 bit của KITTI-MOTS dưới dạng `0000/000000.png`. Xem [12 chuỗi huấn luyện và 9 chuỗi đánh giá](multitask_exp/tracking_data.py) |
| `data/sfu/` | Ảnh SFU Class C/D, một tệp nhãn YOLO tương ứng mỗi ảnh và `manifest.json` theo [mẫu](dataset_manifest_example.json). Mỗi dòng gồm lớp, tọa độ tâm x và y, chiều rộng và chiều cao đã chuẩn hóa |

## Tạo checkpoint

Các câu lệnh sau minh họa cách nối các giai đoạn từ đầu với GPU CUDA. Số epoch và lựa chọn checkpoint có thể thay đổi theo lần huấn luyện. Dùng đúng tệp checkpoint của lần chạy gốc nếu cần đối chiếu chính xác các bảng trong khóa luận.

```powershell
$i = "checkpoints/dcvc_rt/cvpr2025_image.pth.tar"
$p = "checkpoints/dcvc_rt/cvpr2025_video.pth.tar"
$det = "weights/yolov5s.pt"
$seg = "weights/yolov5s-seg.pt"
$base = @("--dataset","data/vimeo","--model_path_i",$i,"--model_path_p",$p,"--det_weights",$det,"--save_dir","outputs","--amp")

python 01_code/train_video.py det-exact @base --run_name det --epochs 30
python 01_code/train_video.py det-seg-exact @base --run_name spatial --epochs 3 --det_mode frozen --seg_weights $seg --seg_scale 0.0534884498437598 --init_checkpoint outputs/det/epoch_0011.pth
```

Giai đoạn đầu học đặc trưng phát hiện trên Vimeo-90K. Bước tiếp theo lấy DMC ở epoch 11 làm điểm khởi tạo và dùng hai mạng thị giác cố định. Khi chuyển sang ba tác vụ, cần tệp `last.pth.tar` của bước hai vì tệp này giữ cả trạng thái Adam.

```powershell
$head = @("--images-root","data/kitti/images","--masks-root","data/kitti/instances","--seg-weights",$seg,"--tracking-head","outputs/H64.pth","--save-dir","outputs")
python 01_code/train_video.py three-task --stage head @head

$codec = @("--det-weights",$det,"--image-ckpt",$i,"--video-ckpt",$p,"--init-checkpoint","outputs/spatial/last.pth.tar","--run-name","TAC-VC")
python 01_code/train_video.py three-task --stage probe @head @codec
python 01_code/train_video.py three-task --stage train @head @codec --epochs 3
```

Giai đoạn `head` học H64 từ các khung gốc trong 200 lần cập nhật hợp lệ. Giai đoạn `probe` kiểm tra gradient của tín hiệu theo dõi đi đến DMC trong khi H64 giữ nguyên. Giai đoạn `train` tinh chỉnh DMC với hai P-frame cho mỗi I-frame. [Mã huấn luyện](multitask_exp/train_tracking_multitask.py) đặt hệ số 0,4 / 0,4 / 0,2 và hiệu chuẩn hệ số theo dõi trên dữ liệu huấn luyện. Xem [hàm mất mát](multitask_exp/multitask_system.py) và [liên kết theo ID khi học](multitask_exp/tracking.py).

## Đánh giá bằng bitstream thật

Cần GPU CUDA, trình biên dịch C++17 và mô-đun entropy. Trên Windows, dùng Developer PowerShell của Visual Studio. Tệp `$tac` bên dưới là ví dụ checkpoint sau epoch 2.

```powershell
python -m pip install --no-build-isolation ./dcvc_rt/src/cpp
python -c "import MLCodec_extensions_cpp"
$tac = "outputs/TAC-VC/epoch_0002.pth"
$evalArgs = @("--image-ckpt",$i,"--video-ckpt",$tac,"--method-name","TAC-VC","--qps","0","21","42","63","--force-zero-thres","0.12","--codec-precision","fp16")
```

Nếu chỉ cần thử nhanh, thay `"--qps","0","21","42","63"` bằng `"--qps","32","--allow-rate-shard"`. Một điểm QP chỉ kiểm tra luồng xử lý. Tính BD-rate cần đủ đường cong và miền chất lượng giao nhau.

### Detection

```powershell
python 01_code/test_video.py det --mode codec --data-dir data/sfu --dataset-manifest manifest.json @evalArgs --yolov5-weights $det --force-pretrained-frontend --save-reconstructions --reconstruction-dir outputs/decoded --output-dir outputs/det --bitstream-dir outputs/bits
```

Ảnh giải mã nằm trong `outputs/decoded/TAC-VC/qp_XX/<tên chuỗi>/`. BPP tính từ kích thước tệp nén thực tế, gồm cả I-frame và thông tin đầu luồng.

### Instance Segmentation

Chuẩn bị dữ liệu kiểm thử từ nhãn gốc rồi chọn chế độ chấm theo nhãn người. Hãy kiểm tra số ảnh thiếu nhãn trong phần thống kê trước khi dùng kết quả.

```powershell
python -c "from multitask_exp.kitti_mots import prepare_dataset; print(prepare_dataset('data/kitti/images','data/kitti/instances','data/kitti_eval')[2])"
python 01_code/test_video.py seg --data-dir data/kitti_eval --dataset-manifest data/kitti_eval/manifest.json @evalArgs --seg-weights $seg --ground-truth kitti-mots --gt-masks-dir data/kitti_eval/masks --output-dir outputs/seg --bitstream-dir outputs/seg-bits
```

### ByteTrack và TrackEval

Để xuất ảnh giải mã KITTI cho nhánh theo dõi, chạy lệnh Detection ở trên với `--data-dir data/kitti_eval`, `--output-dir outputs/kitti_boxes` và `--bitstream-dir outputs/kitti_bits`. Thư mục dữ liệu đã chuẩn bị có sẵn hộp bao nhãn. Mỗi lần gọi tracker xử lý một chuỗi ở một QP. Ví dụ dưới đây dùng QP 21, điểm thứ hai trong bốn QP đã khai báo.

```powershell
$frames = @(Get-ChildItem outputs/decoded/TAC-VC/qp_21/KITTI_0016/*.png | Sort-Object Name)
if (!$frames.Count) { throw "No decoded frames" }
$gt = @($frames | ForEach-Object { (Get-Item "data/kitti_eval/masks/0016/$($_.Name)").FullName })
$job = @{ detector_weights=$det; sequence="KITTI_0016"; codec="TAC-VC"; rate_index=1; frames=@($frames.FullName); width=1224; height=370; fps=10; device="cpu" }
$job | ConvertTo-Json -Depth 4 | Set-Content outputs/job.json -Encoding utf8
ConvertTo-Json -InputObject $gt | Set-Content outputs/gt.json -Encoding utf8
python 01_code/test_video.py track --job outputs/job.json --out outputs/track_0016_21
python 01_code/test_video.py score-track --inference outputs/track_0016_21 --gt-list outputs/gt.json --out outputs/metrics_0016_21.json
```

Khi đổi chuỗi, cập nhật kích thước, FPS và đường dẫn theo PNG thực tế. ByteTrack chạy độc lập theo lớp. TrackEval đối chiếu hộp dự đoán với hình chữ nhật bao từng mặt nạ chuẩn. HOTA, IDF1, AssA và DetA trong JSON nằm trên thang 0–1.

Để tính lại BD-rate theo dõi của Chương 4 từ bảng số liệu riêng, chạy `python 01_code/compare_bd_rate.py tracking --csv data/rd.csv --out outputs/tracking_bd.json`. [Bộ đọc CSV](01_code/tracking_bytetrack/thesis_bd_rate.py) yêu cầu 9 chuỗi × 7 codec × 6 điểm, gồm các cột `role`, `sequence`, `method`, `QP_or_rate_point`, `rate_used`, `BPP_used`, `HOTA_percent` và `IDF1_percent`. Mốc so sánh là VTM17.0.

## Các đối chứng tùy chọn

- `python 01_code/test_video.py traditional --help` hướng dẫn cấu hình binary và tệp tham số JM, HM, VTM.
- `python 01_code/test_video.py svc --help` dùng checkpoint SVC Base cùng các trọng số SDCNet và PWCNet. SVC Base báo BPP ước lượng.
- `python -m pip install --no-build-isolation ./VNVC/src/cpp` biên dịch entropy VNVC. Chạy VNVC và DCVC-RT trong các tiến trình riêng vì cả hai đăng ký kiểu C++ cùng tên. [Giao thức đo tốc độ native](01_code/tracking_bytetrack/full_native.py) yêu cầu T4 hoặc P100 và trọng số từng codec.

