# UCF-101 운동 동작 분류 · 45프레임 CNN

MediaPipe로 추출한 3D 관절 좌표를 45프레임씩 묶어 시간축 1D CNN으로 스쿼트, 팔벌려뛰기, 턱걸이, 팔굽혀펴기를 분류합니다.

## 1. 실행 환경 준비

Windows에서 Conda를 사용할 수 있는 PowerShell을 열고, `requirements.txt`가 있는 **`Pose_final` 폴더**에서 아래 명령을 순서대로 실행합니다.

```powershell
conda create -n pose45 python=3.13.18 pip -y
conda activate pose45
python -m pip install -r requirements.txt
```

학습을 확인한 환경은 **Python 3.13.18**, PyTorch `2.15.0+cu132`입니다. PyTorch에서 CUDA를 사용할 수 없으면 CPU로 학습합니다.

## 2. UCF-101 데이터 준비

[UCF-101 공식 페이지](https://www.crcv.ucf.edu/data/UCF101.php)에서 다음 두 파일을 받습니다.

- [원본 영상 UCF101.rar](https://www.crcv.ucf.edu/data/UCF101/UCF101.rar)에서 아래 네 폴더의 영상 437개를 `data/UCF-101/` 아래에 풉니다. 원본 파일명을 유지합니다.
- [동작 인식용 학습·테스트 분할 ZIP](https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip)은 **압축을 풀지 않고** `Pose_final`에 둡니다.

```text
Pose_final/
├── UCF101TrainTestSplits-RecognitionTask.zip
└── data/
    └── UCF-101/
        ├── BodyWeightSquats/*.avi
        ├── JumpingJack/*.avi
        ├── PullUps/*.avi
        └── PushUps/*.avi
```

## 3. 전처리와 학습

첫 실행 시 MediaPipe 모델을 자동으로 내려받으므로 인터넷 연결이 필요합니다. 각 명령이 완료되면 다음 명령을 실행합니다.

```powershell
# 1. 영상에서 3D 관절 좌표 추출
python scripts/p1_extract_ucf101.py --workers 4

# 2. 관절 좌표 스무딩 및 발 높이 보정
python scripts/p2_smooth_motion.py --input-dir data/raw_keypoints/ucf101 --output-dir data/processed_smoothed/ucf101

# 3. 공식 분할 1을 기준으로 학습·검증·테스트 세트 생성
python scripts/p3_create_dataset.py --fold 1

# 4. 같은 영상 분할로 45프레임 데이터를 생성하고 CNN 학습 및 평가
python scripts/p4_train_temporal_cnn_var1_45_frames.py --frames 45
```

`p3`가 만드는 30프레임 데이터의 `metadata.json`과 `clips.json`은 마지막 단계에서 영상 분할을 확인하는 데 필요합니다. 30프레임 모델을 따로 학습할 필요는 없습니다.

## 4. 결과 확인

50에포크 중 45프레임 구간별 검증 정확도가 가장 높은 모델을 저장한 뒤 테스트 영상으로 평가합니다.

- **최종 체크포인트** — `results/cnn_45_window_3conv_small_head/best.pth`
- **평가 결과** — `results/cnn_45_window_3conv_small_head/evaluation.json`

`evaluation.json`에서 `metadata.seq_length`가 `45`인지 확인합니다. 학습 시드는 `42`로 고정되어 있지만 실행 환경에 따라 정확도는 달라질 수 있습니다.
