# UCF101 네 동작 분류

`BodyWeightSquats`, `JumpingJack`, `PullUps`, `PushUps`의 MediaPipe 3D 관절 33개를 추출하고 시간축 1D CNN으로 동작을 분류합니다. 아래 명령은 PyCharm 프로젝트 인터프리터를 활성화한 후 `Pose_final`에서 실행합니다.

```powershell
python -m pip install -r requirements.txt
python scripts/p1_extract_ucf101.py --workers 4
python scripts/p2_smooth_motion.py --input-dir data/raw_keypoints/ucf101 --output-dir data/processed_smoothed/ucf101
python scripts/p3_create_dataset.py --fold 1
python scripts/p4_train_temporal_cnn.py
```

원본은 `data/UCF-101/<클래스>/*.avi`, 공식 목록은 프로젝트 내 `UCF101TrainTestSplits-RecognitionTask.zip`입니다. 폴드 1·2·3 중 하나를 선택할 수 있습니다. 각 폴드의 공식 test를 고정하고, 공식 train에서 클래스마다 그룹 약 20%를 고정 시드로 뽑아 validation으로 사용합니다. 같은 클래스의 같은 원본 그룹은 한 분할에만 들어갑니다.

p1은 원본과 같거나 더 최신인 키포인트 NPZ를 재사용합니다. p2는 연속 검출 구간에서 50 ms 가우시안 필터를 적용하고 발 높이를 보정한 NPZ·NPY·Unity CSV를 만듭니다. p3는 구간별로 25 FPS에 맞춰 30프레임씩 15프레임 간격으로 자릅니다. 누락된 프레임을 가로질러 창을 만들지 않습니다. `data/dataset/clips.json`에는 영상마다 분할, 사용한 창 수, 제외 사유가 기록됩니다. p4는 검증 창 정확도가 가장 높은 체크포인트를 저장한 뒤, 독립 테스트 영상마다 창 확률을 평균 내어 평가합니다.

높이 보정만 수행하려면 `python scripts/p2_smooth_motion.py --height-only`를 실행합니다. 원본 좌표는 `*_raw.npy`로, 발 높이를 보정한 결과는 `*_target.npy`, `*_target.npz`, `*_target.csv`로 `data/processed`에 저장합니다. 기본 스무딩 모드는 `data/processed_smoothed`에 저장합니다. 두 모드 모두 `--vis`로 마지막 결과를 재생할 수 있습니다.

기본 CNN은 시간축 합성곱 세 층에 배치 정규화를 적용하고, 30프레임을 세 구간으로 평균 풀링한 후 은닉층 256·128개의 유닛과 드롭아웃으로 분류합니다. 학습 손실은 Softmax 이전의 로짓으로 계산합니다. CNN의 출력은 네 클래스의 Softmax 확률이며, 영상 예측은 구간별 확률을 평균 냅니다. CUDA가 있으면 GPU에서 배치 16으로 30에포크를 학습합니다. 체크포인트는 `checkpoints/best_temporal_cnn_expanded_3conv.pth`에 저장합니다. MLP 비교 모델은 `python scripts/p4_train_mlp.py`로 학습하며 예측 시 `--checkpoint checkpoints/best_mlp.pth`로 선택할 수 있습니다. p5의 기본 모델은 3층 CNN입니다.

## 추가 YouTube 영상

`p0_download_youtube_clips.py`를 실행하고 URL·시작·종료 시간을 입력합니다. FFmpeg와 ffprobe는 PATH 또는 현재 인터프리터의 `Library/bin`에 둡니다. 출력된 MP4를 아래처럼 처리합니다. 전체 영상 URL이나 `source,label` CSV는 기존 p1의 `--url`, `--video-list`로도 입력할 수 있습니다.

```powershell
python scripts/p0_download_youtube_clips.py
python scripts/p1_create_raw_keypoints.py --video "data/raw_videos/다운로드한파일.mp4" --label PushUps
python scripts/p2_smooth_motion.py --input-dir data/raw_keypoints/PushUps --output-dir data/processed_smoothed/PushUps
python scripts/p3_create_dataset.py --fold 1 --include-extra
python scripts/p4_train_temporal_cnn.py
```

추가 학습에는 위 네 클래스 이름을 그대로 사용하고 공식 validation/test 원본과 겹치지 않는 영상을 고릅니다. 기본 p3 실행은 UCF101만 사용합니다. 새 영상 예측만 할 때는 p1에 `--split test`를 사용하고 저장된 원시 NPZ를 p5에 지정합니다. p5는 체크포인트의 전처리 조건을 적용하며 p2에서 이미 스무딩한 NPZ도 받습니다.

```powershell
python scripts/p5_predict.py --input "data/test_keypoints/PushUps/영상이름.npz" --no-vis
python scripts/test_view_keypoints.py
```

뷰어는 콘솔에서 선택한 원시·후처리 NPZ를 브라우저에서 재생하고, 검출이 빠진 프레임에 `No detection`을 표시합니다.
