# Pose_final 3D 키포인트 뷰어

[`scripts/test_view_keypoints.py`](scripts/test_view_keypoints.py)는 저장된 MediaPipe Pose 키포인트(`.npz`)를
브라우저에서 3D 관절과 뼈대로 재생합니다.

## 설치 및 실행

PyCharm에서 이 스크립트에 지정한 인터프리터와 같은 Python 환경을
터미널에서 활성화합니다. 확인한 환경은 Python 3.13입니다.
저장소 루트에서 다음 명령을 실행합니다.

```powershell
cd Pose_final
python -m pip install -r requirements.txt
python scripts/test_view_keypoints.py
```

PyCharm에서는 `scripts/test_view_keypoints.py`를 Python 스크립트로 실행하고
Run 콘솔에서 파일 번호를 입력할 수도 있습니다.

## 입력 파일

뷰어는 다음 폴더와 그 하위 폴더에서 `.npz` 파일을 찾습니다.

- `data/raw_keypoints/`
- `data/test_keypoints/`
- `data/processed/`
- `data/processed_smoothed/`

NPZ의 필수 항목인 `data`는 비어 있지 않은 6열 배열입니다. 열 순서는
`frame_id`, `landmark_id`, `x`, `y`, `z`, `visibility`입니다. 검출된 프레임마다
랜드마크 ID 0~32가 각각 한 번씩 있어야 합니다. 선택 항목인 `fps`가 없으면
30 FPS를 사용하고, `total_frames`가 없으면 마지막 프레임 ID에 1을 더해
전체 프레임 수를 계산합니다.

## 브라우저 조작

1. 콘솔 목록에서 재생할 파일 번호를 입력합니다. 0을 입력하면 종료합니다.
2. 브라우저가 자동으로 열리지 않으면 콘솔의 Viewer 주소를 직접 엽니다.
3. Play로 반복 재생을 켜거나 끕니다. 일시 정지하면 Source frame 슬라이더로
   프레임을 이동할 수 있습니다. 키포인트가 없는 프레임은 No detection으로
   표시됩니다.
4. 터미널에서 Ctrl+C를 누르거나 PyCharm의 Stop 버튼으로 서버를 종료합니다.
