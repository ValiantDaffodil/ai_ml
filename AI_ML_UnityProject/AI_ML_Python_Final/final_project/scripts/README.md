# Pose action pipeline

Run commands from this scripts directory using the project's Python interpreter.
The extraction code uses MediaPipe Tasks PoseLandmarker (tested with 1.2.3),
VIDEO mode, and the heavy model. The default model is downloaded from Google on
first extraction to ../models/pose_landmarker_heavy.task. An existing model can
be supplied with --model PATH. Extraction itself runs locally.

```powershell
python p1_create_raw_keypoints.py --video C:/videos/forehand1.mp4 --label forehand
python p1_create_raw_keypoints.py --url "YOUTUBE_URL" --label backhand
python p1_create_raw_keypoints.py --video C:/videos/test.mp4 --label forehand --split test
python p2_create_dataset.py
python p3_train_mlp.py
python p4_predict.py --input ../data/test_keypoints/forehand/test.npz
# Prediction/CSV export without a browser viewer:
python p4_predict.py --input ../data/test_keypoints/forehand/test.npz --no-vis
python -m unittest discover -s . -p test_pose_pipeline.py -v
```

Collect at least two independent videos per class and at least two classes.
The training source is ../data/raw_keypoints/CLASS/*.npz; test clips are separate.
Every class needs valid 30-frame windows in both video-level splits.

Raw data retains the existing six columns: frame, landmark, x, y, z, visibility.
Coordinates are world landmarks with y negated, matching the previous exporter.
New NPZs also contain fps, total_frames, and extractor metadata.
Old numeric six-column NPZs are supported; files without FPS metadata are assumed
to be 30 FPS. Verify that assumption against their original source videos.

Training and prediction share pose_data.py. Windows are 30 frames with stride 15.
Windows never cross missing detections. FPS must match across the dataset and
between training and inference; resample source videos before extraction if needed.
CSV preserves original frame IDs and visibility. Viewer playback inserts blank
frames for missed detections and uses source FPS.

New checkpoints include weights, class labels, and dataset timing metadata.
Prediction also supports old weight-only checkpoints, whose class mapping and FPS
cannot be verified. Regenerate the dataset and retrain after switching extractors;
compatibility of storage shape alone does not establish equivalent model accuracy.

Validation covers synthetic three-class dataset creation, one training epoch,
checkpoint loading, prediction, CSV visibility, detection gaps, invalid landmarks,
mixed FPS, filenames, and failed video opening. These tests do not measure action
classification accuracy on real recordings.

Official API:
https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
