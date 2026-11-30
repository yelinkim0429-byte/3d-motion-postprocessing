import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


def smooth_motion(seq, window=5):
    """주변 프레임의 평균으로 관절 위치의 떨림을 완화."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window는 1 이상의 홀수여야 합니다.")

    pad = window // 2

    padded = np.pad(
        seq,
        ((pad, pad), (0, 0), (0, 0)),
        mode="edge"
    )

    smoothed = np.empty_like(seq, dtype=float)

    for t in range(len(seq)):
        smoothed[t] = padded[t:t + window].mean(axis=0)

    return smoothed


def main():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))
    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        print("입력 .npz 파일이 없습니다:", RAW_KEYPOINTS_DIR)
        return

    for path in paths:
        base = os.path.splitext(os.path.basename(path))[0]

        # 1. 원본 데이터 불러오기
        raw_seq = load_raw_keypoints(path)

        # 2. 교수님이 제공한 높이 보정만 적용
        basic_seq = create_height_corrected_target(raw_seq)

        # 3. 원본에 스무딩을 적용한 후 높이 보정
        smoothed_seq = smooth_motion(raw_seq, window=5)
        smooth_target_seq = create_height_corrected_target(
            smoothed_seq
        )

        # 4. 추가 결과를 별도 파일로 저장
        # 기존 _raw.npy, _target.npy, CSV는 덮어쓰지 않음
        smooth_out_path = os.path.join(
            OUT_DIR, f"{base}_smooth_target.npy"
        )
        np.save(smooth_out_path, smooth_target_seq)

        print("스무딩 결과 저장:", smooth_out_path)

    # 5. 마지막으로 처리한 영상의 두 결과 비교
    print("하늘색: 높이 보정만 적용")
    print("연보라색: 스무딩 + 높이 보정")

    vis = PoseViser(fps=30)
    vis.play_two_sequences(
        basic_seq,
        smooth_target_seq,
        offset=1.5
    )


if __name__ == "__main__":
    main()