import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
import cv2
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


def repair_right_arm(seq, frame_ids, fps,
                     start_sec=8.5, end_sec=9.0):
    repaired = seq.copy()
    times = frame_ids / fps

    # 오류 구간에 해당하는 모션 인덱스
    bad = np.flatnonzero(
        (times >= start_sec) & (times <= end_sec)
    )

    if len(bad) == 0:
        raise ValueError("지정한 시간 구간에 데이터가 없습니다.")

    # 오류 구간 바로 앞뒤를 정상 자세로 가정
    left = bad[0] - 1
    right = bad[-1] + 1

    if left < 0 or right >= len(seq):
        raise ValueError("보간에 필요한 앞뒤 프레임이 없습니다.")

    # 오른쪽 팔꿈치, 손목, 새끼손가락, 검지, 엄지
    joints = [14, 16, 18, 20, 22]
    shoulder = 12

    # 몸의 이동을 따라가도록 어깨 기준 상대 위치를 보간
    before = seq[left, joints] - seq[left, shoulder]
    after = seq[right, joints] - seq[right, shoulder]

    for t in bad:
        alpha = (
            (times[t] - times[left])
            / (times[right] - times[left])
        )

        relative = (1 - alpha) * before + alpha * after
        repaired[t, joints] = seq[t, shoulder] + relative

    print(
        f"오른팔 보간: {start_sec}~{end_sec}초, "
        f"{len(bad)}개 프레임"
    )

    return repaired


def hold_right_arm(
    seq, frame_ids, fps,
    reference_sec=8.00,
    start_sec=8.5,
    end_sec=9.0,
    strength=1.0,
    fade_sec=0.1
):
    result = seq.copy()
    times = frame_ids / fps

    # 지정 시간에 가장 가까운 프레임
    ref = int(np.argmin(np.abs(times - reference_sec)))

    shoulder = 11
    joints = [13, 15, 17, 19, 21]

    # 기준 프레임에서 어깨에 대한 팔의 상대 위치
    reference_arm = seq[ref, joints] - seq[ref, shoulder]

    for t, seconds in enumerate(times):
        if seconds < start_sec or seconds > end_sec:
            continue

        # 구간 시작과 끝에서 보정량을 서서히 변경
        weight = 1.0

        if fade_sec > 0:
            weight = min(
                1.0,
                (seconds - start_sec) / fade_sec,
                (end_sec - seconds) / fade_sec
            )

        weight = np.clip(weight * strength, 0.0, 1.0)

        target_arm = seq[t, shoulder] + reference_arm

        result[t, joints] = (
            (1 - weight) * seq[t, joints]
            + weight * target_arm
        )

    print(
        "기준 자세:",
        f"{times[ref]:.3f}초 / 원본 프레임 {frame_ids[ref]}"
    )

    return result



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

        # 저장된 원본 영상에서 FPS 확인
        video_path = os.path.join(
            ROOT, "data", "raw_videos", f"{base}.mp4"
        )

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if fps <= 0:
            raise RuntimeError(f"영상 FPS를 확인할 수 없습니다: {video_path}")

        # 각 모션 데이터가 원본 영상의 몇 번째 프레임인지 확인
        rows = np.load(path, allow_pickle=True)["data"]
        frame_ids = np.unique(rows[:, 0].astype(int))

        # 영상 7초에 가장 가까운 모션 데이터 위치
        index_7sec = int(np.argmin(np.abs(frame_ids / fps - 7.0)))

        print("원본 영상 FPS:", fps)
        print("7초 부근의 모션 인덱스:", index_7sec)
        print("해당 원본 프레임 번호:", frame_ids[index_7sec])
        print("해당 영상 시간:", frame_ids[index_7sec] / fps)

        # 2. 교수님이 제공한 높이 보정만 적용
        basic_seq = create_height_corrected_target(raw_seq)

        # 오른팔 오류 구간 보간
        repaired_seq = hold_right_arm(
            raw_seq,
            frame_ids,
            fps,
            reference_sec=8.25,
            start_sec=8.1,
            end_sec=8.7,
            strength=1.0,
            fade_sec=0.1
        )

        # 보간 후 스무딩과 높이 보정
        arm_smoothed_seq = smooth_motion(repaired_seq, window=5)
        arm_target_seq = create_height_corrected_target(
            arm_smoothed_seq
        )

        # Unity용 복사본 생성
        unity_seq = arm_target_seq.copy()

        # 좌우반전
        unity_seq[:, :, 0] *= -1

        # 반전된 모션을 CSV로 저장
        export_unity_csv(
            unity_seq,
            os.path.join(
                OUT_DIR,
                f"{base}_arm_fixed_mirrored.csv"
            )
        )
        # 최종 팔 보정 결과를 Unity용 CSV로 저장
        export_unity_csv(
            arm_target_seq,
            os.path.join(OUT_DIR, f"{base}_arm_fixed_target.csv")
        )


        # 기존 스무딩 결과도 비교용으로 계산
        smoothed_seq = smooth_motion(raw_seq, window=5)
        smooth_target_seq = create_height_corrected_target(
            smoothed_seq
        )

        # 팔 보정 결과는 별도 이름으로 저장
        np.save(
            os.path.join(OUT_DIR, f"{base}_arm_fixed_target.npy"),
            arm_target_seq
        )

        # 4. 추가 결과를 별도 파일로 저장
        # 기존 _raw.npy, _target.npy, CSV는 덮어쓰지 않음
        smooth_out_path = os.path.join(
            OUT_DIR, f"{base}_smooth_target.npy"
        )
        np.save(smooth_out_path, smooth_target_seq)

        print("스무딩 결과 저장:", smooth_out_path)

    
    # 5. 마지막으로 처리한 영상의 두 결과 비교
    # 보정 구간 중앙의 프레임 선택
    # check_sec = 8.5
    # times = frame_ids / fps
    # idx = int(np.argmin(np.abs(times - check_sec)))

    # print("확인 중인 시간:", times[idx])
    # print("원본 프레임 번호:", frame_ids[idx])

    # vis = PoseViser(fps=30)
    # vis.play_two_sequences(
    #     smooth_target_seq[idx:idx + 1],
    #     arm_target_seq[idx:idx + 1],
    #     offset=1.5
    # )
    
    
    # 표시용 복사본만 좌우 반전
        before_view = smooth_target_seq.copy()
        after_view = arm_target_seq.copy()

        after_view[:, :, 0] *= -1

        vis = PoseViser(fps=30)
        vis.play_two_sequences(
            before_view,
            after_view,
            offset=1.5
        )
    



if __name__ == "__main__":
    main()