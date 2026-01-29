import os
import glob
import multiprocessing as mp
from typing import List, Tuple, Dict
import numpy as np

# 5 decimals
PRECISION = 5

ANCHORS = {
    1: np.array([0.0, 0.0, 0.0]),
    0: np.array([0.0, -0.15, 0.0]),
    2: np.array([-0.1, 0.0, 0.0]),
    5: np.array([0.1, 0.0, 0.0])
}

ALL_SEGMENTS = [
    (2, 3), (3, 4), (5, 6), (6, 7),
    (8, 9), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (18, 19), (20, 21), (22, 23), (24, 25)
]

BONE_CHAINS = [
    [(2, 3), (3, 4)],
    [(5, 6), (6, 7)],
    [(8, 9), (9, 10)],
    [(11, 12)],
    [(13, 14)],
    [(15, 16)],
    [(17, 18), (18, 19)],
    [(20, 21)],
    [(22, 23)],
    [(24, 25)],
]


def read_skeleton_file(filepath: str) -> List[np.ndarray]:
    skeletons = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            values = np.fromstring(line, sep=' ', dtype=np.float64)
            count = len(values)
            
            if count % 150 == 0:
                skeletons.append(values.reshape(-1, 150))
            elif count % 151 == 0:
                skeletons.append(values.reshape(-1, 151))
    return skeletons


def save_skeleton_file(skeletons: List[np.ndarray], filepath: str) -> None:
    with open(filepath, 'w') as f:
        for skel in skeletons:
            line = ' '.join(f"{v:.{PRECISION}f}" for v in skel.ravel())
            f.write(line + '\n')


def compute_global_stats(all_file_data: List[Tuple[str, List[np.ndarray]]]) -> Tuple[np.ndarray, float, Dict]:
    neck_positions = []
    head_y_values = []
    segment_lengths = {seg: [] for seg in ALL_SEGMENTS}
    
    for _, skeletons in all_file_data:
        for skel in skeletons:
            for frame in skel:
                arr = frame[:-1] if len(frame) == 151 else frame
                joints = arr.reshape(-1, 3)
                n = len(joints)
                
                if n > 1:
                    neck_positions.append(joints[1].copy())
                head_y_values.append(frame[1])
                
                for (a, b) in ALL_SEGMENTS:
                    if a < n and b < n:
                        p1, p2 = joints[a], joints[b]
                        if np.dot(p1, p1) > 1e-18 and np.dot(p2, p2) > 1e-18:
                            length = np.linalg.norm(p2 - p1)
                            if length > 1e-12:
                                segment_lengths[(a, b)].append(length)
    
    global_neck = np.round(np.mean(neck_positions, axis=0), PRECISION)
    global_head_y = round(float(np.mean(head_y_values)), PRECISION)
    
    # Round target lengths
    target_lengths = {}
    for seg, lengths in segment_lengths.items():
        if lengths:
            target_lengths[seg] = round(float(np.mean(lengths)), PRECISION)
    
    return global_neck, global_head_y, target_lengths


def set_bone_exact(joints: np.ndarray, start: int, end: int, target_len: float) -> np.ndarray:
    n = len(joints)
    if start >= n or end >= n:
        return np.zeros(3)
    
    p1, p2 = joints[start], joints[end]
    
    if np.dot(p1, p1) < 1e-20 or np.dot(p2, p2) < 1e-20:
        return np.zeros(3)
    
    vec = p2 - p1
    cur_len = np.linalg.norm(vec)
    
    if cur_len < 1e-12:
        return np.zeros(3)
    
    unit = vec / cur_len
    new_p2 = p1 + unit * target_len
    new_p2 = np.round(new_p2, PRECISION)
    
    displacement = new_p2 - joints[end]
    joints[end] = new_p2
    
    return displacement


def process_frame(frame: np.ndarray, global_neck: np.ndarray,
                  global_head_y: float, target_lengths: Dict) -> np.ndarray:
    has_extra = len(frame) == 151
    arr = frame[:-1].copy() if has_extra else frame.copy()
    joints = arr.reshape(-1, 3).astype(np.float64)
    n = len(joints)
    
    # Align
    offset = global_neck - joints[1]
    joints += offset
    
    # Head/neck
    joints[0, 0] = joints[1, 0]
    joints[0, 2] = joints[1, 2]
    joints[0, 1] = global_head_y
    
    # Sync
    if n > 8:
        joints[8] = joints[7].copy()
    if n > 29:
        joints[29] = joints[4].copy()
    if n > 9:
        joints[9] = joints[8] + (joints[9] - joints[8]) * 0.9
    if n > 10:
        joints[10] = joints[9] + (joints[10] - joints[9]) * 0.9
    if n > 30:
        joints[30] = joints[29] + (joints[30] - joints[29]) * 0.9
    if n > 31:
        joints[31] = joints[30] + (joints[31] - joints[30]) * 0.9
    
    # Anchors
    for idx, pos in ANCHORS.items():
        if idx < n:
            joints[idx] = np.round(pos.copy(), PRECISION)
    
    # Round before bone adjustment
    joints = np.round(joints, PRECISION)
    
    # Bone lengths
    for chain in BONE_CHAINS:
        for i, (start, end) in enumerate(chain):
            if (start, end) not in target_lengths:
                continue
            
            displacement = set_bone_exact(joints, start, end, target_lengths[(start, end)])
            
            for j in range(i + 1, len(chain)):
                future_end = chain[j][1]
                if future_end < n:
                    joints[future_end] = np.round(joints[future_end] + displacement, PRECISION)
    
    joints = np.round(joints, PRECISION)
    
    result = joints.ravel()
    if has_extra:
        result = np.append(result, frame[-1])
    
    return result


def process_file(args) -> Tuple[str, int]:
    filename, skeletons, global_neck, global_head_y, target_lengths, output_folder = args
    
    processed = []
    for skel in skeletons:
        frames = np.array([
            process_frame(frame, global_neck, global_head_y, target_lengths)
            for frame in skel
        ])
        processed.append(frames)
    
    save_skeleton_file(processed, os.path.join(output_folder, filename))
    return filename, len(processed)


def main():
    input_folder = "input_skeletons"   # Input folder path
    output_folder = "output_skeletons"   # Output folder path
    file_extension = ".skels"   # File extension to look for
    num_workers = None   # Number of parallel workers (None for auto)
    
    os.makedirs(output_folder, exist_ok=True)
    
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    pattern = os.path.join(input_folder, f"*{file_extension}")
    input_files = sorted(glob.glob(pattern))
    
    if not input_files:
        print(f"No {file_extension} files found")
        return
    
    print(f"Files: {len(input_files)}, Workers: {num_workers}\n")
    
    all_file_data = []
    total_frames = 0
    
    for filepath in input_files:
        skeletons = read_skeleton_file(filepath)
        if skeletons:
            filename = os.path.basename(filepath)
            frames = sum(len(s) for s in skeletons)
            total_frames += frames
            all_file_data.append((filename, skeletons))
            print(f"{filename}: {frames} frames")
    
    print(f"Total: {total_frames} frames")
    
    global_neck, global_head_y, target_lengths = compute_global_stats(all_file_data)

    print(f"Target bone lengths (rounded to {PRECISION} decimals):")
    for seg in ALL_SEGMENTS:
        if seg in target_lengths:
            print(f"  {seg}: {target_lengths[seg]}")
    
    
    args = [(fn, sk, global_neck, global_head_y, target_lengths, output_folder)
            for fn, sk in all_file_data]
    
    if num_workers > 1:
        with mp.Pool(num_workers) as pool:
            results = pool.map(process_file, args)
    else:
        results = [process_file(a) for a in args]
    
    for fn, cnt in results:
        print(f"{fn}: {cnt} skeletons")
    


if __name__ == "__main__":
    main()
