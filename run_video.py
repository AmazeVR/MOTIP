# Single-video inference using official MOTIP v2 code.
# Outputs MOT-format txt + diagnostic logs comparable to ArtistTracking V2.

import os
import sys
import time
import argparse
import torch
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import v2

from utils.misc import yaml_to_dict
from utils.nested_tensor import nested_tensor_from_tensor_list
from models.motip import build as build_motip
from models.misc import load_checkpoint
from models.runtime_tracker import RuntimeTracker


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p.add_argument("--config", default="configs/r50_deformable_detr_motip_dancetrack.yaml",
                   help="Config yaml")
    p.add_argument("--num-ids", type=int, default=50, help="NUM_ID_VOCABULARY")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--det-thresh", type=float, default=0.3)
    p.add_argument("--newborn-thresh", type=float, default=0.6)
    p.add_argument("--id-thresh", type=float, default=0.2)
    p.add_argument("--assignment", default="object-max",
                   choices=["hungarian", "object-max", "id-max"])
    p.add_argument("--miss-tolerance", type=int, default=30)
    p.add_argument("--max-longer", type=int, default=1440)
    p.add_argument("--max-shorter", type=int, default=800)
    p.add_argument("--fixed-ids", type=int, default=0,
                   help="Lock IDs after this many are initialized (0=disabled)")
    p.add_argument("--iou-weight", type=float, default=0.3,
                   help="IoU motion penalty weight for force-assignment cost matrix (0=disabled)")
    p.add_argument("--reid-model-path", type=str, default="",
                   help="Path to ReID model weights (empty=disable)")
    p.add_argument("--reid-weight", type=float, default=0.5,
                   help="ReID appearance cost weight for force-assignment (0=disabled)")
    return p.parse_args()


def build_transform(max_shorter, max_longer):
    return v2.Compose([
        v2.Resize(size=max_shorter, max_size=max_longer),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    # Load config
    config = yaml_to_dict(args.config)
    # Keep NUM_ID_VOCABULARY at model's trained value (50) - checkpoint expects it
    # The tracker will naturally use only as many IDs as detected
    config["DEVICE"] = "cuda"

    # Build model
    model, _ = build_motip(config=config)
    load_checkpoint(model, path=args.checkpoint)
    model.eval().cuda()

    # Open video to get dimensions
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video {args.video}")
        sys.exit(1)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {args.video}")
    print(f"Resolution: {frame_width}x{frame_height}, FPS: {fps}, Frames: {total_frames}")
    print(f"Config: det={args.det_thresh}, newborn={args.newborn_thresh}, "
          f"id={args.id_thresh}, assignment={args.assignment}, "
          f"miss_tolerance={args.miss_tolerance}, num_ids={args.num_ids}, "
          f"fixed_ids={args.fixed_ids}, iou_weight={args.iou_weight}, "
          f"reid_weight={args.reid_weight}, reid_model={'yes' if args.reid_model_path else 'no'}")

    # Build transform
    transform = build_transform(args.max_shorter, args.max_longer)

    # Build ReID extractor (optional)
    reid_extractor = None
    if args.reid_weight > 0:
        from models.reid_extractor import ReIDExtractor
        reid_extractor = ReIDExtractor(model_path=args.reid_model_path, device="cuda")
        print(f"ReID extractor loaded (weights: {args.reid_model_path or 'ImageNet pretrained'})")

    # Build RuntimeTracker (official code)
    tracker = RuntimeTracker(
        model=model,
        sequence_hw=(frame_height, frame_width),
        use_sigmoid=config.get("USE_FOCAL_LOSS", False),
        assignment_protocol=args.assignment,
        miss_tolerance=args.miss_tolerance,
        det_thresh=args.det_thresh,
        newborn_thresh=args.newborn_thresh,
        id_thresh=args.id_thresh,
        area_thresh=0,
        only_detr=False,
        dtype=torch.float32,
        fixed_ids=args.fixed_ids,
        iou_weight=args.iou_weight,
        reid_extractor=reid_extractor,
        reid_weight=args.reid_weight,
    )

    # MOT results
    mot_results = []
    diag_log = open(os.path.join(args.output, "diagnostic.log"), "w")

    begin_time = time.time()
    with torch.no_grad():
        for frame_idx in tqdm(range(total_frames), desc="Inference"):
            ret, frame = cap.read()
            if not ret:
                print(f"WARNING: Failed to read frame {frame_idx}")
                break

            # Convert BGR -> RGB -> PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            # Transform
            image_tensor = transform(pil_image)
            nested = nested_tensor_from_tensor_list([image_tensor])
            nested.tensors = nested.tensors.cuda()
            nested.mask = nested.mask.cuda()

            # Track (pass original BGR frame for ReID feature extraction)
            tracker.update(image=nested, original_frame=frame)
            results = tracker.get_track_results()

            # Extract results
            n_det = len(results.get("score", []))
            if n_det > 0:
                ids = sorted(results["id"].tolist())
                scores = results["score"].tolist()
                bboxes = results["bbox"]  # (N, 4) in xywh format

                for obj_id, score, bbox in zip(
                    results["id"].tolist(),
                    scores,
                    bboxes,
                ):
                    mot_results.append(
                        f"{frame_idx+1},{obj_id},"
                        f"{bbox[0].item():.2f},{bbox[1].item():.2f},"
                        f"{bbox[2].item():.2f},{bbox[3].item():.2f},"
                        f"{score:.4f},-1,-1,-1\n"
                    )
            else:
                ids = []

            # Diagnostic log (same format as V2 ArtistTracking)
            diag_line = (f"[F{frame_idx+1}] det={n_det} matched={n_det} "
                         f"filtered=0 final={ids}")
            diag_log.write(diag_line + "\n")
            if frame_idx % 500 == 0:
                diag_log.flush()

    cap.release()
    elapsed = time.time() - begin_time
    print(f"\nDone: {frame_idx+1} frames in {elapsed:.1f}s ({(frame_idx+1)/elapsed:.1f} FPS)")

    # Write MOT results
    mot_path = os.path.join(args.output, "mot_results.txt")
    with open(mot_path, "w") as f:
        f.writelines(mot_results)
    print(f"MOT results saved to {mot_path}")

    diag_log.close()
    print(f"Diagnostic log saved to {os.path.join(args.output, 'diagnostic.log')}")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    main()
