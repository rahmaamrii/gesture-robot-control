# Models (not included)

Put these files here before running:

| File | What it is |
|---|---|
| `hand_landmarker.task` | MediaPipe Hand Landmarker model (download from Google's MediaPipe model page) |
| `gesture_physics_vrgd.pt` | PI-ST-GNN checkpoint trained on VR-GD (46 classes) |
| `jetson_model.py` | Inference-only model definition (`load_checkpoint`) matching the checkpoint |
| `test_sequences_vrgd.pt` | Optional: VR-GD test tensors, used by the offline comparison tools |
