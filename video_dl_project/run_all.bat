@echo off
pip install -r requirements.txt
python src/download_videos.py
python src/inspect_videos.py
python src/extract_frames.py
python src/prepare_sequences.py
python src/train.py --epochs 5 --batch_size 2
python src/evaluate.py
python src/predict.py
pause
