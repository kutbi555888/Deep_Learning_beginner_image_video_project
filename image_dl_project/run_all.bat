@echo off
pip install -r requirements.txt
python src/download_data.py
python src/prepare_data.py
python src/train.py --epochs 10 --batch_size 16
python src/evaluate.py
python src/predict.py
pause
