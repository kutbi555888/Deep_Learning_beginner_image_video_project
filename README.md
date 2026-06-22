# Deep Learning Final Projects

Ushbu repository ichida ikkita alohida Deep Learning project mavjud:

1. `image_dl_project` — rasm classification project.
2. `video_dl_project` — video classification project.

Bu projectlar Deep Learning mavzusini amaliy o‘rganish uchun tayyorlangan. Har bir project kichik-kichik bosqichlarga ajratilgan. Shu sababli dataset tayyorlash, preprocessing, model yaratish, train qilish, evaluate qilish va prediction bosqichlarini alohida tushunish oson bo‘ladi.

---

## 1. Repository haqida

Bu repositoryning asosiy maqsadi — rasm va video classification jarayonini amaliy tarzda ko‘rsatish.

Projectlar quyidagi texnologiyalar yordamida bajarilgan:

```text
Python
PyTorch
Torchvision
OpenCV
NumPy
Matplotlib
Scikit-learn
```

Har bir projectda quyidagi umumiy bosqichlar bor:

```text
1. Dataset tayyorlash
2. Class bo‘yicha papka structure qilish
3. Preprocessing qilish
4. Dataset va DataLoader tayyorlash
5. Deep Learning model yaratish
6. Modelni train qilish
7. Modelni evaluate qilish
8. Prediction qilish
9. Natijalarni outputs papkasiga saqlash
```

---

## 2. Asosiy papka structure

Repository structure quyidagicha:

```text
dl_final_project/
│
├── image_dl_project/
│   ├── data/
│   ├── outputs/
│   ├── src/
│   ├── README.md
│   ├── requirements.txt
│   └── run_all.bat
│
├── video_dl_project/
│   ├── data/
│   ├── outputs/
│   ├── src/
│   ├── README.md
│   ├── requirements.txt
│   └── run_all.bat
│
├── .gitignore
└── README.md
```

Bu yerda:

```text
image_dl_project  → rasm classification project
video_dl_project  → video classification project
.gitignore        → GitHubga yuklanmaydigan papkalar ro‘yxati
README.md         → umumiy project haqida ma’lumot
```

---

## 3. GitHubga yuklanmaydigan papkalar

Ushbu projectda `data`, `my_envi`, `env_file` kabi papkalar GitHubga yuklanmaydi.

`.gitignore` ichida quyidagilar yozilgan bo‘lishi kerak:

```gitignore
data/
*/data/

my_envi/
env_file/
*/my_envi/
*/env_file/
```

Bu quyidagi papkalarni GitHubga chiqarmaydi:

```text
image_dl_project/data/
video_dl_project/data/
image_dl_project/env_file/
video_dl_project/my_envi/
```

Sababi:

```text
data papka ichida dataset bo‘ladi, hajmi katta bo‘lishi mumkin
my_envi va env_file virtual environment papkalari hisoblanadi
virtual environment GitHubga yuklanmaydi
```

---

# 4. Image Deep Learning Project

## 4.1. Project haqida

`image_dl_project` rasm classification uchun tayyorlangan.

Bu projectda model rasmga qarab uning qaysi classga tegishli ekanini aniqlaydi.

Classlar:

```text
deer
horse
```

Ya’ni model rasmni ko‘radi va u `deer` yoki `horse` ekanini taxmin qiladi.

---

## 4.2. Image project pipeline

Image projectning umumiy jarayoni quyidagicha:

```text
Raw Images
↓
Prepare Data
↓
Train / Validation / Test Split
↓
CNN Model
↓
Training
↓
Evaluation
↓
Prediction
```

---

## 4.3. Image project fayllari

`image_dl_project/src/` ichida asosiy fayllar mavjud:

```text
download_data.py   → dataset tayyorlash
prepare_data.py    → rasmlarni train, val, testga ajratish
dataset.py         → PyTorch dataset va dataloader
model.py           → CNN model arxitekturasi
train.py           → modelni train qilish
evaluate.py        → modelni test qilish
predict.py         → bitta rasm uchun prediction qilish
utils.py           → umumiy yordamchi funksiyalar
```

---

## 4.4. Image projectni ishga tushirish

Avval `image_dl_project` papkasiga kiriladi:

```bash
cd image_dl_project
```

Kerakli kutubxonalar o‘rnatiladi:

```bash
python -m pip install -r requirements.txt
```

Dataset tayyorlanadi:

```bash
python src/download_data.py
```

Rasmlar train, validation va test qismlariga ajratiladi:

```bash
python src/prepare_data.py
```

Model train qilinadi:

```bash
python src/train.py --epochs 1 --batch_size 16
```

Model evaluate qilinadi:

```bash
python src/evaluate.py
```

Prediction qilinadi:

```bash
python src/predict.py
```

---

## 4.5. Image project uchun to‘liq command tartibi

```bash
cd image_dl_project

python -m pip install -r requirements.txt

python src/download_data.py
python src/prepare_data.py
python src/train.py --epochs 1 --batch_size 16
python src/evaluate.py
python src/predict.py
```

Agar virtual environment ishlatilsa, avval environment aktiv qilinadi:

```bash
source env_file/Scripts/activate
```

---

## 4.6. Image project natijalari

Trainingdan keyin model va natijalar `outputs` papkasiga saqlanishi mumkin:

```text
outputs/models/
outputs/figures/
outputs/predictions/
```

Masalan:

```text
best_cnn_model.pth
class_names.json
prediction.png
confusion_matrix.png
```

---

# 5. Video Deep Learning Project

## 5.1. Project haqida

`video_dl_project` video classification uchun tayyorlangan.

Bu projectda model videodagi harakatni aniqlaydi.

Classlar:

```text
playing_golf
playing_basketball
```

Ya’ni model videodan olingan frame ketma-ketligiga qarab, harakat `playing_golf` yoki `playing_basketball` ekanini taxmin qiladi.

---

## 5.2. Video classification qanday ishlaydi?

Video aslida ko‘plab rasmlardan iborat. Bu rasmlar `frame` deyiladi.

Masalan:

```text
video.mp4
↓
frame_0000.jpg
frame_0001.jpg
frame_0002.jpg
...
```

Keyin shu frame’lardan sequence yaratiladi.

Masalan:

```text
sequence_0001 = frame_0000 - frame_0007
sequence_0002 = frame_0002 - frame_0009
sequence_0003 = frame_0004 - frame_0011
```

Model bitta rasmga emas, bir nechta frame ketma-ketligiga qarab harakatni o‘rganadi.

---

## 5.3. Video project pipeline

Video projectning umumiy jarayoni quyidagicha:

```text
Raw Videos
↓
Inspect Videos
↓
Extract Frames
↓
Build Sequences
↓
Train / Validation / Test Split
↓
Model Training
↓
Evaluation
↓
Prediction
```

---

## 5.4. Video project fayllari

`video_dl_project/src/` ichida asosiy fayllar mavjud:

```text
download_videos.py     → synthetic video yaratish yoki raw video tayyorlash
inspect_videos.py      → videolarni tekshirish
extract_frames.py      → videodan frame ajratish
prepare_sequences.py   → frame’lardan sequence yaratish
dataset.py             → PyTorch dataset va dataloader
model.py               → video classification modeli
train.py               → modelni train qilish
evaluate.py            → modelni test qilish
predict.py             → prediction qilish
utils.py               → umumiy yordamchi funksiyalar
```

---

## 5.5. Video dataset structure

Videolar class bo‘yicha papkalarga joylanadi:

```text
video_dl_project/
└── data/
    └── raw_videos/
        ├── playing_golf/
        │   └── golf_01.mp4
        │
        └── playing_basketball/
            └── basketball_01.mp4
```

Har bir classda bittadan video bo‘lsa ham project ishlashi mumkin. Chunki bitta videodan ko‘p frame va ko‘p sequence olinadi.

Lekin kuchli model uchun har bir classda ko‘proq video bo‘lishi yaxshi.

---

## 5.6. Video projectni ishga tushirish

Avval `video_dl_project` papkasiga kiriladi:

```bash
cd video_dl_project
```

Kerakli kutubxonalar o‘rnatiladi:

```bash
python -m pip install -r requirements.txt
```

Agar raw videolar allaqachon `data/raw_videos` ichida mavjud bo‘lsa, `download_videos.py` ishlatish shart emas.

Videolar tekshiriladi:

```bash
python src/inspect_videos.py
```

Videolardan frame ajratiladi:

```bash
python src/extract_frames.py
```

Frame’lardan sequence yaratiladi:

```bash
python src/prepare_sequences.py
```

Model train qilinadi:

```bash
python src/train.py --epochs 1 --batch_size 4
```

Model evaluate qilinadi:

```bash
python src/evaluate.py
```

Prediction qilinadi:

```bash
python src/predict.py
```

---

## 5.7. Video project uchun to‘liq command tartibi

```bash
cd video_dl_project

python -m pip install -r requirements.txt

python src/inspect_videos.py
python src/extract_frames.py
python src/prepare_sequences.py
python src/train.py --epochs 1 --batch_size 4
python src/evaluate.py
python src/predict.py
```

Agar virtual environment ishlatilsa, avval environment aktiv qilinadi:

```bash
source my_envi/Scripts/activate
```

---

## 5.8. Agar synthetic video yaratish kerak bo‘lsa

Agar `data/raw_videos` ichida video bo‘lmasa, synthetic video yaratish uchun quyidagi command ishlatilishi mumkin:

```bash
python src/download_videos.py
```

Lekin agar `data/raw_videos` ichida o‘z videolaringiz mavjud bo‘lsa, bu commandni ishlatish shart emas.

---

## 5.9. Sequence length va stride

`prepare_sequences.py` ichida odatda quyidagi qiymatlar ishlatiladi:

```python
SEQUENCE_LENGTH = 8
STRIDE = 2
```

`SEQUENCE_LENGTH` — bitta sequence ichida nechta frame bo‘lishini bildiradi.

`STRIDE` — keyingi sequence nechta frame o‘tib boshlanishini bildiradi.

Masalan:

```text
SEQUENCE_LENGTH = 8
STRIDE = 2
```

bo‘lsa:

```text
sequence_0001 = frame_0000 - frame_0007
sequence_0002 = frame_0002 - frame_0009
sequence_0003 = frame_0004 - frame_0011
```

Bu usul bitta videodan ko‘proq sequence olishga yordam beradi.

---

## 5.10. Video project natijalari

Trainingdan keyin model va natijalar `outputs` papkasiga saqlanishi mumkin:

```text
outputs/models/
outputs/figures/
outputs/predictions/
```

Masalan:

```text
best_video_model.pth
class_names.json
confusion_matrix.png
prediction.png
```

---

# 6. Ikkala projectni ishlatish tartibi

Root papkadan boshlab:

```bash
cd /c/dl_final_project
```

Image project:

```bash
cd image_dl_project
python -m pip install -r requirements.txt
python src/download_data.py
python src/prepare_data.py
python src/train.py --epochs 1 --batch_size 16
python src/evaluate.py
python src/predict.py
```

Video projectga qaytish:

```bash
cd ../video_dl_project
python -m pip install -r requirements.txt
python src/inspect_videos.py
python src/extract_frames.py
python src/prepare_sequences.py
python src/train.py --epochs 1 --batch_size 4
python src/evaluate.py
python src/predict.py
```

---

# 7. Muhim eslatmalar

* `data` papkasi GitHubga yuklanmaydi.
* `my_envi` va `env_file` virtual environment papkalari GitHubga yuklanmaydi.
* `outputs` papkasi yuklanishi mumkin, lekin ichida katta model fayllar bo‘lsa, `.gitignore`ga qo‘shish mumkin.
* Har bir projectni ishga tushirishdan oldin kerakli environment aktiv bo‘lishi kerak.
* Agar dataset yoki frame’lar yo‘q bo‘lsa, train qilishdan oldin dataset tayyorlash bosqichlarini bajarish kerak.
* Agar `PermissionError: Access is denied` chiqsa, VS Code, File Explorer yoki rasm/video viewer oynalarini yopish kerak.

---

# 8. Ko‘p uchraydigan xatolar

## 8.1. `No videos found`

Bu xato video topilmaganda chiqadi.

Tekshirish:

```bash
find data/raw_videos -type f
```

To‘g‘ri structure:

```text
data/raw_videos/playing_golf/golf_01.mp4
data/raw_videos/playing_basketball/basketball_01.mp4
```

---

## 8.2. `Building sequences: 0it`

Bu xato frame topilmaganda chiqadi.

Tekshirish:

```bash
find data/extracted_frames -type f | head
```

Agar frame chiqmasa, avval:

```bash
python src/extract_frames.py
```

ishlatiladi.

---

## 8.3. `train: 0 val: 0 test: 1`

Bu har bir classdan juda kam sequence chiqqanini bildiradi.

Yechim:

```python
SEQUENCE_LENGTH = 8
STRIDE = 2
```

kabi sliding window usulidan foydalanish kerak.

---

## 8.4. `PermissionError: Access is denied`

Bu Windows papkani o‘chirishga ruxsat bermaganda chiqadi.

Git Bash’da papkalarni qo‘lda o‘chirish:

```bash
rm -rf data/extracted_frames data/sequences data/train data/val data/test
```

Agar o‘chmasa:

```bash
cmd.exe /c "rmdir /s /q data\extracted_frames"
cmd.exe /c "rmdir /s /q data\sequences"
cmd.exe /c "rmdir /s /q data\train"
cmd.exe /c "rmdir /s /q data\val"
cmd.exe /c "rmdir /s /q data\test"
```

---

# 9. Xulosa

Ushbu repository ikkita amaliy Deep Learning projectdan iborat:

```text
image_dl_project  → deer va horse rasm classification
video_dl_project  → playing_golf va playing_basketball video classification
```

Image project orqali rasm classification bosqichlari o‘rganiladi.

Video project orqali esa videodan frame ajratish, frame’lardan sequence yaratish va video classification qilish o‘rganiladi.

Bu projectlar Deep Learningni amaliy tarzda tushunish uchun qulay va beginner-friendly tarzda tuzilgan.
