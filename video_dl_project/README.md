# Video Deep Learning beginner Project

## 1. Project haqida

Ushbu project video classification uchun tayyorlangan. Projectning asosiy maqsadi — videodagi harakatni aniqlash.

Bu projectda model quyidagi 2 ta action classni ajratadi:

```text
playing_golf
playing_basketball
```

Ya'ni modelga video yoki videodan olingan frame ketma-ketligi beriladi va model bu harakat `playing_golf` yoki `playing_basketball` ekanini taxmin qiladi.

Video classification oddiy rasm classificationdan farq qiladi. Rasm classificationda model faqat bitta rasmga qaraydi. Video classificationda esa model bir nechta frame ketma-ketligiga qaraydi. Chunki videoda harakat vaqt davomida yuz beradi.

---

## 2. Projectning asosiy maqsadi

Ushbu project quyidagi jarayonlarni bajaradi:

```text
1. Raw videolarni tayyorlash
2. Videolarni tekshirish
3. Videodan frame ajratish
4. Frame’lardan sequence yaratish
5. Sequence’larni train, validation, testga ajratish
6. Video classification modelini train qilish
7. Modelni baholash
8. Prediction qilish
```

Umumiy pipeline:

```text
Raw Videos → Extract Frames → Build Sequences → Train/Val/Test Split → Model Training → Evaluation → Prediction
```

---

## 3. Video classification nima?

Video aslida ko‘plab rasmlardan tashkil topgan. Bu rasmlar `frame` deyiladi.

Masalan, bitta video ichida quyidagicha frame’lar bo‘lishi mumkin:

```text
frame_0000.jpg
frame_0001.jpg
frame_0002.jpg
frame_0003.jpg
...
```

Model bitta frame’ga qarasa, harakatni to‘liq tushunmasligi mumkin. Shuning uchun bir nechta frame birga olinadi. Bu `sequence` deyiladi.

Masalan:

```text
sequence_0001 = frame_0000 dan frame_0007 gacha
sequence_0002 = frame_0002 dan frame_0009 gacha
sequence_0003 = frame_0004 dan frame_0011 gacha
```

Sequence orqali model harakatning vaqt bo‘yicha o‘zgarishini o‘rganadi.

---

## 4. Project papka tuzilishi

Projectning asosiy structure’i quyidagicha:

```text
video_dl_project/
│
├── data/
│   ├── raw_videos/
│   │   ├── playing_golf/
│   │   │   └── golf_01.mp4
│   │   │
│   │   └── playing_basketball/
│   │       └── basketball_01.mp4
│   │
│   ├── extracted_frames/
│   │   ├── playing_golf/
│   │   │   └── golf_01/
│   │   │       ├── frame_0000.jpg
│   │   │       ├── frame_0001.jpg
│   │   │       └── ...
│   │   │
│   │   └── playing_basketball/
│   │       └── basketball_01/
│   │           ├── frame_0000.jpg
│   │           ├── frame_0001.jpg
│   │           └── ...
│   │
│   ├── sequences/
│   │   └── all/
│   │       ├── playing_golf/
│   │       └── playing_basketball/
│   │
│   ├── train/
│   │   ├── playing_golf/
│   │   └── playing_basketball/
│   │
│   ├── val/
│   │   ├── playing_golf/
│   │   └── playing_basketball/
│   │
│   └── test/
│       ├── playing_golf/
│       └── playing_basketball/
│
├── outputs/
│   ├── models/
│   ├── figures/
│   └── predictions/
│
├── src/
│   ├── download_videos.py
│   ├── inspect_videos.py
│   ├── extract_frames.py
│   ├── prepare_sequences.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
│
├── requirements.txt
└── README.md
```

---

## 5. Class papka structure’i

Video classificationda videolar class bo‘yicha alohida papkalarga joylanishi kerak.

To‘g‘ri structure:

```text
data/raw_videos/
├── playing_golf/
│   └── golf_01.mp4
│
└── playing_basketball/
    └── basketball_01.mp4
```

Har bir classda bittadan video bo‘lsa ham project ishlashi mumkin. Chunki bitta videodan ko‘p frame va ko‘p sequence yaratish mumkin.

Lekin kuchli model uchun har bir classda ko‘proq video bo‘lishi yaxshi.

Noto‘g‘ri structure:

```text
data/raw_videos/
├── golf_01.mp4
└── basketball_01.mp4
```

Bu noto‘g‘ri, chunki videolar class papka ichida emas.

---

## 6. Class nomlari

`src/utils.py` ichida class nomlari quyidagicha bo‘lishi kerak:

```python
CLASS_NAMES = ["playing_golf", "playing_basketball"]
```

Papka nomlari ham aynan shunday bo‘lishi kerak:

```text
data/raw_videos/playing_golf/
data/raw_videos/playing_basketball/
```

Agar papka nomi bilan `CLASS_NAMES` bir xil bo‘lmasa, kod video yoki frame topolmaydi.

Masalan:

```text
playing_golf ≠ playing golf
playing_basketball ≠ playing basketball
```

Shuning uchun papka nomlarida bo‘sh joy ishlatmaslik tavsiya qilinadi. Bo‘sh joy o‘rniga underscore ishlatiladi:

```text
playing_golf
playing_basketball
```

---

## 7. Source fayllar vazifasi

### `download_videos.py`

Bu fayl synthetic video yaratish yoki dataset tayyorlash uchun ishlatilishi mumkin.

Agar `data/raw_videos` ichida video allaqachon mavjud bo‘lsa, bu faylni ishlatish shart emas.

Muhim: agar bu fayl ichida quyidagi qator bo‘lsa:

```python
clear_dir(RAW_VIDEO_DIR)
```

u `data/raw_videos` papkasini o‘chirishga harakat qiladi. Agar mavjud videolardan foydalanilsa, bu qatorni ishlatmaslik kerak.

### `inspect_videos.py`

Bu fayl raw videolarni tekshiradi. Video ochiladimi, frame count, FPS, width, height kabi ma'lumotlarni chiqaradi.

### `extract_frames.py`

Bu fayl videolardan frame ajratadi.

Masalan:

```text
data/raw_videos/playing_golf/golf_01.mp4
```

dan quyidagi frame’lar olinadi:

```text
data/extracted_frames/playing_golf/golf_01/frame_0000.jpg
data/extracted_frames/playing_golf/golf_01/frame_0001.jpg
...
```

### `prepare_sequences.py`

Bu fayl ajratilgan frame’lardan sequence yaratadi.

Masalan, `SEQUENCE_LENGTH = 8` bo‘lsa, bitta sequence 8 ta frame’dan iborat bo‘ladi.

Sliding window usuli bilan bitta videodan bir nechta sequence olinadi:

```text
sequence_0001 = frame_0000 - frame_0007
sequence_0002 = frame_0002 - frame_0009
sequence_0003 = frame_0004 - frame_0011
```

### `dataset.py`

Bu fayl sequence datasetni PyTorch modelga berish uchun tayyorlaydi.

### `model.py`

Bu faylda video classification modeli yozilgan.

### `train.py`

Bu fayl modelni train qiladi.

### `evaluate.py`

Bu fayl train qilingan modelni test datasetda baholaydi.

### `predict.py`

Bu fayl bitta video yoki sequence uchun prediction qiladi.

### `utils.py`

Bu faylda umumiy papka yo‘llari, class nomlari va yordamchi funksiyalar saqlanadi.

---

## 8. Environment yaratish

Git Bash’da project papkasiga kiring:

```bash
cd /c/dl_final_project/video_dl_project
```

Virtual environment yaratish:

```bash
py -m venv my_envi
```

Virtual environmentni aktiv qilish:

```bash
source my_envi/Scripts/activate
```

Agar terminalda quyidagiga o‘xshash yozuv ko‘rinsa, environment aktiv bo‘lgan bo‘ladi:

```text
(my_envi)
```

---

## 9. Kerakli kutubxonalarni o‘rnatish

```bash
python -m pip install -r requirements.txt
```

Agar `pip`ni yangilash kerak bo‘lsa:

```bash
python -m pip install --upgrade pip setuptools wheel
```

Keyin:

```bash
python -m pip install -r requirements.txt
```

---

## 10. Videolarni joylashtirish

Videolar quyidagi joyga class bo‘yicha joylanadi:

```text
data/raw_videos/playing_golf/golf_01.mp4
data/raw_videos/playing_basketball/basketball_01.mp4
```

Agar papkalar yo‘q bo‘lsa, Git Bash’da yaratish mumkin:

```bash
mkdir -p data/raw_videos/playing_golf
mkdir -p data/raw_videos/playing_basketball
```

Keyin videolar mos papkalarga joylanadi.

Agar video raw_videos ichida to‘g‘ridan-to‘g‘ri turgan bo‘lsa:

```text
data/raw_videos/golf_01.mp4
data/raw_videos/basketball_01.mp4
```

ularni class papkalarga ko‘chirish kerak:

```bash
mv data/raw_videos/golf_01.mp4 data/raw_videos/playing_golf/
mv data/raw_videos/basketball_01.mp4 data/raw_videos/playing_basketball/
```

---

## 11. Videolarni tekshirish

Videolar to‘g‘ri joylashganini tekshirish:

```bash
find data/raw_videos -type f
```

To‘g‘ri natija:

```text
data/raw_videos/playing_golf/golf_01.mp4
data/raw_videos/playing_basketball/basketball_01.mp4
```

Keyin video ma'lumotlarini ko‘rish:

```bash
python src/inspect_videos.py
```

Bu command video haqida ma'lumot chiqaradi:

```text
Frames
FPS
Size
Duration
```

---

## 12. Videodan frame ajratish

Videodan frame ajratish uchun:

```bash
python src/extract_frames.py
```

Natijani tekshirish:

```bash
find data/extracted_frames -type f | head
```

To‘g‘ri natija shunga o‘xshash bo‘ladi:

```text
data/extracted_frames/playing_golf/golf_01/frame_0000.jpg
data/extracted_frames/playing_golf/golf_01/frame_0001.jpg
data/extracted_frames/playing_basketball/basketball_01/frame_0000.jpg
```

---

## 13. Sequence yaratish

Frame’lardan sequence yaratish:

```bash
python src/prepare_sequences.py
```

Bu command quyidagi ishlarni bajaradi:

```text
1. data/extracted_frames ichidagi frame’larni o‘qiydi
2. Har bir videodan bir nechta sequence yaratadi
3. Sequence’larni data/sequences/all ichiga saqlaydi
4. Sequence’larni train, val, testga ajratadi
```

Natija taxminan quyidagicha chiqishi mumkin:

```text
playing_golf: created 20 sequences
playing_basketball: created 20 sequences
playing_golf train: 14 val: 3 test: 3
playing_basketball train: 14 val: 3 test: 3
```

Muhim: `train: 0` bo‘lmasligi kerak. Agar `train: 0` chiqsa, model o‘rgana olmaydi.

---

## 14. Sequence length va stride

`prepare_sequences.py` ichida odatda quyidagi qiymatlar bo‘ladi:

```python
SEQUENCE_LENGTH = 8
STRIDE = 2
```

### `SEQUENCE_LENGTH`

Bu bitta sequence ichida nechta frame bo‘lishini bildiradi.

Masalan:

```python
SEQUENCE_LENGTH = 8
```

bo‘lsa, bitta sequence 8 ta frame’dan iborat bo‘ladi.

### `STRIDE`

Bu keyingi sequence nechta frame o‘tib boshlanishini bildiradi.

Masalan:

```python
STRIDE = 2
```

bo‘lsa:

```text
sequence_0001 = frame_0000 - frame_0007
sequence_0002 = frame_0002 - frame_0009
sequence_0003 = frame_0004 - frame_0011
```

Stride kichik bo‘lsa, ko‘proq sequence chiqadi. Bitta video bilan ishlaganda `STRIDE = 2` yaxshi variant hisoblanadi.

---

## 15. Modelni train qilish

Sequence dataset tayyor bo‘lgandan keyin modelni train qilish mumkin:

```bash
python src/train.py --epochs 1 --batch_size 4
```

Agar dataset kichik bo‘lsa, batch size kichikroq bo‘lishi mumkin:

```bash
python src/train.py --epochs 1 --batch_size 2
```

Ko‘proq training uchun:

```bash
python src/train.py --epochs 5 --batch_size 4
```

---

## 16. Modelni baholash

Modelni test datasetda baholash:

```bash
python src/evaluate.py
```

Bu command model natijasini chiqaradi:

```text
Accuracy
Precision
Recall
F1-score
Confusion Matrix
```

---

## 17. Prediction qilish

Prediction uchun:

```bash
python src/predict.py
```

Bu command modelga bitta video yoki sequence beradi va classni taxmin qiladi.

Natija quyidagi joyga saqlanishi mumkin:

```text
outputs/predictions/
```

---

## 18. To‘liq ishga tushirish tartibi

Agar raw videolar allaqachon mavjud bo‘lsa, to‘liq tartib:

```bash
cd /c/dl_final_project/video_dl_project
source my_envi/Scripts/activate

python -m pip install -r requirements.txt

python src/inspect_videos.py
python src/extract_frames.py
python src/prepare_sequences.py
python src/train.py --epochs 1 --batch_size 4
python src/evaluate.py
python src/predict.py
```

Agar kutubxonalar oldin o‘rnatilgan bo‘lsa, har safar `pip install` qilish shart emas.

---

## 19. Muhim qoida

Bosqichlarni tartib bilan bajarish kerak:

```text
raw video bo‘lmasa → inspect ishlamaydi
frame ajratilmasa → prepare_sequences ishlamaydi
sequence yaratilmasa → train ishlamaydi
train dataset bo‘sh bo‘lsa → model o‘rgana olmaydi
model saqlanmasa → evaluate va predict ishlamaydi
```

To‘g‘ri tartib:

```text
Raw Videos
↓
Inspect Videos
↓
Extract Frames
↓
Prepare Sequences
↓
Train Model
↓
Evaluate Model
↓
Predict
```

---

## 20. Ko‘p uchraydigan muammolar

### 1. `No videos found`

Agar quyidagi xato chiqsa:

```text
FileNotFoundError: No videos found
```

demak video papka structure noto‘g‘ri bo‘lishi mumkin.

Tekshirish:

```bash
find data/raw_videos -type f
```

To‘g‘ri structure:

```text
data/raw_videos/playing_golf/golf_01.mp4
data/raw_videos/playing_basketball/basketball_01.mp4
```

### 2. `Building playing_golf sequences: 0it`

Bu xato frame topilmaganini bildiradi.

Tekshirish:

```bash
find data/extracted_frames -type f | head
```

Agar hech narsa chiqmasa, avval frame ajratish kerak:

```bash
python src/extract_frames.py
```

### 3. `train: 0 val: 0 test: 1`

Bu har bir classdan faqat bitta sequence chiqqanini bildiradi. Bunday holatda model train qila olmaydi.

Yechim: `prepare_sequences.py` ichida sliding window ishlatish kerak. Masalan:

```python
SEQUENCE_LENGTH = 8
STRIDE = 2
```

Shunda bitta videodan ham ko‘p sequence olinadi.

### 4. `PermissionError: Access is denied`

Bu Windows papkani o‘chirishga ruxsat bermaganda chiqadi.

Masalan:

```text
PermissionError: [WinError 5] Access is denied
```

Bunday holatda VS Code, File Explorer yoki video/rasm viewer oynalarini yopish kerak.

Keyin papkalarni qo‘lda o‘chirish mumkin:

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

## 21. Bittadan video bilan ishlash

Har classda bittadan video bo‘lsa ham project ishlashi mumkin:

```text
playing_golf/golf_01.mp4
playing_basketball/basketball_01.mp4
```

Chunki bitta videodan ko‘p frame, frame’lardan esa ko‘p sequence olish mumkin.

Lekin haqiqiy kuchli model uchun har classda ko‘proq video bo‘lishi yaxshi. Bittadan video bilan model projectni yurgizish va pipeline’ni tushunish uchun yetadi, lekin model yangi videolarda kuchli ishlamasligi mumkin.

Buning sababi overfitting bo‘lishi mumkin. Overfitting — model harakatni emas, balki bitta videodagi fon, odam, kiyim yoki kamera burchagini yodlab olishi.

---

## 22. Projectdan olingan bilimlar

Ushbu project orqali quyidagilar o‘rganiladi:

```text
video dataset structure tuzish
video class nomlarini to‘g‘ri berish
OpenCV bilan videodan frame ajratish
frame’lardan sequence yaratish
sliding window usulini tushunish
train, validation, test dataset tayyorlash
PyTorch bilan video classification model train qilish
modelni baholash
prediction qilish
```

Bu project video classification bo‘yicha amaliy Deep Learning project hisoblanadi.
