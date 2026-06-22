# Image Deep Learning beginner Project

## 1. Project haqida

Ushbu project rasm classification uchun tayyorlangan. Projectning asosiy maqsadi — rasmga qarab uning qaysi classga tegishli ekanini aniqlash.

Bu projectda model quyidagi 2 ta classni ajratadi:

```text
deer
horse
```

Ya'ni modelga rasm beriladi va model bu rasm `deer` yoki `horse` ekanini taxmin qiladi.

Projectda Deep Learning usuli ishlatiladi. Model sifatida oddiy CNN, ya'ni Convolutional Neural Network ishlatiladi. CNN rasm ichidagi shakl, chiziq, rang va obyekt belgilarini o‘rganib, classni aniqlaydi.

---

## 2. Projectning asosiy vazifasi

Ushbu project quyidagi bosqichlardan iborat:

```text
1. Dataset tayyorlash
2. Rasmlarni train, validation, test qismlariga ajratish
3. CNN model yaratish
4. Modelni train qilish
5. Modelni test datasetda baholash
6. Bitta rasm uchun prediction qilish
```

Umumiy pipeline quyidagicha:

```text
Raw Images → Train/Val/Test Split → CNN Model → Training → Evaluation → Prediction
```

---

## 3. Project papka tuzilishi

Projectning asosiy papka tuzilishi quyidagicha:

```text
image_dl_project/
│
├── data/
│   ├── raw/
│   │   ├── all/
│   │   │   ├── deer/
│   │   │   └── horse/
│   │   │
│   │   └── cifar_cache/
│   │       └── cifar-10-batches-py/
│   │
│   ├── train/
│   │   ├── deer/
│   │   └── horse/
│   │
│   ├── val/
│   │   ├── deer/
│   │   └── horse/
│   │
│   └── test/
│       ├── deer/
│       └── horse/
│
├── outputs/
│   ├── models/
│   ├── figures/
│   └── predictions/
│
├── src/
│   ├── download_data.py
│   ├── prepare_data.py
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

## 4. Papkalar vazifasi

### `data/raw/all`

Bu papkada dastlabki rasmlar class bo‘yicha saqlanadi.

```text
data/raw/all/deer/
data/raw/all/horse/
```

Bu yerda hali train, validation va testga ajratilmagan original rasmlar turadi.

### `data/train`

Bu papkada model o‘rganadigan rasmlar turadi.

```text
data/train/deer/
data/train/horse/
```

### `data/val`

Bu papkada training vaqtida modelni tekshirish uchun validation rasmlar turadi.

```text
data/val/deer/
data/val/horse/
```

### `data/test`

Bu papkada model trainingdan keyin yakuniy baholash uchun ishlatiladigan test rasmlar turadi.

```text
data/test/deer/
data/test/horse/
```

### `outputs/models`

Bu yerda train qilingan model saqlanadi.

```text
outputs/models/best_cnn_model.pth
outputs/models/class_names.json
```

### `outputs/figures`

Bu yerda training grafiklari yoki confusion matrix kabi natijalar saqlanishi mumkin.

### `outputs/predictions`

Bu yerda prediction natijasi saqlanadi.

---

## 5. Source fayllar vazifasi

### `download_data.py`

Bu fayl dataset tayyorlash uchun ishlatiladi. CIFAR-10 datasetdan `deer` va `horse` classlariga tegishli rasmlar olinadi va `data/raw/all` ichiga saqlanadi.

Natija:

```text
data/raw/all/deer/
data/raw/all/horse/
```

Agar local CIFAR-10 dataset ishlatilsa, dataset quyidagi joyda bo‘lishi kerak:

```text
data/raw/cifar_cache/cifar-10-batches-py/
```

### `prepare_data.py`

Bu fayl `data/raw/all` ichidagi rasmlarni train, validation va test qismlariga ajratadi.

Natija:

```text
data/train/
data/val/
data/test/
```

### `dataset.py`

Bu fayl PyTorch dataset va dataloader tayyorlash uchun ishlatiladi. Rasmlar o‘qiladi, transform qilinadi va modelga berishga tayyor holatga keltiriladi.

### `model.py`

Bu faylda CNN model arxitekturasi yozilgan. CNN rasm classification uchun ishlatiladi.

### `train.py`

Bu fayl modelni train qilish uchun ishlatiladi. Model train datasetda o‘rganadi va validation datasetda tekshiriladi.

### `evaluate.py`

Bu fayl train qilingan modelni test datasetda baholaydi. Accuracy, classification report va confusion matrix kabi natijalar olinadi.

### `predict.py`

Bu fayl bitta rasm uchun prediction qiladi. Ya'ni model bitta rasmni ko‘rib, uning `deer` yoki `horse` ekanini taxmin qiladi.

### `utils.py`

Bu faylda projectda ko‘p ishlatiladigan yordamchi funksiyalar, papka yo‘llari va class nomlari saqlanadi.

Masalan:

```python
CLASS_NAMES = ["deer", "horse"]
```

---

## 6. Environment yaratish

Projectni ishlatishdan oldin virtual environment yaratish tavsiya qilinadi.

Git Bash’da project joylashgan asosiy papkaga kiriladi:

```bash
cd /c/dl_final_project/image_dl_project
```

Virtual environment yaratish:

```bash
py -m venv env_file
```

Virtual environmentni aktiv qilish:

```bash
source env_file/Scripts/activate
```

Agar terminalda quyidagiga o‘xshash yozuv ko‘rinsa, environment aktiv bo‘lgan bo‘ladi:

```text
(env_file)
```

---

## 7. Kerakli kutubxonalarni o‘rnatish

Project uchun kerakli kutubxonalar `requirements.txt` ichida yozilgan.

O‘rnatish uchun:

```bash
python -m pip install -r requirements.txt
```

Agar `pip` eski bo‘lsa, avval yangilash mumkin:

```bash
python -m pip install --upgrade pip setuptools wheel
```

Keyin:

```bash
python -m pip install -r requirements.txt
```

---

## 8. Dataset tayyorlash

Agar CIFAR-10 dataset local holatda mavjud bo‘lsa, uning structure quyidagicha bo‘lishi kerak:

```text
data/raw/cifar_cache/cifar-10-batches-py/
│
├── batches.meta
├── data_batch_1
├── data_batch_2
├── data_batch_3
├── data_batch_4
├── data_batch_5
├── test_batch
└── readme.html
```

Agar `cifar-10-python.tar.gz` fayl mavjud bo‘lsa, uni quyidagi papkaga extract qilish kerak:

```text
data/raw/cifar_cache/
```

Git Bash’da extract qilish:

```bash
mkdir -p data/raw/cifar_cache
tar -xzf data/raw/cifar_cache/cifar-10-python.tar.gz -C data/raw/cifar_cache
```

Datasetni tayyorlash:

```bash
python src/download_data.py
```

To‘g‘ri ishlasa, quyidagiga o‘xshash natija chiqadi:

```text
Saved CIFAR-10 subset: {'deer': 500, 'horse': 500}
Raw image dataset is ready in: data/raw/all
```

---

## 9. Rasmlarni train, val, testga ajratish

Dataset tayyor bo‘lgandan keyin quyidagi command ishlatiladi:

```bash
python src/prepare_data.py
```

Bu command `data/raw/all` ichidagi rasmlarni quyidagicha ajratadi:

```text
data/train/
data/val/
data/test/
```

Tekshirish uchun:

```bash
ls data/train
ls data/val
ls data/test
```

To‘g‘ri holatda quyidagilar ko‘rinishi kerak:

```text
deer
horse
```

---

## 10. Modelni train qilish

Modelni 1 epoch train qilish:

```bash
python src/train.py --epochs 1 --batch_size 16
```

Bu tez test qilish uchun yaxshi.

Agar modelni ko‘proq o‘rgatish kerak bo‘lsa:

```bash
python src/train.py --epochs 5 --batch_size 16
```

Yoki:

```bash
python src/train.py --epochs 10 --batch_size 16
```

### Epoch nima?

Epoch — model butun train datasetni nechta marta ko‘rishini bildiradi.

Masalan:

```text
epochs = 1
```

bo‘lsa, model train datasetni 1 marta ko‘radi.

```text
epochs = 10
```

bo‘lsa, model train datasetni 10 marta ko‘radi.

### Batch size nima?

Batch size — model bir vaqtning o‘zida nechta rasm bilan ishlashini bildiradi.

Masalan:

```text
batch_size = 16
```

bo‘lsa, model bir qadamda 16 ta rasm bilan ishlaydi.

---

## 11. Modelni baholash

Training tugagandan keyin modelni test datasetda baholash uchun:

```bash
python src/evaluate.py
```

Bu command model natijasini chiqaradi. Masalan:

```text
Accuracy
Precision
Recall
F1-score
Confusion Matrix
```

Accuracy model nechta rasmni to‘g‘ri topganini ko‘rsatadi.

---

## 12. Prediction qilish

Bitta rasm uchun prediction qilish:

```bash
python src/predict.py
```

Bu command modelga bitta rasm beradi va model uning qaysi classga tegishli ekanini taxmin qiladi.

Natija odatda quyidagi joyga saqlanadi:

```text
outputs/predictions/
```

---

## 13. To‘liq ishga tushirish tartibi

Projectni boshidan oxirigacha ishlatish uchun quyidagi tartib bajariladi:

```bash
cd /c/dl_final_project/image_dl_project
source env_file/Scripts/activate

python -m pip install -r requirements.txt

python src/download_data.py
python src/prepare_data.py
python src/train.py --epochs 1 --batch_size 16
python src/evaluate.py
python src/predict.py
```

Agar kutubxonalar oldin o‘rnatilgan bo‘lsa, har safar `pip install` qilish shart emas.

---

## 14. Eng muhim qoida

Agar `download_data.py` xato bersa, keyingi bosqichga o‘tmaslik kerak.

To‘g‘ri ketma-ketlik:

```text
download_data.py muvaffaqiyatli tugashi kerak
prepare_data.py muvaffaqiyatli tugashi kerak
train.py modelni saqlashi kerak
evaluate.py test natijasini chiqaradi
predict.py bitta rasmda prediction qiladi
```

---

## 15. Ko‘p uchraydigan muammolar

### 1. CIFAR-10 yana internetdan yuklanmoqda

Agar CIFAR-10 local dataset ishlatilsa, `cifar-10-batches-py` papkasi mana shu joyda bo‘lishi kerak:

```text
data/raw/cifar_cache/cifar-10-batches-py/
```

Noto‘g‘ri joy:

```text
data/raw/all/cifar-10-batches-py/
```

To‘g‘ri joy:

```text
data/raw/cifar_cache/cifar-10-batches-py/
```

### 2. `PermissionError: Access is denied`

Bu xato Windows papkani o‘chirishga ruxsat bermaganda chiqadi.

Masalan:

```text
PermissionError: [WinError 5] Access is denied
```

Bunday holatda VS Code, File Explorer yoki rasm viewer ochiq bo‘lsa yopish kerak.

Keyin Git Bash’da:

```bash
rm -rf data/train data/val data/test
```

Agar o‘chmasa:

```bash
cmd.exe /c "rmdir /s /q data\train"
cmd.exe /c "rmdir /s /q data\val"
cmd.exe /c "rmdir /s /q data\test"
```

### 3. Train dataset bo‘sh chiqsa

Avval raw dataset borligini tekshirish kerak:

```bash
ls data/raw/all
```

To‘g‘ri holat:

```text
deer
horse
```

Har bir class ichida rasm borligini tekshirish:

```bash
ls data/raw/all/deer | head
ls data/raw/all/horse | head
```

---

## 16. Projectdan olingan natija

Ushbu project orqali quyidagilar o‘rganiladi:

```text
rasm dataset tuzish
class bo‘yicha papka structure qilish
train, validation, test split qilish
CNN model yaratish
PyTorch bilan model train qilish
modelni test qilish
bitta rasm uchun prediction qilish
```

Bu project image classification bo‘yicha amaliy Deep Learning project hisoblanadi.
