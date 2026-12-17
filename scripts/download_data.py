import os
import urllib.request
import pandas as pd

os.makedirs("data/raw/transimbamp", exist_ok=True)
os.makedirs("data/raw/multiamp", exist_ok=True)

files = {
    "data/raw/transimbamp/train_mtl.csv": "https://raw.githubusercontent.com/BiOmicsLab/TransImbAMP/master/data/train/mtl.csv",
    "data/raw/transimbamp/test_mtl.csv": "https://raw.githubusercontent.com/BiOmicsLab/TransImbAMP/master/data/test/mtl.csv",
    "data/raw/transimbamp/train_stage1.csv": "https://raw.githubusercontent.com/BiOmicsLab/TransImbAMP/master/data/train/stage-1.csv",
    "data/raw/transimbamp/test_stage1.csv": "https://raw.githubusercontent.com/BiOmicsLab/TransImbAMP/master/data/test/stage-1.csv",
    "data/raw/multiamp/multiAMP_train.csv": "https://raw.githubusercontent.com/chungcr/multiAMP/master/data/multiAMP_train.csv",
    "data/raw/multiamp/multiAMP_test.csv": "https://raw.githubusercontent.com/chungcr/multiAMP/master/data/multiAMP_test.csv",
}

for path, url in files.items():
    if not os.path.exists(path):
        print(f"Downloading {url} -> {path} ...")
        urllib.request.urlretrieve(url, path)
    else:
        print(f"Already exists: {path}")

print("\n=== Dataset 1: TransImbAMP Multi-Task Benchmark ===")
df_tr1 = pd.read_csv("data/raw/transimbamp/train_mtl.csv")
df_te1 = pd.read_csv("data/raw/transimbamp/test_mtl.csv")
print("Train shape:", df_tr1.shape, "Test shape:", df_te1.shape)
tasks1 = ['AntiGramp', 'AntiGramn', 'Antifungal', 'Antiviral', 'Anticancer', 'Antimammal', 'Antiparasite']
for t in tasks1:
    print(f"  Task {t:15s}: Train Pos = {df_tr1[t].sum():4d} ({df_tr1[t].mean()*100:5.2f}%), Test Pos = {df_te1[t].sum():4d} ({df_te1[t].mean()*100:5.2f}%)")

print("\n=== Dataset 2: MultiAMP Benchmark ===")
df_tr2 = pd.read_csv("data/raw/multiamp/multiAMP_train.csv")
df_te2 = pd.read_csv("data/raw/multiamp/multiAMP_test.csv")
print("Train shape:", df_tr2.shape, "Test shape:", df_te2.shape)
tasks2 = ['Antibacterial', 'MammalianCells', 'Antifungal', 'Antiviral', 'Anticancer', 'Antiparasitic']
print("is_validated counts (Train):", df_tr2['is_validated'].value_counts().to_dict())
print("is_validated counts (Test):", df_te2['is_validated'].value_counts().to_dict())
for t in tasks2:
    print(f"  Task {t:15s}: Train Pos = {df_tr2[t].sum():4d} ({df_tr2[t].mean()*100:5.2f}%), Test Pos = {df_te2[t].sum():4d} ({df_te2[t].mean()*100:5.2f}%)")
