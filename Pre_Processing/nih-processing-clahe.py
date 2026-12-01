import os 
import pandas as pd 
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMG_DIR = os.path.join(BASE_DIR, '..', 'datasets', 'nihChest')
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'datasets', 'nihChest', 'processed-nih')
CSV = os.path.join(BASE_DIR, '..', 'datasets', 'nihChest')
df = pd.read_csv(CSV+'/adaptedNih.csv')

os.makedirs(OUTPUT_DIR, exist_ok=True)

clipLimit = 2
tileGridSize = (8,8)
clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

##Tudo em uma unica pasta 
# for row in df.itertuples():
#     aux = cv2.imread(f'{IMG_DIR}/{row.path}', cv2.IMREAD_GRAYSCALE)
#     final = clahe.apply(aux)
#     cv2.imwrite(f'{OUTPUT_DIR}/{os.path.basename(row.path)}', final)


## Cria as subpastas 
for row in df.itertuples():
    out_path = f'{OUTPUT_DIR}/{row.path}'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    aux = cv2.imread(f'{IMG_DIR}/{row.path}', cv2.IMREAD_GRAYSCALE)
    final = clahe.apply(aux)
    cv2.imwrite(out_path, final)
