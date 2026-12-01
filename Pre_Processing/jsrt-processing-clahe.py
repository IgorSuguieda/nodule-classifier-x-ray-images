import os

import pandas as pd
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMG_DIR = os.path.join(BASE_DIR, '..', 'datasets', 'jsrt', 'images', 'images')
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'datasets', 'jsrt', 'images', 'processed')
CSV = os.path.join(BASE_DIR, '..', 'datasets', 'jsrt')
df = pd.read_csv(CSV+'/jsrt_metadata.csv')

os.makedirs(OUTPUT_DIR, exist_ok=True)

clipLimit = 2
tileGridSize = (8,8)
clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

for row in df.itertuples():
    aux = cv2.imread(f'{IMG_DIR}/{row.study_id}', cv2.IMREAD_GRAYSCALE)
    final = clahe.apply(aux)
    cv2.imwrite(f'{OUTPUT_DIR}/{row.study_id}', final)