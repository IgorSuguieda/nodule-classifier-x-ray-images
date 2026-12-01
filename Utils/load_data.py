import tensorflow as tf
import pandas as pd

RESIZE = 512,512
RANDOM_STATE = 42

def load_jsrt_dataset(df, label_map, img_dir, batch_size=16, shuffle=False, seed=RANDOM_STATE):
    paths = (img_dir + '/' + df['study_id']).values
    labels = df['label'].map(label_map).astype('float32').values

    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, RESIZE)
        label = tf.expand_dims(label, -1)
        return img, label

    #forma pares caminho_imagem, rotulo
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    #Esse shuffle esta trabalhando com as imagens carregadas, quando esta depois do map
    # se estiver antes, trabalha apenas com path, label
    # se estiver depois, imagem na RAM, label
    if shuffle:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)

    #Chama load_image para cada tupla do ds (paths, labels)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)

    #Cache na RAM, o problema pode estar aqui
    # ds = ds.cache()

    #Agrupa as imagens em batches e deixa o comportamento de ir carregando enquanto esta usando um batch
    #Basicamente retorna o pipeline (uma funcao de callback que sera usada em fit, predict)
    return ds.batch(batch_size).prefetch(1)

def load_dataset(df:pd.DataFrame, label_col:str, label_map:dict, img_dir:str, path_column:str, batch_size:int, shuffle:False, seed=42):

    # print("IMG_DIR: ", img_dir)
    # print("PATH_COL: ", path_column)
    # print("Label_Col: ", label_col)

    #Por enquanto, para suprir o JSRT, vou manter o uso do label_map
    paths = img_dir + "/" + df[path_column].values
    labels = df[label_col].map(label_map).astype('float32').values

    print(paths[0])
    print(labels[0])

    def load_image(path, label):
        #Le o arquivo (imagem) de acordo com o path
        img = tf.io.read_file(path)

        #Decodifica o png para tensor e replica em 3 camadas (grayscale -> RGB)
        img = tf.image.decode_png(img, channels=3)

        #Resize para o tamanho que eu quero usar na resnet
        img = tf.image.resize(img, RESIZE)

        label = tf.expand_dims(label, -1)
        return img, label

    #forma pares caminho_imagem, rotulo
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    #Esse shuffle esta trabalhando com as imagens carregadas, quando esta depois do map
    # se estiver antes, trabalha apenas com path, label
    # se estiver depois, imagem na RAM, label
    if shuffle:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)

    #Chama load_image para cada tupla do ds (paths, labels)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)

    #Cache na RAM, o problema pode estar aqui
    # ds = ds.cache()

    #Agrupa as imagens em batches e deixa o comportamento de ir carregando enquanto esta usando um batch
    #Basicamente retorna o pipeline (uma funcao de callback que sera usada em fit, predict)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)