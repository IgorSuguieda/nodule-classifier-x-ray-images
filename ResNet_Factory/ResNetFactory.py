import keras
import tensorflow as tf 
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input

IMG_SIZE = (512, 512)
INPUT_SHAPE = (512, 512, 3)
RANDOM_STATE = 42

#Quando eu for passar a rede fine-tunada, passar com get_layer('resnet_50')
class CustomResnet:

    def __init__(self, backbone):

        #Estabelece o backbone, ele que eh atualizado no trainable_backbone
        self.backbone_name = 'resnet_50'
        self.backbone = backbone
        self.seed = RANDOM_STATE
        self.backbone.trainable = False          # padrão seguro
        self.input_shape = INPUT_SHAPE

        #Ele que eu devo compilar, pois ele armazena a rede completa
        self.model = None

    def buildGAPModel(self, modelName):
        inputs = keras.Input(shape=self.input_shape, name='image')

        augmentation = keras.Sequential([
            keras.layers.RandomBrightness(
                factor=0.10, value_range=(0, 255), seed=RANDOM_STATE),
            keras.layers.RandomRotation(
                factor=15/360, fill_mode="constant", fill_value=0.0,
                interpolation="bilinear", seed=RANDOM_STATE),
            keras.layers.RandomTranslation(
                height_factor=0.05, width_factor=0.05,
                fill_mode="constant", fill_value=0.0,
                interpolation="bilinear", seed=RANDOM_STATE),
            # keras.layers.RandomFlip("horizontal", RANDOM_STATE)
        ], name='AugmentationLayer')

        x = augmentation(inputs)                    
        x = tf.keras.applications.resnet50.preprocess_input(x)
        x = self.backbone(x)

        x = keras.layers.GlobalAveragePooling2D(name='gap')(x)
        x = keras.layers.Dropout(0.3, name="dropout-1")(x) 

        outputs = keras.layers.Dense(
            1,
            activation='sigmoid',
            dtype='float32',
            name='prediction'
        )(x)

        self.model = keras.Model(inputs, outputs, name=modelName)
        return self.model

    #Posso só dar um modelo.get_layer('resnet_50') e passar ele como parâmetro
    def build(self, modelName):
        inputs = keras.Input(shape=self.input_shape, name='image')

        augmentation = keras.Sequential([
            keras.layers.RandomBrightness(
                factor=0.10, value_range=(0, 255), seed=RANDOM_STATE),
            keras.layers.RandomRotation(
                factor=15/360, fill_mode="constant", fill_value=0.0,
                interpolation="bilinear", seed=RANDOM_STATE),
            keras.layers.RandomTranslation(
                height_factor=0.05, width_factor=0.05,
                fill_mode="constant", fill_value=0.0,
                interpolation="bilinear", seed=RANDOM_STATE),
            # keras.layers.RandomFlip("horizontal", RANDOM_STATE)
        ], name='AugmentationLayer')

        x = augmentation(inputs)                    
        x = tf.keras.applications.resnet50.preprocess_input(x)
        x = self.backbone(x)

        x = keras.layers.GlobalAveragePooling2D(name='gap')(x)
        x = keras.layers.Dense(256, name="fully-connected-1")(x)
        x = keras.layers.Activation('relu', name='activation-relu-1')(x)
        x = keras.layers.Dropout(0.3, name="dropout-1")(x) 

        outputs = keras.layers.Dense(
            1,
            activation='sigmoid',
            dtype='float32',
            name='prediction'
        )(x)

        self.model = keras.Model(inputs, outputs, name=modelName)
        return self.model

    #Primeiro o build, depois o compile. O compile compila a rede inteira de uma vezs
    def compile(self, lr):

        loss = "binary_crossentropy"
        optimizer = keras.optimizers.Adam(learning_rate=lr)
        metrics = (
            [
                keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.F1Score(name='F1-Score', threshold=0.5),
                keras.metrics.BinaryAccuracy(name='Bin_accuracy')
            ]
        )

        self.model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

        return self.model

    
    def set_backbone_trainable(self, unfreeze_from=None, freeze_bn=True):

        # 1. Garante que o modelo interno está elegível para treino
        if not unfreeze_from:
            # Congela tudo
            for layer in self.backbone.layers:
                layer.trainable = False

            self.backbone.trainable = False
        else:
            self.backbone.trainable = True
            names = [layer.name for layer in self.backbone.layers]
            cut = next(
                (i for i, name in enumerate(names) if name.startswith(unfreeze_from)), 
                None
            )
            if cut is None:
                raise ValueError(f"Prefixo '{unfreeze_from}' não encontrado na ResNet.")

            # Congela tudo até o ponto de corte
            for layer in self.backbone.layers[:cut]:
                layer.trainable = False
                
            # Descongela do corte em diante
            for layer in self.backbone.layers[cut:]:
                layer.trainable = True

        # 2. Trava BatchNormalization se solicitado
        if freeze_bn:
            for layer in self.backbone.layers:
                if isinstance(layer, keras.layers.BatchNormalization):
                    layer.trainable = False

        return self
