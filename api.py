from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import pickle

# ========================
# 1. Definisikan ulang custom layer
# ========================
class NutritionalBalanceLayer(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs, training=False):
        raw, profil, asupan = inputs
        bb = profil[:, 1:2]
        jk = profil[:, 3:4]

        bmr = tf.where(tf.equal(jk, 1), 22.7 * bb + 495, 22.5 * bb + 499)
        tee = bmr * 1.55

        kal_siang = asupan[:, 0:1]
        defisit_kal = tf.maximum(tee - kal_siang, 0.0)

        target_prot = (defisit_kal * 0.30) / 4.0
        target_karb = (defisit_kal * 0.40) / 4.0
        target_lemak = (defisit_kal * 0.30) / 9.0
        target_gizi = tf.concat([defisit_kal, target_prot, target_karb, target_lemak], axis=1)

        if training:
            return tf.nn.softplus(raw)
        else:
            return tf.clip_by_value(raw, 0.0, target_gizi)

# ========================
# 2. Muat model & scaler
# ========================
model = tf.keras.models.load_model(
    'gizinet_custom_loop.keras',
    custom_objects={'NutritionalBalanceLayer': NutritionalBalanceLayer}
)
scaler_y = pickle.load(open('scaler_y.pkl', 'rb'))

# ========================
# 3. Setup FastAPI
# ========================
app = FastAPI(title="PantauGizi API")

class InputData(BaseModel):
    umur: float
    bb: float
    tb: float
    jk: int
    status_gizi: int
    kal_siang: float
    prot_siang: float
    karb_siang: float
    lemak_siang: float

@app.post("/predict")
def predict(data: InputData):
    # Bangun array input
    profil = np.array([[data.umur, data.bb, data.tb, data.jk, data.status_gizi]], dtype=np.float32)
    siang = np.array([[data.kal_siang, data.prot_siang, data.karb_siang, data.lemak_siang]], dtype=np.float32)

    # Prediksi (skala normalisasi)
    pred_norm = model.predict([profil, siang], verbose=0)
    # Kembalikan ke skala asli
    pred_asli = scaler_y.inverse_transform(pred_norm)

    return {
        "rekomendasi": {
            "kalori": float(pred_asli[0][0]),
            "protein_gram": float(pred_asli[0][1]),
            "karbohidrat_gram": float(pred_asli[0][2]),
            "lemak_gram": float(pred_asli[0][3])
        }
    }