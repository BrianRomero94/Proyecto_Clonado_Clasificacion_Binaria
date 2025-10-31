# src/Ejercicio_Gradio.py
import gradio as gr
import joblib
import numpy as np
import pandas as pd
import os

# -----------------------------
# RUTAS
# -----------------------------
MODEL_PATH = "models/SupportVectorMachine.joblib"
RAW_DATA_PATH = "data/raw/dataset.csv"

# Cargar nombres de características
df = pd.read_csv(RAW_DATA_PATH)
FEATURE_NAMES = df.columns[:-1].tolist()  # x0, x1, ..., x19
TARGET_COL = df.columns[-1]

# Cargar modelo SVM
model = joblib.load(MODEL_PATH)

# -----------------------------
# FUNCIÓN DE PREDICCIÓN
# -----------------------------
def predict_svm(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9,
                x10, x11, x12, x13, x14, x15, x16, x17, x18, x19,
                valor_real=None):
    # Entradas
    inputs = [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9,
              x10, x11, x12, x13, x14, x15, x16, x17, x18, x19]
    X = np.array(inputs).reshape(1, -1)
    
    # Predicción
    pred = model.predict(X)[0]
    
    # Resultado
    real_val = valor_real if valor_real is not None else "No proporcionado"
    correcto = "Correct prediction" if pred == valor_real else "Incorrect prediction" if valor_real is not None else ""
    
    return (
        "Support Vector Machine (SVM)",  # Modelo
        str(pred),                        # Predicción
        str(real_val),                    # Real
        correcto                          # Resultado
    )

# -----------------------------
# INTERFAZ GRADIO
# -----------------------------
with gr.Blocks(
    title="Predicción Manual con SVM",
    css="""
    .gradio-container {max-width: 1000px !important; margin: auto !important;}
    .gr-button {background: #ff6b35 !important; color: white !important; font-weight: bold !important;}
    """
) as demo:
    gr.Markdown("# Predicción Manual con SVM")
    gr.Markdown("Ingrese valores para x0-x19")

    # --- 20 campos en 4 filas x 5 columnas ---
    with gr.Row():
        inputs = []
        for i in range(20):
            if i % 5 == 0 and i > 0:
                gr.Row()  # Nueva fila cada 5
            inp = gr.Number(label=f"x{i}", value=0, precision=0)
            inputs.append(inp)

    # --- Campo valor real ---
    with gr.Row():
        valor_real = gr.Number(label="Valor real (si lo tienes)", value=None, precision=0)

    # --- Campos de salida ---
    with gr.Row():
        with gr.Column():
            gr.Markdown("**Modelo**")
            model_output = gr.Textbox(interactive=False, label=" ")
        with gr.Column():
            gr.Markdown("**Predicción**")
            pred_output = gr.Textbox(interactive=False, label=" ")
        with gr.Column():
            gr.Markdown("**Real**")
            real_output = gr.Textbox(interactive=False, label=" ")
        with gr.Column():
            gr.Markdown("**Resultado**")
            result_output = gr.Textbox(interactive=False, label=" ")

    # --- Botón Predecir ---
    btn = gr.Button("Predecir", variant="primary", size="lg")
    btn.click(
        fn=predict_svm,
        inputs=inputs + [valor_real],
        outputs=[model_output, pred_output, real_output, result_output]
    )

if __name__ == "__main__":
    demo.launch(share=True)  # share=True para link público
    
