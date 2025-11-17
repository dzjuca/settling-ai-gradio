import gradio as gr
import spaces
import torch
import os
import tempfile
import shutil
from pathlib import Path
import cv2
from utils import (
    load_unet_model,
    extract_frames_from_video,
    predict_interface_mask,
    extract_interface_points,
    draw_interface_overlay,
    plot_sedimentation_curve
)
import pandas as pd

# ==================== CONFIGURACIÓN ====================
MODEL_PATH = "best_model.pth"
FPS_OUTPUT = 30

current_temp_dir = None

# ==================== CARGAR MODELO ====================
print("Cargando modelo...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_unet_model(MODEL_PATH, device)
print(f"✓ Modelo cargado en {device}")


# ==================== FUNCIÓN DE LIMPIEZA ====================
def cleanup_temp_files():
    """Eliminar archivos temporales"""
    global current_temp_dir

    if current_temp_dir and os.path.exists(current_temp_dir):
        try:
            shutil.rmtree(current_temp_dir)
            print(f"🗑️ Archivos temporales eliminados: {current_temp_dir}")
            current_temp_dir = None
        except Exception as e:
            print(f"⚠️ Error al eliminar temporales: {e}")


# ==================== FUNCIÓN DE RESET ====================
def reset_interface():
    """Resetear interfaz y limpiar archivos"""
    cleanup_temp_files()
    return (
        None,  # video_input
        "",  # ensayo_name
        "5",  # time_interval (reset a default)
        None,  # video_output
        None,  # csv_output
        None,  # plot_output
        None  # results_table
    )


# ==================== FUNCIÓN DE PROCESAMIENTO ====================
@spaces.GPU
def process_settling_video(video_file, ensayo_name, time_interval_str, progress=gr.Progress()):
    """Procesa video de sedimentación con GPU"""
    global current_temp_dir

    # Validaciones
    if video_file is None:
        return None, None, None, "⚠️ Por favor sube un video primero"

    if not ensayo_name or ensayo_name.strip() == "":
        return None, None, None, "⚠️ Por favor ingresa un nombre para el ensayo"

    cleanup_temp_files()

    try:
        # Convertir tiempo de string a int
        time_interval = int(time_interval_str)

        current_temp_dir = tempfile.mkdtemp()
        temp_dir = current_temp_dir

        # Usar nombre del ensayo en archivos
        ensayo_safe = ensayo_name.strip().replace(" ", "_")

        frames_dir = os.path.join(temp_dir, "frames")
        output_frames_dir = os.path.join(temp_dir, "frames_processed")
        output_video = os.path.join(temp_dir, f"{ensayo_safe}_processed.mp4")
        output_csv = os.path.join(temp_dir, f"{ensayo_safe}_results.csv")
        output_plot = os.path.join(temp_dir, f"{ensayo_safe}_plot.png")

        print(f"\n{'=' * 60}")
        print(f"PROCESANDO ENSAYO: {ensayo_name}")
        print(f"Intervalo de tiempo: {time_interval}s")
        print(f"{'=' * 60}\n")

        # 1. Extraer frames
        progress(0, desc="📸 Extrayendo frames...")
        frames_list, frame_count = extract_frames_from_video(
            video_file,
            frames_dir,
            time_interval
        )

        # 2. Procesar frames con progreso
        progress(0.2, desc=f"🔬 Procesando {frame_count} frames...")

        Path(output_frames_dir).mkdir(parents=True, exist_ok=True)

        all_frames = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
        results = []

        # Procesar cada frame CON PROGRESO
        for i, frame_name in enumerate(all_frames):
            frame_path = os.path.join(frames_dir, frame_name)
            image = cv2.imread(frame_path)

            mask_binary = predict_interface_mask(model, image, device)
            interface_points = extract_interface_points(mask_binary)
            img_result, height_px = draw_interface_overlay(image, interface_points)

            output_path = os.path.join(output_frames_dir, frame_name)
            cv2.imwrite(output_path, img_result)

            time_seconds = i * time_interval
            results.append({
                'frame_number': i,
                'frame_name': frame_name,
                'time_seconds': time_seconds,
                'time_minutes': time_seconds / 60,
                'height_pixels': height_px,
            })

            # ACTUALIZAR PROGRESO
            progress_pct = 0.2 + (0.6 * (i + 1) / len(all_frames))
            progress(progress_pct, desc=f"🔬 Frame {i + 1}/{len(all_frames)}")

        # 3. Guardar CSV
        progress(0.8, desc="💾 Guardando resultados...")
        df = pd.DataFrame(results)
        df['ensayo'] = ensayo_name  # Agregar columna con nombre del ensayo
        df.to_csv(output_csv, index=False)

        # 4. Crear video
        progress(0.85, desc="🎬 Generando video...")
        frames = sorted([f for f in os.listdir(output_frames_dir) if f.endswith('.jpg')])
        first_frame = cv2.imread(os.path.join(output_frames_dir, frames[0]))
        height, width, _ = first_frame.shape

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video, fourcc, FPS_OUTPUT, (width, height))

        for frame_name in frames:
            frame = cv2.imread(os.path.join(output_frames_dir, frame_name))
            video_writer.write(frame)

        video_writer.release()

        # 5. Generar gráfica
        progress(0.95, desc="📊 Generando gráfica...")
        plot_sedimentation_curve(df, output_plot)

        progress(1.0, desc="✓ Completado")

        print(f"\n{'=' * 60}")
        print(f"✓ ENSAYO '{ensayo_name}' COMPLETADO")
        print(f"{'=' * 60}\n")

        return output_video, output_csv, output_plot, df

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        cleanup_temp_files()
        return None, None, None, f"❌ Error: {str(e)}"


# ==================== INTERFAZ GRADIO ====================
with gr.Blocks(title="Settling Interface Detection", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🔬 Settling Interface Detection

    Sube un video de sedimentación y obtén:
    - 📹 Video procesado con detección de interfaz
    - 📊 CSV con datos de altura vs tiempo
    - 📈 Gráfica de curva de sedimentación
    """)

    with gr.Row():
        with gr.Column(scale=3):
            # ENTRADAS
            ensayo_name = gr.Textbox(
                label="📝 Nombre del Ensayo",
                placeholder="Ej: Ensayo1, Prueba_Sedimentación_01",
                value="Ensayo_01",  # ← AGREGAR ESTA LÍNEA
                info="Este nombre se usará para los archivos de salida"
            )

            time_interval = gr.Dropdown(
                choices=["5", "10", "20", "30", "60"],
                value="5",
                label="⏱️ Tiempo entre frames (segundos)",
                info="Intervalo de tiempo real entre cada frame del video"
            )

            video_input = gr.File(
                label="📤 Sube tu video de sedimentación",
                file_types=["video"],
                type="filepath"
            )

            with gr.Row():
                process_btn = gr.Button(
                    "🚀 Procesar Ensayo",
                    variant="primary",
                    size="lg",
                    scale=2
                )
                reset_btn = gr.Button(
                    "🔄 Realizar Nuevo Ensayo",
                    variant="secondary",
                    size="lg",
                    scale=1
                )

        with gr.Column(scale=1):
            gr.Markdown("""
            ### ℹ️ Información:
            - Formatos: MP4, AVI, MOV

            ### 📝 Instrucciones:
            1. Ingresa nombre del ensayo
            2. Selecciona intervalo de tiempo
            3. Sube tu video
            4. Click en "Procesar"
            5. Espera los resultados
            6. Descarga archivos
            7. Click "Nuevo Ensayo" para resetear
            """)

    gr.Markdown("---")
    gr.Markdown("## 📊 Resultados")

    with gr.Row():
        with gr.Column(scale=1):
            video_output = gr.Video(
                label="📹 Video Procesado",
                autoplay=False,
                height=400
            )

        with gr.Column(scale=1):
            csv_output = gr.File(
                label="📥 Descargar CSV"
            )
            plot_output = gr.Image(
                label="📈 Curva de Sedimentación"
            )

    with gr.Row():
        results_table = gr.Dataframe(
            label="📋 Tabla de Resultados",
            interactive=False,
            max_height=300
        )

    # Conectar botón de procesar
    process_btn.click(
        fn=process_settling_video,
        inputs=[video_input, ensayo_name, time_interval],
        outputs=[video_output, csv_output, plot_output, results_table]
    )

    # Conectar botón de reset
    reset_btn.click(
        fn=reset_interface,
        inputs=None,
        outputs=[video_input, ensayo_name, time_interval, video_output, csv_output, plot_output, results_table]
    )

    gr.Markdown("""
    ---
    ### 🎓 Proyecto de Maestría en Data Science
    Universidad Yachay Tech - 2025
    """)

demo.unload(cleanup_temp_files)

if __name__ == "__main__":
    demo.launch()