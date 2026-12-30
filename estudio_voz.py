"""Estudio de Voz: clonación y TTS para cuñas radiales y perifoneo.
Instalar:  pip install chatterbox-tts gradio
Ejecutar:  python estudio_voz.py
"""
import json, re, shutil, tempfile
from pathlib import Path

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfilt

VOCES = Path("voces")
VOCES.mkdir(exist_ok=True)
_modelo = None

# exag/cfg/temp: actuación del modelo. El resto: procesado del audio.
BASE = dict(exag=0.5, cfg=0.5, temp=0.8, vel=1.0, sat=0.0, comp=0.0,
            graves=0.0, brillo=0.0, eco=0.0, bocina=0.0)
ESTILOS = {
    "Normal": {},
    "Locutor de radio": dict(exag=0.65, cfg=0.45, vel=1.03, comp=0.8, graves=0.5, brillo=0.35),
    "Locutor de concierto": dict(exag=1.1, cfg=0.3, temp=0.9, vel=0.93, comp=0.8, brillo=0.3, eco=0.6),
    "Fuerte": dict(exag=0.9, cfg=0.35, comp=0.9, sat=0.2, brillo=0.3),
    "Agresivo": dict(exag=1.3, cfg=0.3, temp=0.95, vel=1.07, comp=0.9, sat=0.6, brillo=0.4),
    "Calmado": dict(exag=0.3, cfg=0.35, temp=0.6, vel=0.9, graves=0.2),
    "Perifoneo": dict(exag=0.85, cfg=0.35, vel=0.95, comp=1.0, sat=0.45, eco=0.3, bocina=1.0),
}


def modelo():
    global _modelo
    if _modelo is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        disp = "cuda" if torch.cuda.is_available() else "cpu"
        _modelo = ChatterboxMultilingualTTS.from_pretrained(device=disp)
    return _modelo


def ajustes(estilo, intensidad):
    """Interpola entre Normal (0 %) y el estilo completo (100 %)."""
    meta = {**BASE, **ESTILOS[estilo]}
    k = intensidad / 100
    return {n: BASE[n] + (meta[n] - BASE[n]) * k for n in BASE}


def filtro(x, sr, tipo, frec):
    return sosfilt(butter(2, frec, tipo, fs=sr, output="sos"), x)


def efectos(x, sr, a):
    if abs(a["vel"] - 1) > 0.01:
        x = librosa.effects.time_stretch(x, rate=a["vel"])
    x = filtro(x, sr, "highpass", 70)
    x = x + a["graves"] * filtro(x, sr, "lowpass", 180)
    x = x + a["brillo"] * filtro(x, sr, "bandpass", [2500, 5000])
    x = x / (np.max(np.abs(x)) + 1e-9)
    if a["comp"] > 0:  # compresor: empareja el volumen
        env = filtro(np.abs(x), sr, "lowpass", 15).clip(0.05)
        x = x * (env / 0.25) ** (-0.5 * a["comp"])
    if a["sat"] > 0:
        g = 1 + 5 * a["sat"]
        x = np.tanh(g * x) / np.tanh(g)
    if a["bocina"] > 0:  # timbre de altavoz de perifoneo
        b = filtro(x, sr, "bandpass", [450, 3800])
        x = (1 - a["bocina"]) * x + a["bocina"] * b * 1.6
    if a["eco"] > 0:
        x = np.pad(x, (0, sr))
        seco = x.copy()
        for n, t in enumerate((0.16, 0.32, 0.48), 1):
            d = int(t * sr)
            x[d:] += seco[:-d] * (0.45 * a["eco"]) ** n
    return (0.95 * x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)


def trozos(texto, maximo=250):
    """Divide por frases para que los textos largos no se degraden."""
    partes, actual = [], ""
    for frase in re.split(r"(?<=[.!?…;:])\s+", texto.strip()):
        for p in re.findall(rf".{{1,{maximo}}}(?:\s+|$)|\S+", frase):
            if actual and len(actual) + len(p) > maximo:
                partes.append(actual)
                actual = ""
            actual = f"{actual} {p.strip()}".strip()
    return partes + [actual] if actual else partes


def sintetizar(ref, texto, estilo, intensidad, estab, apego, expr):
    if not ref:
        raise gr.Error("Falta la voz: sube un audio o elige una voz guardada.")
    if not (texto or "").strip():
        raise gr.Error("Escribe el texto que quieres escuchar.")
    a = ajustes(estilo, intensidad)
    m = modelo()
    audios = []
    for t in trozos(texto):
        wav = m.generate(
            t, language_id="es", audio_prompt_path=ref,
            exaggeration=float(np.clip(a["exag"] + expr / 100, 0.25, 2)),
            cfg_weight=float(np.clip(a["cfg"] + (apego - 50) / 200, 0.2, 1)),
            temperature=float(np.clip(a["temp"] + (50 - estab) / 125, 0.3, 1.2)),
        )
        audios += [wav.squeeze().cpu().numpy(), np.zeros(int(m.sr * 0.25))]
    salida = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(salida, efectos(np.concatenate(audios), m.sr, a), m.sr)
    return salida


def clonar(audio, transcripcion, prueba):
    if not audio:
        raise gr.Error("Sube primero el audio de tu voz.")
    y, sr = librosa.load(audio, sr=24000, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    if len(y) < 5 * sr:
        raise gr.Error("El audio es muy corto. Usa entre 10 y 20 segundos de voz.")
    ref = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(ref, y / (np.max(np.abs(y)) + 1e-9) * 0.95, sr)
    return sintetizar(ref, prueba, "Normal", 0, 50, 50, 0), ref


def voces():
    return sorted(p.parent.name for p in VOCES.glob("*/referencia.wav"))


def guardar(ref, nombre, transcripcion):
    nombre = re.sub(r"[^\w\- ]", "", nombre or "").strip()
    if not ref:
        raise gr.Error("Primero genera la clonación.")
    if not nombre:
        raise gr.Error("Escribe un nombre para la voz.")
    carpeta = VOCES / nombre
    if carpeta.exists():
        raise gr.Error("Ya existe una voz con ese nombre. Usa otro.")
    carpeta.mkdir()
    shutil.copy(ref, carpeta / "referencia.wav")
    (carpeta / "datos.json").write_text(
        json.dumps({"transcripcion": transcripcion}, ensure_ascii=False), encoding="utf-8")
    gr.Info(f"Voz «{nombre}» guardada.")
    return gr.update(choices=voces(), value=nombre)


def locutar(nombre, *args):
    ref = str(VOCES / nombre / "referencia.wav") if nombre else None
    return sintetizar(ref, *args)


tema = gr.themes.Base(primary_hue="red", neutral_hue="slate",
                      font=[gr.themes.GoogleFont("Barlow"), "sans-serif"])

with gr.Blocks(theme=tema, title="Estudio de Voz") as app:
    gr.Markdown("# 🎙️ Estudio de Voz\nCuñas radiales y perifoneo con tu propia voz. "
                "Clona solo tu voz o una con permiso de su dueño.")
    referencia = gr.State()
    with gr.Tab("Clonar voz"):
        audio = gr.Audio(label="1. Audio de tu voz (10 a 20 s, sin música ni ruido)",
                         type="filepath", sources=["upload", "microphone"])
        transcripcion = gr.Textbox(label="2. Escribe lo que dice el audio", lines=3)
        prueba = gr.Textbox(label="3. Texto de prueba", lines=2,
                            value="¡Atención! Hoy, gran oferta en el centro de la ciudad.")
        b_clonar = gr.Button("4. Generar clonación", variant="primary")
        muestra = gr.Audio(label="Resultado", type="filepath")
        nombre = gr.Textbox(label="5. Nombre de la voz")
        b_guardar = gr.Button("Guardar voz")
    with gr.Tab("Crear cuña"):
        voz = gr.Dropdown(voces(), label="Voz guardada", value=None)
        texto = gr.Textbox(label="Texto de la cuña", lines=6)
        estilo = gr.Radio(list(ESTILOS), label="Carácter", value="Locutor de radio")
        intensidad = gr.Slider(0, 100, 70, step=5, label="Intensidad del carácter (%)")
        with gr.Accordion("Ajustes finos", open=False):
            estab = gr.Slider(0, 100, 50, step=5, label="Estabilidad")
            apego = gr.Slider(0, 100, 50, step=5, label="Apego a la referencia")
            expr = gr.Slider(0, 50, 0, step=5, label="Exageración de estilo extra")
        b_cuna = gr.Button("Generar cuña", variant="primary")
        cuna = gr.Audio(label="Cuña lista para descargar", type="filepath")

    b_clonar.click(clonar, [audio, transcripcion, prueba], [muestra, referencia])
    audio.change(lambda: None, None, referencia)
    b_guardar.click(guardar, [referencia, nombre, transcripcion], voz)
    b_cuna.click(locutar, [voz, texto, estilo, intensidad, estab, apego, expr], cuna)

if __name__ == "__main__":
    app.launch(inbrowser=True)
