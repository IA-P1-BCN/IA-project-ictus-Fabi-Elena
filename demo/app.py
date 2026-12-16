"""Demo educativa de clasificación con el mismo servicio de inferencia que la API."""

import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from pydantic import ValidationError
import streamlit as st

from api.schemas import PatientInput
from api.service import predict_patient
from src.inference import BundlePredictor, ModelLoadError

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Ictus · demo educativa", page_icon="🧠", layout="centered")
st.title("Ictus · demo educativa")
st.write("Explora cómo clasifica el modelo un perfil ficticio a partir de datos históricos.")
st.warning("No es diagnóstico ni estimación de riesgo futuro. Utiliza únicamente datos ficticios.")


@st.cache_resource
def load_predictor(path, manifest_mtime):
    return BundlePredictor(Path(path))


model_dir = Path(os.getenv("MODEL_DIR", "modelos/selected"))
if not model_dir.is_absolute():
    model_dir = ROOT / model_dir
try:
    predictor = load_predictor(str(model_dir), (model_dir / "config.json").stat().st_mtime_ns)
except (ModelLoadError, OSError):
    st.error("Modelo no disponible. Instala el paquete de deploy/ según el README y recarga la demo.")
    st.stop()

database_setting = os.getenv("PREDICTIONS_DB", "data/predictions.sqlite")
database = Path(database_setting) if database_setting else None
if database and not database.is_absolute():
    database = ROOT / database
if database:
    st.caption("Al pulsar Clasificar, este perfil ficticio y el resultado se guardan en la base de datos local de la demo.")

with st.form("patient"):
    left, right = st.columns(2)
    with left:
        gender = st.selectbox("Género registrado", ["Female", "Male", "Other"], format_func=lambda value: {"Female": "Femenino", "Male": "Masculino", "Other": "Otro"}[value])
        age = st.number_input("Edad (años)", 0.0, 120.0, 65.0)
        hypertension = st.checkbox("Hipertensión registrada", value=True)
        heart_disease = st.checkbox("Enfermedad cardiaca registrada")
        ever_married = st.selectbox("Matrimonio registrado", ["Yes", "No"], format_func=lambda value: "Sí" if value == "Yes" else "No")
    with right:
        work_type = st.selectbox("Tipo de trabajo", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
                                 format_func=lambda value: {"Private": "Sector privado", "Self-employed": "Cuenta propia", "Govt_job": "Sector público", "children": "Menor", "Never_worked": "Nunca ha trabajado"}[value])
        residence = st.selectbox("Residencia", ["Urban", "Rural"], format_func=lambda value: "Urbana" if value == "Urban" else "Rural")
        glucose = st.number_input("Glucosa media", 1.0, 1000.0, 140.0)
        bmi = st.number_input("IMC", 1.0, 100.0, 28.0)
        bmi_unknown = st.checkbox("IMC desconocido")
        smoking = st.selectbox("Tabaquismo", ["never smoked", "formerly smoked", "smokes", "Unknown"],
                               format_func=lambda value: {"never smoked": "Nunca ha fumado", "formerly smoked": "Exfumador", "smokes": "Fuma", "Unknown": "Desconocido"}[value])
    submitted = st.form_submit_button("Clasificar perfil ficticio", type="primary")

if submitted:
    try:
        patient = PatientInput(gender=gender, age=age, hypertension=int(hypertension), heart_disease=int(heart_disease),
                               ever_married=ever_married, work_type=work_type, Residence_type=residence,
                               avg_glucose_level=glucose, bmi=None if bmi_unknown else bmi, smoking_status=smoking)
        result = predict_patient(predictor, patient, database)
        st.subheader("Resultado del modelo")
        st.write("Clase 1 · ictus registrado" if result.prediction else "Clase 0 · sin ictus registrado")
        st.metric("Puntuación del modelo para la clase 1", f"{result.probability:.1%}")
        st.caption(f"Umbral de clasificación del {result.threshold:.1%} · Modelo {result.model} · Versión {result.model_version}")
        st.caption("La puntuación no es una probabilidad clínica calibrada ni una estimación del riesgo futuro.")
    except ValidationError as exc:
        st.error(f"Revisa los datos del formulario: {exc}")
    except (sqlite3.Error, OSError):
        st.error("No se pudo guardar el resultado. Revisa la base de datos local antes de repetir la demo.")
