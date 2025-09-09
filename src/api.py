from flask import Flask, request, jsonify, render_template
import joblib
import os
from document_classifier import DocumentClassifier
import requests
import traceback

app = Flask(__name__, template_folder='../templates')

# Cargar modelo al iniciar la aplicación
def load_model():
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models/document_classifier.joblib')
    classifier_data = joblib.load(model_path)
    
    classifier = DocumentClassifier()
    classifier.vectorizers = classifier_data['vectorizers']
    classifier.models = classifier_data['models']
    return classifier

# Inicializar clasificador
classifier = load_model()

def get_ollama_explanation(text, classifications):
    """Obtiene explicación usando Ollama"""
    prompt = f"""Analiza el siguiente documento educativo y sus clasificaciones:

Documento:
{text[:500]}...

Clasificaciones:
- Tipo de Recurso: {classifications['tipoRecursoEvaluacion']}
- Tipo de Actividad: {classifications['tipoActividad']}
- Nivel: {classifications['cursosNiveles']}
- Objetivo de Aprendizaje: {classifications['OA_keys']}

Proporciona una explicación breve y sugerencias de uso."""

    try:
        response = requests.post('http://localhost:11434/api/generate',
                               json={
                                   "model": "mistral",
                                   "prompt": prompt,
                                   "stream": False
                               }, timeout=30)
        if response.status_code == 200:
            return response.json()['response']
        else:
            return "No se pudo obtener explicación de Ollama."
    except Exception as e:
        return f"Error conectando con Ollama: {str(e)}"

@app.route('/', methods=['GET'])
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    """Endpoint de salud"""
    return jsonify({"status": "ok", "message": "API funcionando correctamente"})

@app.route('/classify', methods=['POST'])
def classify_document():
    """Clasificar documento"""
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Se requiere el campo 'text'"}), 400
        
        text = data['text']
        include_explanation = data.get('explanation', False)
        
        # Clasificar documento
        classifications = classifier.predict(text)
        
        result = {
            "classifications": classifications,
            "success": True
        }
        
        # Agregar explicación si se solicita
        if include_explanation:
            explanation = get_ollama_explanation(text, classifications)
            result["explanation"] = explanation
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False,
            "traceback": traceback.format_exc()
        }), 500

@app.route('/classify-file', methods=['POST'])
def classify_file():
    """Clasificar archivo subido"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No se encontró archivo"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No se seleccionó archivo"}), 400
        
        # Leer contenido del archivo
        content = file.read().decode('utf-8')
        include_explanation = request.form.get('explanation', 'false').lower() == 'true'
        
        # Clasificar
        classifications = classifier.predict(content)
        
        result = {
            "classifications": classifications,
            "filename": file.filename,
            "success": True
        }
        
        if include_explanation:
            explanation = get_ollama_explanation(content, classifications)
            result["explanation"] = explanation
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False,
            "traceback": traceback.format_exc()
        }), 500

@app.route('/models/info', methods=['GET'])
def model_info():
    """Información del modelo"""
    try:
        return jsonify({
            "model_loaded": True,
            "categories": {
                "tipoRecursoEvaluacion": "Tipo de recurso educativo",
                "tipoActividad": "Tipo de actividad",
                "cursosNiveles": "Nivel educativo",
                "OA_keys": "Objetivos de aprendizaje"
            },
            "ollama_available": check_ollama_connection()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def check_ollama_connection():
    """Verificar conexión con Ollama"""
    try:
        response = requests.get('http://localhost:11434/api/tags', timeout=5)
        return response.status_code == 200
    except:
        return False

if __name__ == '__main__':
    print("Iniciando API del Clasificador de Documentos...")
    print("Endpoints disponibles:")
    print("- GET  /health - Estado de la API")
    print("- POST /classify - Clasificar texto")
    print("- POST /classify-file - Clasificar archivo")
    print("- GET  /models/info - Información del modelo")
    print("\nServidor corriendo en: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
