#!/usr/bin/env python3
import sys
import json
import joblib
from document_classifier import DocumentClassifier
import os

def classify_document(text):
    try:
        # Cargar el modelo
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models/document_classifier.joblib')
        classifier_data = joblib.load(model_path)

        # Inicializar el clasificador
        classifier = DocumentClassifier()
        classifier.vectorizers = classifier_data['vectorizers']
        classifier.models = classifier_data['models']

        # Realizar la predicción
        predictions = classifier.predict(text)
        
        # Formatear la respuesta
        return {
            "tipoRecursoEvaluacion": predictions['tipoRecursoEvaluacion'],
            "tipoActividad": predictions['tipoActividad'],
            "cursosNiveles": predictions['cursosNiveles'],
            "OA_keys": predictions['OA_keys']
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Leer el texto desde stdin
    input_text = sys.stdin.read().strip()
    
    # Realizar la clasificación
    result = classify_document(input_text)
    
    # Imprimir el resultado como JSON
    print(json.dumps(result))
