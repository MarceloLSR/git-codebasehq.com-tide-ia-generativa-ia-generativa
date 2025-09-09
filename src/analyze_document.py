import joblib
import os
import json
from document_classifier import DocumentClassifier
import requests
import argparse
import textwrap

class DocumentAnalyzer:
    def __init__(self):
        # Cargar el modelo de clasificación
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models/document_classifier.joblib')
        classifier_data = joblib.load(model_path)

        # Inicializar el clasificador
        self.classifier = DocumentClassifier()
        self.classifier.vectorizers = classifier_data['vectorizers']
        self.classifier.models = classifier_data['models']

    def classify_document(self, text):
        """Clasifica el documento usando nuestro modelo entrenado"""
        try:
            predictions = self.classifier.predict(text)
            return predictions
        except Exception as e:
            print(f"Error al clasificar el documento: {str(e)}")
            return None

    def get_ollama_explanation(self, text, classifications):
        """Obtiene una explicación detallada usando Ollama"""
        prompt = f"""Analiza el siguiente documento educativo y sus clasificaciones:

Documento:
{text}

Clasificaciones detectadas:
- Tipo de Recurso: {classifications['tipoRecursoEvaluacion']}
- Tipo de Actividad: {classifications['tipoActividad']}
- Nivel: {classifications['cursosNiveles']}
- Objetivo de Aprendizaje: {classifications['OA_keys']}

Por favor, proporciona:
1. Una explicación de por qué estas clasificaciones son apropiadas
2. Sugerencias sobre cómo este recurso podría ser utilizado en el aula
3. Posibles adaptaciones para otros niveles educativos
"""
        try:
            response = requests.post('http://localhost:11434/api/generate',
                                  json={
                                      "model": "mistral",
                                      "prompt": prompt,
                                      "stream": False
                                  })
            if response.status_code == 200:
                return response.json()['response']
            else:
                return "No se pudo obtener una explicación detallada."
        except Exception as e:
            return f"Error al conectar con Ollama: {str(e)}"

    def analyze_document(self, text):
        """Analiza un documento combinando clasificación y explicación"""
        print("\n=== Análisis de Documento ===\n")
        
        # Clasificar el documento
        classifications = self.classify_document(text)
        if not classifications:
            return
        
        # Mostrar clasificaciones
        print("Clasificaciones detectadas:")
        print(f"- Tipo de Recurso: {classifications['tipoRecursoEvaluacion']}")
        print(f"- Tipo de Actividad: {classifications['tipoActividad']}")
        print(f"- Nivel: {classifications['cursosNiveles']}")
        print(f"- Objetivo de Aprendizaje: {classifications['OA_keys']}")
        
        # Obtener y mostrar explicación
        print("\nAnálisis detallado:")
        explanation = self.get_ollama_explanation(text, classifications)
        print(textwrap.fill(explanation, width=80))

def main():
    parser = argparse.ArgumentParser(description='Analizar documentos educativos')
    parser.add_argument('--text', type=str, help='Texto del documento a analizar')
    parser.add_argument('--file', type=str, help='Ruta al archivo de texto a analizar')
    
    args = parser.parse_args()
    
    if not args.text and not args.file:
        print("Debe proporcionar texto para analizar usando --text o --file")
        return
    
    analyzer = DocumentAnalyzer()
    
    if args.file:
        try:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()
        except Exception as e:
            print(f"Error al leer el archivo: {str(e)}")
            return
    else:
        text = args.text
    
    analyzer.analyze_document(text)

if __name__ == "__main__":
    main()
