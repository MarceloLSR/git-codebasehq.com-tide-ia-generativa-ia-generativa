import PyPDF2
import os
import json
from typing import List, Dict, Tuple

class PDFProcessor:
    def __init__(self):
        self.documents = {}
        self.categories = {}

    def read_pdf(self, file_path: str) -> str:
        """
        Lee un archivo PDF y extrae su contenido como texto
        """
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"Error al procesar {file_path}: {str(e)}")
            return ""

    def read_category(self, file_path: str) -> dict:
        """
        Lee las categorías del archivo JSON correspondiente
        """
        json_path = os.path.splitext(file_path)[0] + '.json'
        try:
            with open(json_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                clasificaciones = data.get('clasificaciones', {})
                tipo_recurso = clasificaciones.get('tipoRecursoEvaluacion', '')
                
                # Si tipoRecursoEvaluacion es un diccionario, intentar extraer el valor relevante
                if isinstance(tipo_recurso, dict):
                    tipo_recurso = tipo_recurso.get('nombre', '')
                    
                categories = {
                    'tipoRecursoEvaluacion': tipo_recurso,
                    'tipoActividad': clasificaciones.get('tipoActividad', ''),
                    'cursosNiveles': clasificaciones.get('cursosNiveles', []),
                    'OA_keys': [oa.get('key', '') for oa in clasificaciones.get('OA', [])]
                }
                return categories
        except Exception as e:
            print(f"Error al leer las categorías de {json_path}: {str(e)}")
            return {
                'tipoRecursoEvaluacion': '',
                'tipoActividad': '',
                'cursosNiveles': [],
                'OA_keys': []
            }

    def process_directory(self, directory: str) -> Tuple[Dict[str, str], Dict[str, Dict]]:
        """
        Procesa todos los PDFs en un directorio y sus categorías correspondientes
        """
        if not os.path.exists(directory):
            raise FileNotFoundError(f"El directorio {directory} no existe")
            
        if not os.path.isdir(directory):
            raise NotADirectoryError(f"{directory} no es un directorio")
            
        pdf_files = [f for f in os.listdir(directory) if f.endswith('.pdf')]
        
        if not pdf_files:
            raise ValueError(f"No se encontraron archivos PDF en {directory}")
            
        categories = {}
        for filename in pdf_files:
            file_path = os.path.join(directory, filename)
            # Procesar el PDF
            self.documents[filename] = self.read_pdf(file_path)
            # Leer las categorías
            doc_categories = self.read_category(file_path)
            categories[filename] = doc_categories
            print(f"Procesado: {filename}")
            print(f"Categorías:")
            print(f"- Tipo de Recurso: {doc_categories['tipoRecursoEvaluacion']}")
            print(f"- Tipo de Actividad: {doc_categories['tipoActividad']}")
            print(f"- Cursos/Niveles: {', '.join(doc_categories['cursosNiveles'])}")
            print(f"- OAs: {', '.join(doc_categories['OA_keys'])}")
            
        return self.documents, categories
