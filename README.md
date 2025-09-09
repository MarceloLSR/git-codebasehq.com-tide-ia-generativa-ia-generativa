# 📚 Clasificador de Documentos Educativos con IA

Un prototipo de modelo de inteligencia artificial entrenado para clasificar documentos educativos PDF utilizando etiquetas predefinidas. El sistema emplea técnicas de Machine Learning para categorizar automáticamente documentos según múltiples criterios educativos (especificados en un fichero JSON).

## 🎯 Descripción del Proyecto

Este clasificador utiliza **Support Vector Machines (SVM)** con vectorización **TF-IDF** para clasificar documentos educativos en cuatro categorías principales:

- **Tipo de Recurso de Evaluación**: Clasifica el tipo de evaluación del documento
- **Tipo de Actividad**: Identifica el tipo de actividad educativa
- **Cursos/Niveles**: Determina los niveles educativos aplicables
- **Objetivos de Aprendizaje (OA)**: Identifica las claves de objetivos de aprendizaje

## 🏗️ Arquitectura del Sistema

```
📦 DOCS-CLASIFIC-IA-MODEL/
├── 📁 data/
│   └── 📁 training/          # Datos de entrenamiento (PDFs + JSONs, valor varible de entorno TRAINING_PATH)
├── 📁 models/
│   └── document_classifier.joblib  # Modelo entrenado
├── 📁 src/
│   ├── main.py              # Punto de entrada principal
│   ├── document_classifier.py  # Lógica del clasificador
│   ├── pdf_processor.py     # Procesamiento de PDFs
│   ├── ollama_classifier.py # Integración con Ollama
│   ├── analyze_document.py  # Análisis de documentos
│   └── api.py              # API REST (en desarrollo)
├── 📁 ollama-model/
│   └── Modelfile           # Configuración para Ollama
├── Modelfile               # Configuración principal
├── setup_ollama_model.bat  # Script de configuración local para ollama
└── test_document.txt       # Documento de prueba, para probar el modelo entrenado
```

## 🔧 Características Técnicas

### Algoritmos Utilizados
- **Vectorización**: TF-IDF con n-gramas (1-3 para algunos tipos)
- **Clasificación**: Support Vector Machines (SVM) con kernel RBF
- **Balanceo**: Pesos de clase automáticos para datasets desbalanceados
- **Evaluación**: Métricas de precisión, recall y F1-score

### Parámetros del Modelo
- **Características máximas**: 2,000 por vectorizador
- **N-gramas**: 1-3 (según la categoría)
- **Kernel SVM**: RBF con parámetros optimizados
- **Regularización**: C=1.0, gamma='scale'

## 📋 Requisitos

### Dependencias de Python
```txt
scikit-learn>=1.3.0
PyPDF2>=3.0.0
joblib>=1.3.0
numpy>=1.24.0
python-dotenv>=1.0.0
```

### Instalación
```bash
pip install scikit-learn PyPDF2 joblib numpy python-dotenv
```

## 🚀 Uso del Sistema

### 1. Preparación de Datos
Coloque sus documentos PDF y sus archivos JSON de etiquetas correspondientes en `data/training/`:

```
data/training/
├── documento1.pdf
├── documento1.json
├── documento2.pdf
├── documento2.json
└── ...
```

**Formato de archivo JSON de etiquetas:**
```json
{
  "clasificaciones": {
    "tipoRecursoEvaluacion": "Prueba",
    "tipoActividad": "Evaluación formativa",
    "cursosNiveles": ["6° básico", "7° básico"],
    "OA": [
      {"key": "MA06_OA01"},
      {"key": "MA06_OA02"}
    ]
  }
}
```

### 2. Configuración del Entorno
Cree un archivo `.env` en la raíz del proyecto:
```env
TRAINING_PATH=data/training
```

### 3. Entrenamiento del Modelo
```bash
cd src
python main.py
```

### 4. Clasificación de Nuevos Documentos

#### Opción A: Usando el clasificador directamente
```python
from document_classifier import DocumentClassifier
import joblib

# Cargar modelo entrenado
classifier_data = joblib.load('models/document_classifier.joblib')
classifier = DocumentClassifier()
classifier.vectorizers = classifier_data['vectorizers']
classifier.models = classifier_data['models']

# Clasificar texto
predictions = classifier.predict("Texto del documento a clasificar")
print(predictions)
```

#### Opción B: Usando la integración con Ollama
```bash
echo "Texto del documento" | python src/ollama_classifier.py
```

## 📊 Información del Modelo

El sistema proporciona información detallada sobre los modelos entrenados:

- **Vectores de soporte**: Número de vectores de soporte por categoría
- **Dimensiones del vocabulario**: Tamaño del vocabulario TF-IDF
- **Parámetros del modelo**: Configuración de hiperparámetros
- **Métricas de evaluación**: Precision, Recall, F1-score por categoría

### Ejemplo de Salida
```
INFORMACIÓN DETALLADA DEL MODELO
==================================================

TIPORECURSOEVALUACION:
------------------------------
Tipo de modelo: SVC
Vectores de soporte por clase: [15, 12, 8]
Total vectores de soporte: 35
Número de clases: 3
Kernel: rbf
C (regularización): 1.0
Gamma: scale

Vocabulario TF-IDF para tipoRecursoEvaluacion: 1,847 términos únicos
```

## 🔧 Configuración Avanzada

### Parámetros del Vectorizador TF-IDF
```python
TfidfVectorizer(
    max_features=2000,      # Máximo número de características
    ngram_range=(1, 3),     # Rango de n-gramas
    min_df=1,               # Frecuencia mínima de documento
    max_df=0.95,            # Frecuencia máxima de documento
    lowercase=True          # Convertir a minúsculas
)
```

### Parámetros del Clasificador SVM
```python
SVC(
    kernel='rbf',           # Kernel de función de base radial
    C=1.0,                  # Parámetro de regularización
    gamma='scale',          # Coeficiente del kernel
    probability=True,       # Habilitar probabilidades
    class_weight='balanced' # Balanceo automático de clases
)
```

## 🧪 Validación del Modelo

El sistema incluye:
- **División train-test**: 80/20 por defecto
- **Estratificación**: Mantiene proporciones de clase
- **Validación cruzada**: Para datasets pequeños
- **Métricas detalladas**: Classification report por categoría
- **Manejo de confianza**: Umbral de confianza para predicciones

## 🔮 Integración con Ollama

El proyecto incluye integración con Ollama para casos de uso avanzados:

1. **Configuración**: Use `setup_ollama_model.bat`
2. **Modelfile**: Configuración en `Modelfile` y `ollama-model/Modelfile`
3. **Clasificador**: Script `ollama_classifier.py` para integración

## 📈 Optimizaciones Implementadas

- **Balanceo de clases**: Manejo automático de datasets desbalanceados
- **Validación robusta**: Manejo de casos edge para datasets pequeños
- **Extracción de características**: N-gramas optimizados por categoría
- **Gestión de memoria**: Vectorización eficiente
- **Manejo de errores**: Validación y recuperación robusta

## 🐛 Solución de Problemas

### Errores Comunes

1. **"No se encontraron archivos PDF"**
   - Verifique que los PDFs estén en `data/training/`
   - Confirme la variable `TRAINING_PATH` en `.env`

2. **"Muy pocas categorías únicas"**
   - Asegúrese de tener al menos 2 clases por categoría
   - Verifique la calidad de las etiquetas JSON

3. **"Error al procesar PDF"**
   - Verifique que los PDFs no estén corruptos
   - Confirme permisos de lectura

## 📝 Notas de Desarrollo

- **Estado actual**: Prototipo funcional
- **API REST**: En desarrollo (`api.py`)
- **Escalabilidad**: Optimizado para datasets pequeños-medianos
- **Extensibilidad**: Arquitectura modular para nuevas categorías

## 🤝 Contribución

Para contribuir al proyecto:
1. Agregue nuevas categorías en `document_classifier.py`
2. Implemente nuevos algoritmos de clasificación
3. Mejore el procesamiento de PDFs
4. Desarrolle la API REST

## Probar el modelo clasificador entrenado
1. Modifica el contenido de test_document.txt con un contenido semenjante a alguno de los documentos con que se entrenó el modelo.
2. Ejecuta el comando:  python src/analyze_document.py --file test_document.txt

## 📄 Licencia

MIT License - Ver archivo LICENSE para más detalles.

---

**Desarrollado para la clasificación inteligente de documentos educativos**
**Fácilmente adaptable para otro tipo de documentos modificando la estructura JSON**
**Adapatando el código puede "definirse" nuevas categórias extraídas del texto del documento**
