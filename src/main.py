from pdf_processor import PDFProcessor
from document_classifier import DocumentClassifier
import os
from dotenv import load_dotenv

def get_model_info(classifier):
    """
    Obtiene información detallada sobre los parámetros del modelo
    """
    print("\n" + "="*50)
    print("INFORMACIÓN DETALLADA DEL MODELO")
    print("="*50)
    
    total_support_vectors = 0
    
    for category_type, model in classifier.models.items():
        print(f"\n{category_type.upper()}:")
        print("-" * 30)
        
        model_type = type(model).__name__
        print(f"Tipo de modelo: {model_type}")
        
        if hasattr(model, 'coef_'):
            # Para modelos lineales como LogisticRegression
            coef_shape = model.coef_.shape
            n_features = coef_shape[1] if len(coef_shape) > 1 else len(model.coef_)
            n_classes = coef_shape[0] if len(coef_shape) > 1 else 1
            
            # Contar parámetros
            weight_params = n_features * n_classes
            bias_params = n_classes if hasattr(model, 'intercept_') and model.intercept_ is not None else 0
            model_params = weight_params + bias_params
            
            print(f"Dimensiones de coeficientes: {coef_shape}")
            print(f"Número de características: {n_features}")
            print(f"Número de clases: {n_classes}")
            print(f"Parámetros de peso: {weight_params}")
            print(f"Parámetros de sesgo: {bias_params}")
            print(f"Total parámetros: {model_params}")
            
        elif hasattr(model, 'support_vectors_'):
            # Para modelos SVM
            if hasattr(model, 'n_support_'):
                n_support_per_class = model.n_support_
                total_support = sum(n_support_per_class)
                print(f"Vectores de soporte por clase: {n_support_per_class}")
                print(f"Total vectores de soporte: {total_support}")
                total_support_vectors += total_support
            
            if hasattr(model, 'classes_'):
                print(f"Número de clases: {len(model.classes_)}")
                print(f"Clases: {list(model.classes_)}")
            
            if hasattr(model, 'support_vectors_'):
                print(f"Dimensión de vectores de soporte: {model.support_vectors_.shape}")
            
            # Parámetros del modelo SVM
            print(f"Kernel: {model.kernel}")
            print(f"C (regularización): {model.C}")
            print(f"Gamma: {model.gamma}")
            
            # Los parámetros efectivos en SVM son los vectores de soporte
            # y sus coeficientes duales
            if hasattr(model, 'dual_coef_'):
                print(f"Coeficientes duales: {model.dual_coef_.shape}")
                
        elif hasattr(model, 'n_estimators'):
            # Para modelos de ensemble como RandomForest
            print(f"Número de estimadores: {model.n_estimators}")
            if hasattr(model, 'feature_importances_'):
                print(f"Número de características: {len(model.feature_importances_)}")
    
    print(f"\n{'='*50}")
    if total_support_vectors > 0:
        print(f"TOTAL DE VECTORES DE SOPORTE: {total_support_vectors:,}")
        print("Nota: SVM no tiene 'parámetros entrenables' tradicionales.")
        print("Su complejidad se mide por el número de vectores de soporte.")
    else:
        print("No se pudieron determinar los parámetros del modelo.")
    print(f"{'='*50}")
    
    # Información del vectorizador
    for category_type, vectorizer in classifier.vectorizers.items():
        if hasattr(vectorizer, 'vocabulary_'):
            vocab_size = len(vectorizer.vocabulary_)
            print(f"\nVocabulario TF-IDF para {category_type}: {vocab_size:,} términos únicos")
    
    # Mostrar algunos términos del vocabulario del primer vectorizador
    first_vectorizer = list(classifier.vectorizers.values())[0]
    if hasattr(first_vectorizer, 'vocabulary_'):
        vocab_sample = list(first_vectorizer.vocabulary_.keys())[:10]
        print(f"Muestra del vocabulario: {vocab_sample}")

def main():
    # Cargar variables de entorno
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))
    pdf_path = os.getenv('TRAINING_PATH')
    
    if not pdf_path:
        raise ValueError("La variable de entorno TRAINING_PATH no está configurada en el archivo .env")

    # Convertir ruta relativa a absoluta si es necesario
    if not os.path.isabs(pdf_path):
        pdf_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), pdf_path))
    
    print(f"Buscando documentos en: {pdf_path}")
    
    # Inicializar el procesador de PDFs
    processor = PDFProcessor()
    
    # Usar el directorio especificado en la variable de entorno
    train_dir = pdf_path
    
    # Procesar los documentos y obtener sus categorías
    documents, categories = processor.process_directory(train_dir)
    
    # Mostrar resumen de las categorías encontradas
    print("\nResumen de categorías encontradas:")
    
    # Analizar cada tipo de categoría
    for category_type in ['tipoRecursoEvaluacion', 'tipoActividad', 'cursosNiveles', 'OA_keys']:
        print(f"\n{category_type}:")
        category_values = set()
        
        for doc_categories in categories.values():
            if isinstance(doc_categories[category_type], list):
                category_values.update(doc_categories[category_type])
            else:
                value = doc_categories[category_type]
                if value and not isinstance(value, dict):  # solo agregar si no está vacío y no es un diccionario
                    category_values.add(value)
        
        for value in category_values:
            count = sum(1 for doc_cats in categories.values() 
                       if (value in doc_cats[category_type] 
                           if isinstance(doc_cats[category_type], list) 
                           else value == doc_cats[category_type]))
            print(f"- {value}: {count} documentos")
    
    # Inicializar y entrenar el clasificador
    print("\nIniciando entrenamiento del modelo...")
    classifier = DocumentClassifier()
    prepared_data = classifier.prepare_data(documents, categories)
    test_results = classifier.train(prepared_data)
    
    # Guardar el modelo entrenado
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models/document_classifier.joblib')
    classifier.save_model(model_path)
    print(f"\nModelo guardado en: {model_path}")
    
    # Mostrar información detallada sobre los parámetros del modelo
    get_model_info(classifier)
    
    # Ejemplo de cómo clasificar un nuevo documento
    print("\nEjemplo de clasificación (usando el primer documento del conjunto de entrenamiento):")
    first_doc = list(documents.values())[0]
    predictions = classifier.predict(first_doc)
    print("\nPredicciones para el documento:")
    for category_type, prediction in predictions.items():
        print(f"{category_type}: {prediction}")

if __name__ == "__main__":
    main()
