from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import joblib
import numpy as np

class DocumentClassifier:
    def __init__(self):
        # Vectorizadores mejorados con más características
        self.vectorizers = {
            'tipoRecursoEvaluacion': TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 3),  # Incluir uni, bi y trigramas
                stop_words=None,
                lowercase=True,
                min_df=1,  # Reducir para datasets pequeños
                max_df=0.95
            ),
            'tipoActividad': TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 3),
                stop_words=None,
                lowercase=True,
                min_df=1,
                max_df=0.95
            ),
            'cursosNiveles': TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 2),
                stop_words=None,
                lowercase=True,
                min_df=1,
                max_df=0.95
            ),
            'OA_keys': TfidfVectorizer(
                max_features=2000,
                ngram_range=(1, 2),
                stop_words=None,
                lowercase=True,
                min_df=1,
                max_df=0.95
            )
        }
        # Modelos mejorados con mejores parámetros
        self.models = {
            'tipoRecursoEvaluacion': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True),
            'tipoActividad': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True),
            'cursosNiveles': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, decision_function_shape='ovr'),
            'OA_keys': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, decision_function_shape='ovr')
        }

    def prepare_data(self, documents: dict, categories: dict):
        """
        Prepara los datos para el entrenamiento con mejoras en el manejo de categorías
        """
        texts = list(documents.values())
        prepared_data = {}
        
        # Preparar datos para cada categoría
        for category_type in self.vectorizers.keys():
            if category_type in ['cursosNiveles', 'OA_keys']:
                # Para listas, creamos un conjunto de todas las posibles etiquetas
                all_labels = set()
                for doc_cats in categories.values():
                    if doc_cats[category_type]:  # Solo si no está vacío
                        all_labels.update(doc_cats[category_type])
                
                # Crear etiquetas para cada documento
                labels = []
                for doc_cats in categories.values():
                    doc_labels = doc_cats[category_type]
                    if doc_labels:
                        # Para documentos con múltiples etiquetas, usamos la primera
                        labels.append(doc_labels[0])
                    else:
                        labels.append('unknown')
            else:
                # Para categorías simples, manejar valores vacíos
                labels = []
                for doc_cats in categories.values():
                    value = doc_cats[category_type]
                    if value and value.strip():  # Si no está vacío
                        labels.append(value)
                    else:
                        labels.append('unknown')
            
            # Solo entrenar si tenemos al menos 2 categorías diferentes
            unique_labels = set(labels)
            if len(unique_labels) >= 2:
                X = self.vectorizers[category_type].fit_transform(texts)
                prepared_data[category_type] = (X, labels)
            else:
                print(f"Advertencia: {category_type} tiene muy pocas categorías únicas ({len(unique_labels)}). Saltando entrenamiento.")
        
        return prepared_data

    def train(self, prepared_data):
        """
        Entrena los modelos de clasificación para cada categoría con mejoras
        """
        from sklearn.utils.class_weight import compute_class_weight
        results = {}
        
        for category_type, (X, y) in prepared_data.items():
            print(f"\nEntrenando modelo para {category_type}")
            
            # Calcular pesos de clase para manejar desbalance
            try:
                unique_classes = np.unique(y)
                class_weights = compute_class_weight('balanced', classes=unique_classes, y=y)
                class_weight_dict = dict(zip(unique_classes, class_weights))
                
                # Actualizar el modelo con pesos balanceados
                self.models[category_type].set_params(class_weight=class_weight_dict)
            except Exception as e:
                print(f"No se pudieron calcular pesos balanceados para {category_type}: {e}")
            
            # Si tenemos pocos datos, usar validación menos estricta
            if len(y) < 10:
                print(f"Dataset pequeño para {category_type} ({len(y)} muestras). Entrenando con todos los datos.")
                self.models[category_type].fit(X, y)
                
                # Evaluar en el conjunto completo
                y_pred = self.models[category_type].predict(X)
                print(f"Accuracy en conjunto completo: {np.mean(y_pred == y):.2f}")
                results[category_type] = (X, y)
            else:
                # Usar train-test split normal
                try:
                    # Intentar estratificación solo si es posible
                    from collections import Counter
                    class_counts = Counter(y)
                    min_count = min(class_counts.values())
                    
                    if min_count >= 2:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, random_state=42, stratify=y
                        )
                    else:
                        # Sin estratificación si hay clases con muy pocos ejemplos
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, random_state=42
                        )
                except Exception as e:
                    print(f"Error en train_test_split para {category_type}: {e}")
                    # Entrenar con todos los datos si hay problemas
                    X_train, X_test, y_train, y_test = X, X, y, y
                
                self.models[category_type].fit(X_train, y_train)
                
                # Evaluación del modelo
                y_pred = self.models[category_type].predict(X_test)
                print(f"Reporte de clasificación para {category_type}:")
                print(classification_report(y_test, y_pred, zero_division=0))
                
                results[category_type] = (X_test, y_test)
        
        return results

    def predict(self, text: str) -> dict:
        """
        Realiza predicciones para todas las categorías sobre un nuevo documento con probabilidades
        """
        predictions = {}
        probabilities = {}
        
        for category_type, vectorizer in self.vectorizers.items():
            if category_type in self.models:
                try:
                    X = vectorizer.transform([text])
                    prediction = self.models[category_type].predict(X)[0]
                    
                    # Obtener probabilidades si están disponibles
                    try:
                        proba = self.models[category_type].predict_proba(X)[0]
                        classes = self.models[category_type].classes_
                        prob_dict = dict(zip(classes, proba))
                        probabilities[category_type] = prob_dict
                        
                        # Si la probabilidad más alta es baja, marcar como incierto
                        max_prob = max(proba)
                        if max_prob < 0.6:  # Umbral de confianza
                            prediction = f"{prediction} (confianza: {max_prob:.2f})"
                        
                    except Exception as e:
                        probabilities[category_type] = {"error": str(e)}
                    
                    predictions[category_type] = prediction
                    
                except Exception as e:
                    predictions[category_type] = f"Error: {str(e)}"
        
        return predictions

    def save_model(self, path: str):
        """
        Guarda los modelos entrenados
        """
        joblib.dump({
            'vectorizers': self.vectorizers,
            'models': self.models
        }, path)
