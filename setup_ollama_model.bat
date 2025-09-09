@echo off
echo Configurando el modelo para Ollama...

REM Crear directorios necesarios
mkdir "%USERPROFILE%\.ollama\custom\doc-classifier\models"
mkdir "%USERPROFILE%\.ollama\custom\doc-classifier\src"

REM Copiar archivos necesarios
copy "models\document_classifier.joblib" "%USERPROFILE%\.ollama\custom\doc-classifier\models\"
copy "src\document_classifier.py" "%USERPROFILE%\.ollama\custom\doc-classifier\src\"

copy "src\ollama_classifier.py" "%USERPROFILE%\.ollama\custom\doc-classifier\src\"
copy "ollama-model\Modelfile" "%USERPROFILE%\.ollama\custom\doc-classifier\" /Y

REM Crear el Modelfile
echo FROM mistral:latest > ollama-model\Modelfile
echo. >> ollama-model\Modelfile
echo SYSTEM "You are an AI assistant specialized in classifying educational documents. Use the Python classifier to analyze documents." >> ollama-model\Modelfile
echo. >> ollama-model\Modelfile
echo MESSAGE "To classify a document, simply share the text and I will analyze it using our specialized classifier." >> ollama-model\Modelfile

REM Crear el modelo en Ollama
ollama create doc-classifier -f ollama-model\Modelfile

echo Configuración completada.
echo Puedes usar el modelo con: ollama run doc-classifier
