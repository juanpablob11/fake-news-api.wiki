# Introducción
La divulgación de noticias falsas sobre política a nivel nacional e internacional es una amenaza que puede impactar la gobernabilidad de países y la seguridad global. A nivel  interno de un país puede generar polarización y manipulación de la opinión pública debilitando la confianza en instituciones democráticas. Esto puede llevar a influir en elecciones, justificar medidas impopulares entre otras consecuencias. A nivel internacional, estas noticias pueden generar tensiones diplomáticas, influir en decisiones de política exterior y ser usadas en campañas de desestabilización por parte de gobiernos o grupos específicos. Esta reflexión motivó a un grupo de académicos a recolectar y generar noticias con el fin de utilizar aprendizaje automático para facilitar la detección de noticias falsas.

**Esta etapa se enfoca en el desarrollo de la aplicación para un usuario final y en garantizar que la solución analítica que incluye la construcción del modelo analítico funciona en diferentes momentos del tiempo con nuevos conjuntos de datos.**

***

# Automatización del proceso de preparación de datos y documentación

El pipeline asociado para entrenar el modelo se encuentra en el archivo `train_pipeline.py`. Este archivo es un script diseñado para entrenar un modelo de clasificación de noticias, que predice si una noticia es "verdadera" o "falsa" basándose en su título y descripción. Utiliza el Random Forest Classifier de Scikit-learn para la clasificación y un conjunto de datos de noticias para entrenar el modelo. 

## Descripción general 
El pipeline realiza las siguientes tareas:
1. Carga y prepara los datos.
2. Realiza una limpieza y preprocesamiento de los datos.
3. Divide los datos en conjuntos de entrenamiento y prueba.
4. Crea un pipeline para transformar los datos de texto y entrenar un modelo de clasificación.
5. Entrena el modelo utilizando un **Random Forest Classifier**.
6. Guarda tanto el modelo entrenado como el dataset utilizado para futuros reentrenamientos.

## Características principales
1. **Carga de datos:**
   - El archivo comienza cargando un dataset CSV llamado `Noticias_Falsas_Extendidas_50-50.csv` que contiene noticias etiquetadas como "verdaderas" o "falsas".
   - Se eliminan las filas con valores faltantes en las columnas `Titulo` y `Descripcion` y también se eliminan los duplicados exactos.

2. **Eliminación de duplicados parciales:**
   - El script identifica y elimina noticias duplicadas que tienen el mismo título y descripción pero etiquetas diferentes (verdadero/falso), lo cual podría generar sesgos en el entrenamiento del modelo.

3. **Selección de datos para testeo externo:**
   - El script selecciona **4000 noticias falsas** (`Label == 0`) y **4000 noticias verdaderas** (`Label == 1`) al azar para crear un conjunto de datos de **evaluación externa**.
   - Este conjunto de datos se guarda en un archivo CSV llamado `test_dataset.csv` para ser utilizado en una evaluación futura del modelo. Posteriormente, se elimina este subconjunto del dataset original para que no forme parte del entrenamiento.

4. **Preparación de los datos para el entrenamiento:**
   - El script separa las variables `Titulo` y `Descripcion` como características (`X`) y la etiqueta `Label` como objetivo (`y`).
   - Luego, divide los datos en conjuntos de **entrenamiento** y **prueba** usando **`train_test_split`**, asegurándose de que la proporción de clases se mantenga equilibrada (`stratify=y`).

5. **Preprocesamiento de texto:**
   - El pipeline de transformación de datos usa un **`ColumnTransformer`** que aplica una serie de transformaciones a las columnas `Titulo` y `Descripcion`:
     - **`SpacyPreprocessor()`**: Se aplica una preprocesación personalizada utilizando **spaCy** (para limpieza de texto, como eliminación de stopwords y lematización).
     - **`TfidfVectorizer`**: Convierte el texto preprocesado en vectores de características utilizando el método **TF-IDF** (Term Frequency-Inverse Document Frequency). Además, se utilizan n-gramas de 1 a 3 palabras y se limita el número de características a **6000**.

6. **Creación del modelo:**
   - El pipeline completo se construye en un **`Pipeline`** de Scikit-learn, donde se combinan el transformador de texto y el clasificador.
   - **`RandomForestClassifier`** es el modelo elegido para la clasificación. Se utiliza con **100 árboles de decisión** y un **estado aleatorio fijo** para asegurar reproducibilidad.

7. **Entrenamiento del modelo:**
   - El pipeline se ajusta (entrena) con los datos de entrenamiento (`X_train`, `y_train`) utilizando el método `.fit()`.

8. **Guardado del modelo entrenado:**
   - Una vez entrenado, el modelo completo (incluido el preprocesamiento y el clasificador) se guarda en un archivo `.joblib` dentro del directorio `models`, utilizando **`joblib.dump()`**.
   - Esto permite que el modelo sea cargado más tarde para hacer predicciones sin necesidad de volver a entrenarlo.

9. **Guardado del dataset de entrenamiento original:**
   - El script guarda los datos originales utilizados para el entrenamiento (con las columnas `Titulo`, `Descripcion`, y `Label`) en un archivo CSV llamado `training_data.csv`. Esto es útil para futuros reentrenamientos del modelo o para realizar análisis adicionales sobre los datos utilizados.



***
# Acceso por medio de la API
Se elaboró un servicio web desarrollado con FastAPI para predecir si una noticia es "verdadera" o "falsa" utilizando un modelo de machine learning. Además, permite el reentrenamiento del modelo con nuevos datos.

El servicio está orientado a la predicción y reentrenamiento de un modelo de clasificación binaria (verdadera/falsa) que toma noticias como entrada. El modelo utiliza el título y la descripción de una noticia para predecir su veracidad. El archivo proporciona diferentes rutas para interactuar con el modelo, como predecir, ver resultados, y reentrenar el modelo con nuevos datos.

## Carga y uso del modelo
* El modelo de predicción se carga una sola vez y se reutiliza para las peticiones, mejorando la eficiencia.
* El modelo se carga desde un archivo .joblib y se utiliza para predecir si una noticia es "verdadera" o "falsa".

## Rutas disponibles
   - **`/`**: Muestra la página principal con una breve introducción.
   - **`/predict`** (GET): Muestra una página HTML donde el usuario puede subir un archivo CSV o ingresar una noticia manualmente.
   - **`/predict`** (POST): Recibe un archivo CSV con noticias o noticias ingresadas manualmente y devuelve la predicción de cada una junto con la probabilidad de que sean "verdaderas" o "falsas".
   - **`/retrain`** (GET): Muestra una página HTML donde se presentan las métricas del modelo (precisión, recall, F1, etc.).
   - **`/retrain`** (POST): Recibe un archivo CSV con datos de entrenamiento (con columnas `Titulo`, `Descripcion` y `Label`) y actualiza el modelo con los nuevos datos. También calcula y muestra las métricas de rendimiento del modelo reentrenado.

## Manejo de archivos CSV
   - Se utiliza la librería **pandas** para leer y manejar los archivos CSV. El archivo debe contener las columnas `Titulo`, `Descripcion` y, en el caso del reentrenamiento, `Label`.
   - Se verifican los errores comunes, como la falta de columnas necesarias o archivos vacíos, y se devuelve un mensaje adecuado.

## Interfaz web
   - Las predicciones y las estadísticas del modelo se muestran a través de plantillas HTML que se generan dinámicamente con los resultados de las predicciones o las métricas del modelo.
   - Los resultados de las predicciones incluyen el título, la descripción, la predicción (verdadera/falsa) y la probabilidad de cada noticia.
   - Para el reentrenamiento, se muestran las métricas del modelo, como la precisión, recall, F1 y la cantidad total de datos utilizados.

## Persistencia de datos
   - Los datos de entrenamiento nuevos se combinan con los datos históricos si existen, y se guardan en un archivo CSV `training_data.csv`. Esto permite acumular y mantener un historial de datos de entrenamiento.

## Modelo de predicción
   - El modelo de predicción es un clasificador binario que usa características como el título y la descripción de las noticias. Este ya está entrenado previamente. 
  - El usuario puede subir un archivo CSV con noticias o ingresar noticias manualmente a través de un formulario en una página web.
  - El servicio procesa los datos, los pasa al modelo y muestra las predicciones junto con las probabilidades de que la noticia sea verdadera o falsa.

## Reentrenamiento
  - El usuario puede subir un archivo CSV con nuevos datos etiquetados (con la columna `Label`), y el servicio actualizará el modelo con estos datos, guardando el nuevo conjunto de entrenamiento y las métricas de rendimiento.
   - Las métricas de rendimiento como precisión, recall y F1 son calculadas y mostradas después del reentrenamiento.

## Documentacion
[Documentacion BI.pdf](https://github.com/user-attachments/files/19522679/Documentacion.BI.pdf)

