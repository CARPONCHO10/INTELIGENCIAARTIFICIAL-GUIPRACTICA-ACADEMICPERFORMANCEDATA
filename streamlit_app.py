import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.cluster import KMeans
import warnings
import joblib
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Practica ML Academico", layout="wide")

st.title("PRACTICA: Modelos de Aprendizaje Automatico")
st.markdown("---")

st.header("1. Carga y Exploracion de Datos")

@st.cache_data
def cargar_datos():
    try:
        df = pd.read_excel(
            "data/MAESTRO DE NOTAS-0105975569-20250620022145.xls",
            sheet_name="rpt_maestro_notas",
            header=3
        )
        return df
    except FileNotFoundError:
        try:
            df = pd.read_csv("data/academic_performance_master.csv")
            return df
        except:
            st.error("No se encontro ningun archivo de datos. Verifica que exista 'data/MAESTRO DE NOTAS-0105975569-20250620022145.xls' o 'data/academic_performance_master.csv'")
            return None
    except Exception as e:
        st.error(f"Error al cargar el archivo: {str(e)}")
        return None

df = cargar_datos()

if df is None:
    st.error("No se pudo cargar el archivo. Por favor verifica que el archivo exista.")
    st.stop()

if len(df) == 0:
    st.error("El dataset esta vacio")
    st.stop()

st.write("Datos cargados:", df.shape)
st.dataframe(df.head())

st.subheader("Estructura de datos")
st.write("Tipos de datos:")
st.write(df.dtypes)

st.subheader("Estadisticas basicas")
st.write(df.describe())

st.subheader("Valores nulos")
st.write(df.isnull().sum())

st.subheader("Duplicados")
st.write(f"Registros duplicados: {df.duplicated().sum()}")

st.subheader("Distribucion de Variables Clave")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) > 0:
    n_cols = min(6, len(numeric_cols))
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    
    fig_dist, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3))
    axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
    
    for i, col in enumerate(numeric_cols):
        if i < len(axes):
            axes[i].hist(df[col].dropna(), bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(col)
            axes[i].set_xlabel('Valor')
            axes[i].set_ylabel('Frecuencia')
            axes[i].grid(True, alpha=0.3)
    
    for i in range(len(numeric_cols), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    st.pyplot(fig_dist)

st.header("2. Preparacion del Dataset")
st.markdown("---")

df_clean = df.copy()
df_clean.columns = [str(col).strip().lower().replace(' ', '_') for col in df_clean.columns]

columna_nota = None
for col in df_clean.columns:
    if 'nota' in col.lower() or 'final' in col.lower() or 'score' in col.lower():
        columna_nota = col
        break

if columna_nota is None:
    for col in df_clean.select_dtypes(include=[np.number]).columns:
        if df_clean[col].max() <= 20 and df_clean[col].min() >= 0:
            columna_nota = col
            break

if columna_nota is None:
    st.error("No se encontro ninguna columna de nota en el dataset")
    st.stop()

st.write(f"Columna de nota identificada: '{columna_nota}'")

df_clean = df_clean.dropna(subset=[columna_nota])
df_clean['aprobado'] = df_clean[columna_nota].apply(lambda x: 1 if x >= 7.0 else 0)
st.write(f"Variable objetivo creada: {df_clean['aprobado'].sum()} aprobados de {len(df_clean)}")

st.subheader("Distribucion de la Variable Objetivo")
fig_obj, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.hist(df_clean[columna_nota], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
ax1.set_xlabel('Nota Final')
ax1.set_ylabel('Frecuencia')
ax1.set_title('Distribucion de Notas Finales')
ax1.grid(True, alpha=0.3)

aprobados = df_clean['aprobado'].value_counts()
ax2.bar(['Reprobado', 'Aprobado'], aprobados.values, color=['lightcoral', 'lightgreen'])
ax2.set_ylabel('Cantidad')
ax2.set_title('Distribucion Aprobado/Reprobado')
for i, v in enumerate(aprobados.values):
    ax2.text(i, v + max(aprobados.values)*0.01, str(v), ha='center')
ax2.grid(True, alpha=0.3, axis='y')
st.pyplot(fig_obj)

columna_asistencia = None
for col in df_clean.columns:
    if 'asistencia' in col.lower() or 'asist' in col.lower() or 'attendance' in col.lower():
        columna_asistencia = col
        break

if columna_asistencia is None:
    st.warning("No se encontro columna de asistencia. Solo se usara la nota para los modelos.")

columnas_numericas = []
for col in df_clean.columns:
    if df_clean[col].dtype in ['int64', 'float64'] and col not in ['aprobado']:
        columnas_numericas.append(col)

st.subheader("Variables numericas disponibles")
st.write(columnas_numericas)

st.subheader("Variables categoricas")
categoricas = df_clean.select_dtypes(include=['object']).columns.tolist()
st.write(categoricas)

if 'nivel' in df_clean.columns:
    le = LabelEncoder()
    df_clean['nivel_codificado'] = le.fit_transform(df_clean['nivel'])
    st.write(f"Variable 'nivel' codificada. Valores unicos: {df_clean['nivel'].unique()}")

st.dataframe(df_clean.head())

st.header("3. Modelo Supervisado - Clasificacion")
st.markdown("---")

st.subheader("Configuracion del Modelo")

default_features = []
if columna_asistencia:
    default_features.append(columna_asistencia)
default_features.append(columna_nota)

features_seleccionadas = st.multiselect(
    "Selecciona las variables predictoras:",
    columnas_numericas,
    default=default_features
)

if not features_seleccionadas:
    st.error("Debes seleccionar al menos una variable")
    st.stop()

classifier_option = st.selectbox(
    "Selecciona el clasificador:",
    ["Regresion Logistica", "Arbol de Decision", "Random Forest", "SVM"]
)

if classifier_option == "Regresion Logistica":
    C_value = st.slider("Parametro C:", 0.01, 10.0, 1.0)
    max_iter_value = st.slider("Iteraciones maximas:", 100, 2000, 1000)
    model = LogisticRegression(C=C_value, max_iter=max_iter_value, random_state=42)
    
elif classifier_option == "Arbol de Decision":
    max_depth = st.slider("Profundidad maxima:", 2, 20, 5)
    min_samples_split = st.slider("Minimo muestras para dividir:", 2, 20, 2)
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
    
elif classifier_option == "Random Forest":
    n_estimators = st.slider("Numero de arboles:", 10, 200, 100)
    max_depth = st.slider("Profundidad maxima:", 2, 30, 10)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    
elif classifier_option == "SVM":
    C_value = st.slider("Parametro C:", 0.1, 10.0, 1.0)
    kernel_option = st.selectbox("Kernel:", ["linear", "rbf", "poly"])
    model = SVC(C=C_value, kernel=kernel_option, random_state=42, probability=True)

test_size = st.slider("Porcentaje para prueba:", 10, 40, 30) / 100

train_button = st.button("Entrenar Modelo")

if train_button:
    X = df_clean[features_seleccionadas].values
    y = df_clean['aprobado'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Accuracy", f"{accuracy:.2%}")
        
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        st.metric("Validacion cruzada (5 folds)", f"{cv_scores.mean():.2%} ± {cv_scores.std():.2%}")
        
        st.write("Matriz de Confusion:")
        fig, ax = plt.subplots(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Reprobado', 'Aprobado'],
                   yticklabels=['Reprobado', 'Aprobado'])
        ax.set_xlabel('Prediccion')
        ax.set_ylabel('Real')
        ax.set_title('Matriz de Confusion')
        st.pyplot(fig)
    
    with col2:
        st.write("Reporte de Clasificacion:")
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.format("{:.2f}"))
        
        if y_pred_proba is not None:
            st.write("Curva ROC:")
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            fig2, ax2 = plt.subplots(figsize=(6,4))
            ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
            ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax2.set_xlim([0.0, 1.0])
            ax2.set_ylim([0.0, 1.05])
            ax2.set_xlabel('Tasa de Falsos Positivos')
            ax2.set_ylabel('Tasa de Verdaderos Positivos')
            ax2.set_title('Curva ROC')
            ax2.legend(loc="lower right")
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig2)
    
    st.subheader("Importancia de Caracteristicas")
    
    if hasattr(model, "feature_importances_"):
        importancias = model.feature_importances_
    elif hasattr(model, "coef_"):
        importancias = abs(model.coef_[0])
    else:
        importancias = np.ones(len(features_seleccionadas))
    
    importancia_df = pd.DataFrame({
        'Caracteristica': features_seleccionadas,
        'Importancia': importancias
    }).sort_values('Importancia', ascending=False)
    
    fig3, ax3 = plt.subplots(figsize=(8,4))
    bars = ax3.barh(importancia_df['Caracteristica'], importancia_df['Importancia'])
    ax3.set_xlabel('Importancia')
    ax3.set_title('Importancia de Caracteristicas')
    ax3.grid(True, alpha=0.3, axis='x')
    for i, (value, name) in enumerate(zip(importancia_df['Importancia'], importancia_df['Caracteristica'])):
        ax3.text(value, i, f' {value:.3f}', va='center')
    st.pyplot(fig3)
    
    st.dataframe(importancia_df)
    
    st.subheader("Guardar Modelo Entrenado")
    if st.button("Guardar Modelo"):
        try:
            joblib.dump(model, 'modelo_clasificacion.pkl')
            joblib.dump(scaler, 'scaler.pkl')
            joblib.dump(features_seleccionadas, 'features.pkl')
            st.success("Modelo guardado exitosamente como 'modelo_clasificacion.pkl'")
        except Exception as e:
            st.error(f"Error al guardar el modelo: {str(e)}")

st.header("4. Modelo No Supervisado - Clustering")
st.markdown("---")

if not columna_asistencia:
    st.warning("No se puede realizar clustering sin columna de asistencia.")
else:
    X_cluster = df_clean[[columna_asistencia, columna_nota]].dropna().values
    
    if len(X_cluster) < 10:
        st.error("Pocos datos para clustering")
    else:
        scaler_cluster = StandardScaler()
        X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)
        
        wcss = []
        for i in range(1, 11):
            kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
            kmeans.fit(X_cluster_scaled)
            wcss.append(kmeans.inertia_)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Metodo del Codo")
            fig_elbow, ax_elbow = plt.subplots(figsize=(6,4))
            ax_elbow.plot(range(1, 11), wcss, marker='o', linewidth=2, markersize=8)
            ax_elbow.set_xlabel('Numero de Clusters')
            ax_elbow.set_ylabel('WCSS')
            ax_elbow.set_title('Metodo del Codo')
            ax_elbow.grid(True, alpha=0.3)
            ax_elbow.fill_between(range(1, 11), wcss, alpha=0.1)
            st.pyplot(fig_elbow)
        
        with col2:
            st.subheader("Silhouette Score")
            from sklearn.metrics import silhouette_score
            
            silhouette_scores = []
            max_clusters = min(7, len(X_cluster_scaled) // 10 + 1)
            for i in range(2, max_clusters + 1):
                kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(X_cluster_scaled)
                if len(np.unique(clusters)) > 1:
                    try:
                        score = silhouette_score(X_cluster_scaled, clusters, metric='euclidean')
                        silhouette_scores.append(score)
                    except:
                        silhouette_scores.append(0)
                else:
                    silhouette_scores.append(0)
            
            fig_sil, ax_sil = plt.subplots(figsize=(6,4))
            ax_sil.plot(range(2, max_clusters + 1), silhouette_scores, marker='o', color='green', linewidth=2, markersize=8)
            ax_sil.set_xlabel('Numero de Clusters')
            ax_sil.set_ylabel('Silhouette Score')
            ax_sil.set_title('Silhouette Score')
            ax_sil.grid(True, alpha=0.3)
            ax_sil.axhline(y=max(silhouette_scores), color='r', linestyle='--', alpha=0.5)
            st.pyplot(fig_sil)
        
        n_clusters = st.slider("Numero de clusters:", 2, min(6, max_clusters), 3)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_cluster_scaled)
        
        fig_clusters, ax_clusters = plt.subplots(figsize=(10,6))
        
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
        
        for i in range(n_clusters):
            cluster_data = X_cluster[clusters == i]
            ax_clusters.scatter(
                cluster_data[:, 0],
                cluster_data[:, 1],
                color=colors[i % len(colors)],
                label=f'Cluster {i}',
                alpha=0.7,
                s=50,
                edgecolors='w',
                linewidth=0.5
            )
        
        centroids = scaler_cluster.inverse_transform(kmeans.cluster_centers_)
        ax_clusters.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker='X',
            s=200,
            c='black',
            label='Centroides',
            edgecolors='yellow',
            linewidth=2
        )
        
        ax_clusters.set_xlabel('Asistencia (%)')
        ax_clusters.set_ylabel('Nota Final')
        ax_clusters.set_title(f'Clusters de Estudiantes (K={n_clusters})')
        ax_clusters.legend()
        ax_clusters.grid(True, alpha=0.3)
        
        st.pyplot(fig_clusters)
        
        st.subheader("Analisis de Clusters")
        cluster_stats = []
        for i in range(n_clusters):
            cluster_data = X_cluster[clusters == i]
            cluster_indices = np.where(clusters == i)[0]
            aprobados = 0
            if 'aprobado' in df_clean.columns and len(cluster_indices) > 0:
                aprobados = df_clean.iloc[cluster_indices]['aprobado'].sum()
            
            cluster_info = {
                'Cluster': i,
                'Cantidad': len(cluster_data),
                'Porcentaje': f"{(len(cluster_data)/len(X_cluster)*100):.1f}%",
                'Asistencia_promedio': f"{cluster_data[:, 0].mean():.1f}%",
                'Nota_promedio': f"{cluster_data[:, 1].mean():.2f}",
                'Aprobados': int(aprobados),
                'Tasa_Aprobacion': f"{(aprobados/len(cluster_data)*100):.1f}%" if len(cluster_data) > 0 else "0%"
            }
            cluster_stats.append(cluster_info)
        
        cluster_df = pd.DataFrame(cluster_stats)
        st.dataframe(cluster_df)
        
        st.subheader("Interpretacion de Clusters")
        for i in range(n_clusters):
            asist_prom = float(cluster_df.loc[i, 'Asistencia_promedio'].replace('%', ''))
            nota_prom = float(cluster_df.loc[i, 'Nota_promedio'])
            cantidad = cluster_df.loc[i, 'Cantidad']
            tasa_aprob = cluster_df.loc[i, 'Tasa_Aprobacion']
            
            if asist_prom >= 80 and nota_prom >= 7.0:
                perfil = "Estudiantes destacados"
            elif asist_prom >= 80 and nota_prom < 7.0:
                perfil = "Estudiantes asistentes con bajo rendimiento"
            elif asist_prom < 80 and nota_prom >= 7.0:
                perfil = "Estudiantes con buen rendimiento pero baja asistencia"
            else:
                perfil = "Estudiantes en riesgo academico"
            
            with st.expander(f"Cluster {i}: {perfil}"):
                st.write(f"**Descripcion:** {perfil}")
                st.write(f"**Cantidad de estudiantes:** {cantidad}")
                st.write(f"**Asistencia promedio:** {asist_prom}%")
                st.write(f"**Nota promedio:** {nota_prom:.2f}")
                st.write(f"**Estudiantes aprobados:** {cluster_df.loc[i, 'Aprobados']}")
                st.write(f"**Tasa de aprobacion:** {tasa_aprob}")
                
                if asist_prom >= 80 and nota_prom >= 7.0:
                    st.info("Recomendacion: Estos estudiantes tienen buen desempeno. Considerar oportunidades de liderazgo o proyectos especiales.")
                elif asist_prom >= 80 and nota_prom < 7.0:
                    st.warning("Recomendacion: Necesitan apoyo academico adicional a pesar de su buena asistencia.")
                elif asist_prom < 80 and nota_prom >= 7.0:
                    st.warning("Recomendacion: Monitorear asistencia aunque tengan buen rendimiento academico.")
                else:
                    st.error("Recomendacion: Intervencion urgente requerida. Alto riesgo de reprobacion.")

st.header("5. Comparacion y Conclusiones")
st.markdown("---")

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Modelo Supervisado")
    st.markdown("""
    **Tipo de modelo:** Clasificacion
    
    **Modelos implementados:**
    - Regresion Logistica
    - Arbol de Decision
    - Random Forest
    - SVM
    
    **Objetivo:** Predecir si un estudiante aprueba o reprueba
    
    **Resultados esperados:**
    - Accuracy del modelo
    - Matriz de confusion
    - Importancia de variables
    
    **Referencia obtenida:**
    - Metricas de evaluacion (accuracy, precision, recall, F1)
    - Validacion cruzada
    - Curva ROC (cuando aplica)
    """)

with col_b:
    st.subheader("Modelo No Supervisado")
    st.markdown("""
    **Tipo de modelo:** Clustering
    
    **Algoritmo implementado:** K-means
    
    **Objetivo:** Agrupar estudiantes por patrones similares
    
    **Resultados esperados:**
    - Identificacion de grupos naturales
    - Centroides de cada cluster
    - Patrones de comportamiento
    
    **Referencia obtenida:**
    - Metodo del codo para K optimo
    - Silhouette score
    - Caracteristicas de cada cluster
    - Interpretacion de perfiles estudiantiles
    """)

st.markdown("---")
st.subheader("Respuestas a las Preguntas del Enunciado")

st.markdown("""
**¿A que tipo de modelo pertenece cada uno y que se obtuvo como referencia?**

1. **Modelo Supervisado (Clasificacion):**
   - Tipo: Aprendizaje supervisado - Clasificacion binaria
   - Referencia obtenida: Accuracy, matriz de confusion, reporte de clasificacion, importancia de variables

2. **Modelo No Supervisado (Clustering):**
   - Tipo: Aprendizaje no supervisado - Agrupamiento (clustering)
   - Referencia obtenida: Numero optimo de clusters (metodo del codo), centroides, caracterizacion de grupos

**¿Que modelo es mejor?**

La respuesta depende del objetivo:

- **Modelo Supervisado es mejor para:**
  - Prediccion de resultados academicos (aprobado/reprobado)
  - Cuando se tienen etiquetas conocidas
  - Para intervenciones academicas especificas
  - Toma de decisiones basada en predicciones

- **Modelo No Supervisado es mejor para:**
  - Descubrimiento de patrones ocultos
  - Segmentacion de estudiantes por comportamientos
  - Analisis exploratorio de datos
  - Cuando no se tienen etiquetas predefinidas

**Conclusion:** El modelo supervisado tiene mayor utilidad practica para la prediccion de resultados academicos, 
mientras que el modelo no supervisado es valioso para el analisis exploratorio y la identificacion de perfiles estudiantiles.
Ambos modelos son complementarios y proporcionan informacion valiosa desde diferentes perspectivas.
""")

st.markdown("---")

st.header("6. Prediccion con Nuevos Datos")
st.markdown("---")

st.subheader("Probar el modelo con datos manuales")
st.write("Ingresa valores para predecir si un estudiante aprobaria:")

if 'model' in locals() and train_button:
    col1, col2 = st.columns(2)
    
    with col1:
        if columna_asistencia:
            asistencia_input = st.number_input(f"{columna_asistencia} (%)", min_value=0.0, max_value=100.0, value=80.0)
    
    with col2:
        nota_input = st.number_input(f"{columna_nota}", min_value=0.0, max_value=20.0, value=7.0)
    
    if st.button("Predecir"):
        try:
            input_data = []
            for feature in features_seleccionadas:
                if feature == columna_asistencia:
                    input_data.append(asistencia_input)
                elif feature == columna_nota:
                    input_data.append(nota_input)
                else:
                    input_data.append(df_clean[feature].mean())
            
            input_array = np.array(input_data).reshape(1, -1)
            input_scaled = scaler.transform(input_array)
            
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1] if hasattr(model, "predict_proba") else None
            
            if prediction == 1:
                st.success(f"Prediccion: El estudiante APROBARIA")
            else:
                st.error(f"Prediccion: El estudiante REPROBARIA")
            
            if probability is not None:
                st.write(f"Probabilidad de aprobar: {probability:.2%}")
                
                fig_prob, ax_prob = plt.subplots(figsize=(6, 2))
                ax_prob.barh(['Probabilidad'], [probability], color='lightblue')
                ax_prob.set_xlim(0, 1)
                ax_prob.set_xlabel('Probabilidad')
                ax_prob.axvline(x=0.5, color='r', linestyle='--', alpha=0.5)
                ax_prob.text(probability, 0, f' {probability:.2%}', va='center')
                st.pyplot(fig_prob)
        except Exception as e:
            st.error(f"Error en la prediccion: {str(e)}")

st.markdown("---")
st.success("Practica completada exitosamente")

st.markdown("""
### Resumen de la Practica:
1. **Carga y exploracion de datos** completada
2. **Preparacion del dataset** con limpieza y creacion de variable objetivo
3. **Modelo supervisado** implementado con multiples clasificadores
4. **Modelo no supervisado** (K-means) implementado con visualizacion
5. **Aplicacion Streamlit** completamente funcional e interactiva
6. **Analisis de resultados** y conclusiones incluidas

**Archivos generados:**
- Modelo de clasificacion guardado (opcional)
- Graficos interactivos
- Metricas de evaluacion
- Interpretacion de clusters
""")