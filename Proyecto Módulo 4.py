"""
PROYECTO MÓDULO 4: ANÁLISIS EXPLORATORIO DE DATOS (EDA)
EMPRESA: ComercioYA
AUTOR: Cristian Mancilla Gonzalez
FECHA: Febrero 2026
DESCRIPCIÓN: Limpieza, análisis estadístico y visualización de datos de ventas.
"""



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random

# Configuración visual (Recordando que nos gusta el estilo limpio)
sns.set_theme(style="whitegrid")

# --- 1. GENERACIÓN DEL DATASET (Simulación de ComercioYA) ---
np.random.seed(42) # Para que los datos sean siempre iguales
n_registros = 1000

data = {
    'id_cliente': np.random.randint(1000, 9999, n_registros),
    'fecha': pd.date_range(start='2023-01-01', periods=n_registros, freq='h'), # Cambié 'H' a 'h' para evitar deprecation warning
    'categoria': np.random.choice(['Electrónica', 'Ropa', 'Hogar', 'Juguetes'], n_registros),
    'precio_unitario': np.random.uniform(10, 500, n_registros).round(2),
    'cantidad': np.random.choice([1, 2, 3, 10, 100], n_registros, p=[0.7, 0.2, 0.05, 0.04, 0.01]), # Incluye outliers
    'devolucion': np.random.choice([0, 1], n_registros, p=[0.9, 0.1]), # 0=No, 1=Si
    'puntuacion': np.random.choice([1, 2, 3, 4, 5, np.nan], n_registros) # Incluye valores nulos (NaN)
}

df = pd.DataFrame(data)

# Introducimos algunas inconsistencias manuales para el ejercicio de limpieza
df.loc[0:5, 'precio_unitario'] = np.nan # Valores faltantes en precio
df['total_venta'] = df['precio_unitario'] * df['cantidad']

# --- LECCIÓN 1: ANÁLISIS EXPLORATORIO INICIAL (IDA) ---
print("--- PRIMERAS FILAS ---")
print(df.head())

print("\n--- INFORMACIÓN GENERAL (Tipos de variables) ---")
print(df.info())

print("\n--- DETECCIÓN DE NULOS ---")
print(df.isnull().sum())

print("\n--- ESTADÍSTICAS DESCRIPTIVAS BÁSICAS ---")
# Esto nos ayuda a ver si hay cosas raras (ej: un precio negativo o una cantidad gigante)
print(df.describe())




# --- LECCIÓN 2: ESTADÍSTICA Y VISUALIZACIÓN BÁSICA ---

# 1. Histograma de Precios (Para ver distribución)
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='precio_unitario', kde=True, color='skyblue')
plt.title('Distribución de Precios Unitarios')
plt.xlabel('Precio ($)')
plt.ylabel('Frecuencia')
plt.show()

# 2. Boxplot de Cantidad (Para detectar outliers)
# Este gráfico es clave para tu reporte: mostrará esos pedidos de "100" unidades como puntos atípicos
plt.figure(figsize=(10, 6))
sns.boxplot(x=df['cantidad'], color='orange')
plt.title('Detección de Outliers en Cantidad de Productos')
plt.xlabel('Cantidad por pedido')
plt.show()

# 3. Análisis de variables categóricas
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='categoria', palette='viridis')
plt.title('Cantidad de ventas por Categoría')
plt.savefig('01_histograma_precios.png')
plt.savefig('02_boxplot_outliers.png')
plt.savefig('03_ventas_por_categoria.png')
plt.show()


# ==========================================
# --- FASE DE LIMPIEZA (Pre-requisito para Lección 3) ---
# ==========================================

# 1. Tratar los Nulos
# Llenamos las puntuaciones faltantes con la Mediana (para no afectar el promedio con ceros)
mediana_puntuacion = df['puntuacion'].median()
df['puntuacion'] = df['puntuacion'].fillna(mediana_puntuacion)

# Eliminamos las filas que no tienen precio (son solo 6, no vale la pena inventar el dato)
df.dropna(subset=['precio_unitario'], inplace=True)

# 2. Tratar el Outlier de Cantidad
# Vamos a crear un df limpio sin esa venta exagerada de 100 unidades para analizar mejor
df_limpio = df[df['cantidad'] < 50].copy()

print("\n--- DATOS LIMPIOS ---")
print(f"Registros originales: {len(df)} -> Registros tras limpieza: {len(df_limpio)}")

# ==========================================
# --- LECCIÓN 3: CORRELACIÓN ---
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Matriz de Correlación
# Solo seleccionamos columnas numéricas para la correlación
cols_numericas = ['precio_unitario', 'cantidad', 'puntuacion', 'total_venta']
matriz_corr = df_limpio[cols_numericas].corr()

# 2. Visualización: Heatmap (Mapa de Calor)
plt.figure(figsize=(10, 8))
sns.heatmap(matriz_corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Mapa de Calor de Correlaciones (Heatmap)')
plt.show()

# 3. Scatterplot (Relación Precio vs Total)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_limpio, x='precio_unitario', y='total_venta', hue='categoria', alpha=0.6)
plt.title('Relación: Precio Unitario vs Total de Venta')
plt.savefig('04_heatmap_correlacion.png')
plt.savefig('05_scatter_precio_total.png')
plt.show()



import statsmodels.api as sm

# ==========================================
# --- LECCIÓN 4: REGRESIONES LINEALES ---
# ==========================================

print("\n--- INICIANDO REGRESIÓN LINEAL ---")

# 1. Definimos variables: 
# X es la predictora (Precio), y es la que queremos predecir (Total Venta)
X = df_limpio['precio_unitario']
y = df_limpio['total_venta']

# Agregamos una constante (intersección) para el modelo
X = sm.add_constant(X)

# 2. Creamos y ajustamos el modelo (Mínimos Cuadrados Ordinarios - OLS)
modelo = sm.OLS(y, X).fit()

# 3. Resultados estadísticos
print(modelo.summary())

# 4. Visualización de la regresión con Seaborn
plt.figure(figsize=(10, 6))
sns.regplot(data=df_limpio, x='precio_unitario', y='total_venta', 
            scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
plt.title('Modelo de Regresión: Precio vs Total Venta')
plt.xlabel('Precio Unitario ($)')
plt.ylabel('Venta Total ($)')
plt.savefig('06_regresion_lineal.png')
plt.show()

# --- INTERPRETACIÓN PARA EL INFORME ---
r2 = modelo.rsquared
print(f"\nInterpretación rápida:")
print(f"El R-cuadrado es {r2:.4f}. Esto significa que el precio explica el {r2*100:.2f}% de la variación en la venta total.")


# ==========================================
# --- LECCIÓN 5: ANÁLISIS VISUAL AVANZADO ---
# ==========================================

print("\n--- GENERANDO VISUALIZACIONES COMPLEJAS ---")

# 1. Violin Plot: Distribución de precios por categoría
# (Muestra la densidad: donde el "violín" es más ancho, hay más datos)
plt.figure(figsize=(12, 6))
sns.violinplot(data=df_limpio, x='categoria', y='precio_unitario', palette='muted')
plt.title('Distribución de Precios por Categoría (Violin Plot)')
plt.savefig('07_violin_plot.png')
plt.show()

# 2. Pairplot: Relaciones cruzadas
# (Crea una matriz de gráficos de todas las variables numéricas)
g=sns.pairplot(df_limpio[cols_numericas + ['categoria']], hue='categoria', corner=True)
plt.suptitle('Matriz de Relaciones por Categoría', y=1.02)
g.savefig('08_pairplot.png')
plt.show()

# 3. FacetGrid: Segmentación por categorías
# (Crea un gráfico por cada categoría para comparar distribuciones)
g = sns.FacetGrid(df_limpio, col="categoria", col_wrap=2, height=4)
g.map(sns.histplot, "total_venta", kde=True, color="darkgreen")
g.set_axis_labels("Total Venta ($)", "Frecuencia")
g.fig.suptitle('Análisis Segmentado de Ventas por Categoría', y=1.05)
g.savefig('09_facetgrid.png')
plt.show()


# ==========================================
# --- LECCIÓN 6: MATPLOTLIB Y EXPORTACIÓN ---
# ==========================================

print("\n--- CREANDO PRESENTACIÓN FINAL Y EXPORTANDO ---")

# 1. Crear una figura con subplots (2 filas, 1 columna)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14))

# --- Subplot 1: Resumen de Ventas por Categoría ---
sns.barplot(data=df_limpio, x='categoria', y='total_venta', ax=ax1, estimator=sum, palette='magma', hue='categoria', legend=False)
ax1.set_title('Ventas Totales por Categoría (Informe ComercioYA)', fontsize=15, fontweight='bold')
ax1.set_xlabel('Categoría de Producto', fontsize=12)
ax1.set_ylabel('Suma de Ventas ($)', fontsize=12)
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Anotación: resaltar la categoría líder
ax1.annotate('Categoría con mayores ingresos', xy=(0, 100), xytext=(0.5, 120),
                arrowprops=dict(facecolor='black', shrink=0.05))

# --- Subplot 2: Relación Cantidad vs Precio ---
sns.scatterplot(data=df_limpio, x='precio_unitario', y='cantidad', hue='devolucion', ax=ax2, palette='coolwarm')
ax2.set_title('Relación Precio vs Cantidad (Segmentado por Devolución)', fontsize=15, fontweight='bold')
ax2.set_xlabel('Precio Unitario ($)', fontsize=12)
ax2.set_ylabel('Cantidad de Productos', fontsize=12)

# Ajustar diseño para que no se encimen los textos
plt.tight_layout()

# 2. EXPORTAR LOS RESULTADOS (Requerimiento del entregable)
plt.savefig('grafico_final_comercioYA.png', dpi=300)
plt.savefig('informe_visual.pdf')

print("\n✅ Archivos 'grafico_final_comercioYA.png' y 'informe_visual.pdf' guardados con éxito.")
plt.show()