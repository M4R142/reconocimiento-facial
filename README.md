# Arquitecturas híbridas ultraligeras para el reconocimiento facial en dispositivos Edge

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA%2013.2-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white">
  <img alt="WSL" src="https://img.shields.io/badge/Entorno-WSL-0078D6?logo=linux&logoColor=white">
  <img alt="Licencia" src="https://img.shields.io/badge/Licencia-MIT-green">
</p>

* Title: Arquitecturas híbridas ultraligeras para el reconocimiento facial en dispositivos Edge
* Author: María Portugal Tomé
* Supervisor: Nuria Torrado Robles
* Master's Degree: Artificial Intelligence
* University: Universidad Alfonso X el Sabio (UAX)
* Defense: December 2026
* Supervised Master's Theses Portfolio: https://github.com/NTR-MathAI/Supervised-Master-Theses
* Keywords: Face Recognition, Deep Learning, Edge Computing, MobileFaceNet, GhostFaceNet, EdgeFace, AdaFace.

<p align="center">
  <img src="Imagenes/00_arquitectura_general-1.png" alt="Arquitectura general del modelo híbrido" width="850">
</p>

---

## Índice

1. [Descripción](#descripción)
2. [Dependencias](#dependencias)
3. [Instalación](#instalación)
4. [Ejecución](#ejecución)
5. [Arquitectura](#arquitectura)
6. [Resultados](#resultados)
7. [Estructura del repositorio](#estructura-del-repositorio)
8. [Datos](#datos)
9. [Uso de IA generativa](#uso-de-ia-generativa)
10. [Créditos y licencia](#créditos-y-licencia)

---

## Descripción

Este trabajo propone un modelo de reconocimiento facial **híbrido y ultraligero** pensado para dispositivos Edge. El modelo se construye combinando componentes de arquitecturas ligeras ya existentes: el *stem* de MobileFaceNet, bloques *Ghost-bottleneck* inspirados en GhostFaceNets y una cabeza con la capa de bajo rango **LoRaLin** de EdgeFace. Se entrena con **CASIA-WebFace** usando la función de pérdida **AdaFace** y se evalúa en verificación facial sobre un conjunto de test de CASIA-WebFace (identidades no vistas) y sobre **LFW**.

Se comparan dos valores del factor de rango de LoRaLin (γ = 0,5 y γ = 0,25) con los centros de clase de AdaFace fijos o entrenados. El modelo elegido (γ = 0,25, centros entrenados) tiene **0,73 M parámetros**, **144,9 MAdds**, ocupa **3,1 MB** y alcanza una **accuracy de 0,9548 en LFW**.

Todo el trabajo está en dos notebooks de Python:

| Notebook | Contenido |
|---|---|
| [`01_analisis_exploratorio_preprocesamiento.ipynb`](01_analisis_exploratorio_preprocesamiento.ipynb) | Descarga de CASIA-WebFace y LFW, análisis exploratorio (imágenes por persona, nitidez, brillo, duplicados), limpieza, alineación a 112×112, división en train / validation / test por identidades y generación de los pares de verificación. |
| [`02_arquitecturas.ipynb`](02_arquitecturas.ipynb) | Definición del modelo híbrido por componentes, recuento de parámetros y operaciones, entrenamiento con AdaFace de las cuatro configuraciones, curvas de entrenamiento, métricas de verificación (validación y test) y métricas de eficiencia. |


## Dependencias

| Requisito | Versión usada / uso |
|---|---|
| Sistema | Windows con **WSL** (Windows Subsystem for Linux). El notebook 02 usa `multiprocessing_context="fork"` en los `DataLoader`, que no funciona en Windows nativo. |
| GPU | NVIDIA con CUDA (el notebook 02 entrena y evalúa en `"cuda"`). Usada: NVIDIA RTX 5070 Ti. |
| Python | 3.14 |
| `torch`, `torchvision` | PyTorch para CUDA 13.2 (`cu132`): modelo, entrenamiento y transformaciones |
| `kagglehub` | Descarga de CASIA-WebFace y LFW desde Kaggle |
| `facenet-pytorch` | Detector MTCNN para la alineación de las caras |
| `opencv-python` | Lectura de imágenes y transformación en base a la plantilla |
| `numpy`, `pandas` | Tratamiento de datos y CSV de resultados |
| `matplotlib` | Gráficas del análisis exploratorio y de la evaluación |
| `scikit-learn` | Tabla de confusión, curvas ROC y DET |
| `torchinfo` | Recuento de parámetros y MAdds |
| `transformers` | Planificador `get_cosine_schedule_with_warmup` |
| `tqdm`, `Pillow` | Barras de progreso y carga de imágenes |
| `ipykernel` | Kernel para ejecutar los notebooks en VS Code |

Las versiones exactas están en [`requirements.txt`](requirements.txt).

## Instalación

Todos los comandos se ejecutan en una terminal de WSL.

```bash
# 1. Clonar el repositorio
git clone https://github.com/M4R142/reconocimiento-facial.git
cd reconocimiento-facial

# 2. Crear y activar un entorno virtual
python3 -m venv venv
source venv/bin/activate

# 3. Instalar las dependencias
pip install -r requirements.txt
pip install --no-deps facenet-pytorch==2.6.0
```

`requirements.txt` ya incluye el índice de PyTorch para CUDA 13.2. `facenet-pytorch` se instala aparte y sin dependencias porque su paquete pide versiones antiguas de `torch` que no son compatibles con las del entorno.


## Ejecución

Los notebooks se han ejecutado en **Visual Studio Code** conectado a WSL:

1. Abrir la carpeta del repositorio en VS Code desde WSL, con las extensiones *WSL*, *Python* y *Jupyter* instaladas.
2. Abrir cada notebook y seleccionar como kernel el intérprete del entorno `venv` creado en la instalación.
3. Ejecutar los notebooks en orden, con la raíz del repositorio como carpeta de trabajo (usan `Path.cwd()` como carpeta raíz y la semilla `42`).

**Qué hace cada notebook:**

- **`01_analisis_exploratorio_preprocesamiento.ipynb`**
   - Descarga CASIA-WebFace y LFW con `kagglehub`.
   - Se realiza el análisis exploratorio, se eliminan las imágenes ilegibles y duplicadas y se alinea las caras a 112×112 en `Datos/procesado/`.
   - División de CASIA-WebFace en train / validation / test por identidades y genera los pares de verificación de validación, test y LFW en `Resultados/01_analisis_exploratorio_preprocesamiento/`.
- **`02_arquitecturas.ipynb`**
   - Define el modelo híbrido por componentes, cuenta parámetros y operaciones.
   - Descarga automáticamente `head.py` (AdaFace oficial) y entrena las cuatro configuraciones (40 épocas cada una). Guarda el histórico por época y el mejor modelo en `Resultados/Entrenamiento/`.
   - Evalúa: curvas de entrenamiento, elección de γ, métricas de verificación en validación, test CASIA-WebFace y LFW, curvas ROC y DET, y métricas de eficiencia (`Resultados/Evaluacion/`).

**Repetir solo la evaluación.** Los modelos entrenados están en `Resultados/Entrenamiento/mejor_*.pt` (claves `"model"` y `"adaface"`), así que se pueden cargar sin volver a entrenar. Aun así, es necesario ejecutar antes el notebook 01 para tener las imágenes preprocesadas, que no se suben al repositorio.

## Arquitectura

El modelo (`HybridModel1`) recibe una cara alineada de 112×112 píxeles y devuelve un embedding de 512 dimensiones. Se compone de:

| Componente | Descripción | Figura |
|---|---|---|
| **Stem** | Reducción de dimensionalidad inicial. | [01_stem.png](Imagenes/01_stem.png) |
| **Etapa 1** | Bloques residuales invertidos con expansión basada en el módulo Ghost. | [02_etapa1_ghost_bottleneck.png](Imagenes/02_etapa1_ghost_bottleneck.png) |
| **Etapa 2** | Bloques Ghost-bottleneck. | [03_etapa2_ghost_bottleneck.png](Imagenes/03_etapa2_ghost_bottleneck.png) |
| **Etapa 3** | Bloques Ghost-bottleneck. | [04_etapa3_ghost_bottleneck.png](Imagenes/04_etapa3_ghost_bottleneck.png) |
| **Cabeza** | Proyección al embedding de 512 dimensiones con capa LoRaLin (factorización de bajo rango controlada por γ). | [05_cabeza.png](Imagenes/05_cabeza.png) |


<details>
<summary><b>Ver las figuras de cada componente</b></summary>

| Stem | Etapa 1 |
|:---:|:---:|
| <img src="Imagenes/01_stem.png" width="400"> | <img src="Imagenes/02_etapa1_ghost_bottleneck.png" width="400"> |
| **Etapa 2** | **Etapa 3** |
| <img src="Imagenes/03_etapa2_ghost_bottleneck.png" width="400"> | <img src="Imagenes/04_etapa3_ghost_bottleneck.png" width="400"> |
| **Cabeza** | |
| <img src="Imagenes/05_cabeza.png" width="400"> | |

</details>

Se han entrenado cuatro configuraciones, combinando el valor de γ de la capa LoRaLin con centros de clase de AdaFace fijos o entrenados:

| Configuración | γ | Centros AdaFace | Mejor accuracy de validación (época) |
|---|:---:|:---:|:---:|
| `hybrid_model_g05` | 0,5 | Fijos | 0,8548 (34) |
| `hybrid_model_g05_centros_entrenados` | 0,5 | Entrenados | 0,8997 (40) |
| `hybrid_model_g025` | 0,25 | Fijos | 0,8388 (31) |
| `hybrid_model_g025_centros_entrenados` | 0,25 | Entrenados | 0,8963 (38) |

**Modelo elegido:** la diferencia de accuracy en validación con γ = 0,5 es menor de 0,5 puntos, así que se elige el modelo más ligero (γ = 0,25).

## Resultados

### Eficiencia

| Modelo | MParams | MAdds | MFLOPs | Tamaño (MB) |
|---|:---:|:---:|:---:|:---:|
| γ = 0,5, centros entrenados | 0,860 | 145,01 | 290,02 | 3,65 |
| **γ = 0,25, centros entrenados** | **0,729** | **144,88** | **289,76** | **3,12** |

### Verificación facial (modelo elegido, γ = 0,25, FP32)

Protocolo: 6.000 pares (3.000 genuinos y 3.000 impostores) en 10 pliegues; el umbral se calcula en cada pliegue.

| Conjunto | Accuracy | FMR | FNMR | TAR | Umbral |
|---|:---:|:---:|:---:|:---:|:---:|
| Validación CASIA-WebFace | 0,8963 ± 0,0176 | 0,0413 | 0,1660 | 0,8340 | 0,252 ± 0,003 |
| Test CASIA-WebFace | 0,8895 ± 0,0102 | 0,0533 | 0,1677 | 0,8323 | 0,233 ± 0,007 |
| **LFW** | **0,9548 ± 0,0114** | **0,0130** | **0,0773** | **0,9227** | **0,380 ± 0,003** |

Las curvas ROC y DET de cada conjunto están en el notebook 02.

## Estructura del repositorio

```
reconocimiento-facial/
├── 01_analisis_exploratorio_preprocesamiento.ipynb   # datos: análisis, limpieza, preprocesado y particiones
├── 02_arquitecturas.ipynb                            # modelo, entrenamiento y evaluación
├── Imagenes/                                         # figuras de la arquitectura
├── Resultados/
│   ├── 01_analisis_exploratorio_preprocesamiento/    # CSV del análisis y de las particiones/pares
│   ├── Entrenamiento/                                # histórico por época (CSV) y mejor modelo (.pt) de cada configuración
│   └── Evaluacion/                                   # pesos finales de los modelos evaluados (.pt)
├── LICENSE
├── requirements.txt
└── README.md
```

La carpeta `Datos/` (imágenes descargadas y preprocesadas) no se sube al repositorio.

## Datos

| Dataset | Uso | Fuente (Kaggle) |
|---|---|---|
| CASIA-WebFace | Entrenamiento, validación y test (identidades disjuntas) | [`debarghamitraroy/casia-webface`](https://www.kaggle.com/datasets/debarghamitraroy/casia-webface) |
| LFW (deep-funneled) | Test externo (6.000 pares, 10 pliegues) | [`jessicali9530/lfw-dataset`](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset) |

Las imágenes no se incluyen en el repositorio; se descargan al ejecutar el notebook 01. Su uso está sujeto a las condiciones de cada dataset.

## Uso de IA generativa

Se han utilizado herramientas de IA generativa como apoyo en la optimización del código de los notebooks y en la creación de ilustraciones explicativas de la arquitectura. El detalle está en el Anexo I de la memoria del TFM.

## Créditos y licencia

- **AdaFace**: la función de pérdida usa el archivo `head.py` del repositorio oficial [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) (licencia MIT), que el notebook 02 descarga en una versión fija (commit [`7f0dbbf`](https://github.com/mk-minchul/AdaFace/blob/7f0dbbf2ba0ec68e48005151434d1926da70b11c/head.py)).
- **MTCNN**: detección de caras y puntos faciales con [facenet-pytorch](https://github.com/timesler/facenet-pytorch).

Este proyecto se distribuye bajo la licencia [MIT](LICENSE).
