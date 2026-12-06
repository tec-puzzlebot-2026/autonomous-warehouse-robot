# Toma real: tres casos por visión clásica (v27)

La cámara rectificada `/camera/image_rect` alimenta dos mediciones independientes:

1. `forklift_support_case` identifica **PISO**, **RACK** o **PLATAFORMA** por la
   estructura que se ve debajo de la caja. La clase no depende de la impresión
   ni del contenido del QR. Si no hay una clase estable, publica
   `SIN_CLASIFICAR` y no habilita la toma.
2. La geometría de la cara frontal estima **distancia y alineación** con la
   calibración de cámara y el ancho conocido de la caja. La altura visual del
   apoyo se muestra como respaldo; no elige la meta de las horquillas.

| Caso | Horquillas para insertar | Meta después de tomar |
| --- | ---: | ---: |
| PISO | 0 mm | 30 mm |
| RACK con franja roja | 20 mm | 35 mm |
| PLATAFORMA negra o azul | 60 mm | 75 mm |

La toma inserta 9.99 cm de horquilla según la distancia inicial de cámara y
el desplazamiento de la base medido por odometría; regresa usando la misma
odometría. No necesita mensajes de LiDAR ni
de IR. El elevador sigue usando su propia posición, estado y contactos D3/D5
para llegar a las metas. Como se retiró la comprobación de carga, una acción
terminada indica que elevador y regreso cumplieron sus metas; **no confirma**
que la caja esté sobre las horquillas.

Si las franjas del frente no permiten medir la distancia y OpenCV no detecta
el contorno del QR, la geometría usa la segmentación de la caja junto con la
base azul visible. Rechaza recortes parciales o una base que no coincida con
la caja; sigue exigiendo cinco lecturas de distancia concordantes.

## Iniciar en la Jetson

Abre una terminal para los nodos de apoyo. Si la cámara ya está funcionando,
detén el proceso anterior antes de lanzar una segunda instancia:

```bash
source /opt/ros/humble/setup.bash
source ~/forklift_ws/install/setup.bash
source ~/te3003b_ws/install/setup.bash
ros2 launch main_ros forklift_real_trial.launch.py
```

El lanzamiento inicia cámara, clasificador, odometría, base, controlador del
elevador y bridge. Deja `start_lidar=false` y `start_detector=false`. No inicia
una toma por sí solo. Si sigue activo el clasificador independiente de
`~/forklift_vision`, deténlo para mantener un único publicador de
`/forklift/support_case`.

En otra terminal, abre el panel:

```bash
source /opt/ros/humble/setup.bash
source ~/forklift_ws/install/setup.bash
source ~/te3003b_ws/install/setup.bash
CONFIG=$(ros2 pkg prefix main_ros)/share/main_ros/config/forklift/pick_real_10cm_classical_trial.json
ros2 run main_ros forklift_trial_dashboard --config "$CONFIG" --execute
```

El panel muestra caso, distancia, meta de horquillas y subida correspondiente
(30 mm para piso, 15 mm para rack o plataforma),
odometría y estado del elevador. Para mirar solamente, omite `--execute`.
Con `--execute`, espera `READY`, comprueba que el caso y la meta anunciada
coinciden con la escena y pulsa `R` para una toma. `S` detiene; `Q` sale.
El panel no exige LiDAR, TF del LiDAR ni IR.

La medición de distancia rechaza una imagen si el borde de la caja o el
contorno usado para estimar su ancho es ambiguo. En ese caso aparecerá
`esperando distancia de cámara` y no se permitirá `R`. Acerca o aleja el
robot hasta obtener una imagen válida dentro de la ventana configurada.
