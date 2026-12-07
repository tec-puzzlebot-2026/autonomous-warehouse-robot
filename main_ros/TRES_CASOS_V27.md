# Toma real: tres casos por visión clásica (v27)

La cámara rectificada `/camera/image_rect` alimenta el clasificador de apoyo:

1. `forklift_support_case` identifica **PISO**, **RACK** o **PLATAFORMA** por la
   estructura que se ve debajo de la caja. La clase no depende de la impresión
   ni del contenido del QR. Si no hay una clase estable, publica
   `SIN_CLASIFICAR` y no habilita la toma.

El robot se coloca manualmente con una separación inicial de **12 cm desde la
punta de las horquillas hasta la cara frontal del pallet**. Esta separación se
configura con `fixed_pallet_gap_m`. La geometría de la cara frontal sigue en el
código para configuraciones anteriores, pero esta prueba no la calcula ni la
usa para habilitar `R` o mover la base. `camera_info` tampoco bloquea esta prueba.

| Caso | Horquillas para insertar | Meta después de tomar |
| --- | ---: | ---: |
| PISO | 0 mm | 30 mm |
| RACK con franja roja | 28.5 mm | 43.5 mm |
| PLATAFORMA negra o azul | 60 mm | 90 mm |

La toma inserta 7.5 cm de horquilla. Desde la separación inicial de 12 cm,
la base avanza **19.5 cm** por odometría y regresa usando la misma odometría.
No necesita mensajes de LiDAR ni
de IR. El elevador sigue usando su propia posición, estado y contactos D3/D5
para llegar a las metas. Como se retiró la comprobación de carga, una acción
terminada indica que elevador y regreso cumplieron sus metas; **no confirma**
que la caja esté sobre las horquillas.

El panel exige un caso visual estable, imagen reciente, odometría y elevador
listos. El controlador vuelve a comprobar el caso antes de iniciar el avance.
Si el caso cambia o aparece `SIN_CLASIFICAR`, la toma se bloquea. La separación
de 12 cm es una **condición física asumida**: la cámara no la comprueba.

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

El panel muestra caso, separación asumida, avance previsto, meta de horquillas y subida correspondiente
(30 mm para piso o plataforma, 15 mm para rack),
odometría y estado del elevador. Para mirar solamente, omite `--execute`.
Con `--execute`, espera `READY`, comprueba que el caso y la meta anunciada
coinciden con la escena y pulsa `R` para una toma. `S` detiene; `Q` sale.
El panel no exige LiDAR, TF del LiDAR ni IR.

Antes de pulsar `R`, comprueba físicamente los 12 cm desde las puntas hasta el
pallet y que el caso anunciado coincide con el soporte visible.
